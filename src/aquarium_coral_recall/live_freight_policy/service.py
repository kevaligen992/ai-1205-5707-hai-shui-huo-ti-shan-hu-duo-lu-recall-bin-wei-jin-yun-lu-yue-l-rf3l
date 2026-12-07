"""Facade service managing SQLite WAL policy editions and cross-module cache invalidation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from aquarium_coral_recall.cites_embargo_gate.contracts import (
    CitesPermitRecord,
    EmbargoFilterConfig,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.cites_embargo_gate.service import CitesEmbargoGateService
from aquarium_coral_recall.coral_rrf_calibrator.contracts import RrfCalibratorConfig
from aquarium_coral_recall.coral_rrf_calibrator.service import CoralRrfCalibratorService
from aquarium_coral_recall.core.reef_sqlite import ReefSqliteStore
from aquarium_coral_recall.live_freight_policy.contracts import (
    PolicyEditionSnapshot,
    PolicyRolloutReceipt,
    PolicyRolloutRequest,
)
from aquarium_coral_recall.live_freight_policy.freight_wal import (
    merge_policy_payload,
    now_utc_iso,
)
from aquarium_coral_recall.reef_recall_journal.service import ReefRecallJournalService
from aquarium_coral_recall.species_bm25_lane.contracts import Bm25Config, CoralSkuRecord
from aquarium_coral_recall.species_bm25_lane.service import SpeciesBm25LaneService

SkuResolver = Callable[[str], "CoralSkuRecord | None"]


class LiveFreightPolicyService:
    """Manages versioned live-freight policies and propagates invalidation across downstream lanes."""

    def __init__(
        self,
        store: ReefSqliteStore,
        initial_policy: dict[str, Any],
        bm25_service: SpeciesBm25LaneService | None = None,
        gate_service: CitesEmbargoGateService | None = None,
        calibrator_service: CoralRrfCalibratorService | None = None,
        journal_service: ReefRecallJournalService | None = None,
        sku_resolver: SkuResolver | None = None,
    ) -> None:
        self._store = store
        self._bm25 = bm25_service
        self._gate = gate_service
        self._calibrator = calibrator_service
        self._journal = journal_service
        self._sku_resolver = sku_resolver

        existing = self._store.get_latest_policy()
        if existing is None:
            edition = str(initial_policy.get("policy_edition", "2026.12.01-r1"))
            self._store.commit_policy_edition(
                expected_version=0,
                edition=edition,
                payload=self._with_registry_seeded(initial_policy),
                updated_by="bootstrap",
                updated_at=now_utc_iso(),
            )
        snap = self.current_policy()
        self._propagate_to_downstream(snap.payload, snap.policy_hash)

    def current_policy(self) -> PolicyEditionSnapshot:
        """Read the active highest-version policy snapshot from SQLite WAL."""
        row = self._store.get_latest_policy()
        assert row is not None
        return PolicyEditionSnapshot(
            version=row["version"],
            edition=row["edition"],
            policy_hash=row["policy_hash"],
            payload=row["payload"],
            updated_by=row["updated_by"],
            updated_at=row["updated_at"],
        )

    def _with_registry_seeded(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ensure the policy payload carries the full permit/window registry.

        The gate's active registry is the source of truth when the payload lacks one, so
        corridor-scoped merges never silently drop other corridors' embargo windows.
        """
        seeded = dict(payload)
        if self._gate is not None:
            seeded.setdefault(
                "weather_corridors", [asdict(w) for w in self._gate.current_windows]
            )
            seeded.setdefault(
                "cites_permits", [asdict(p) for p in self._gate.current_permits]
            )
        return seeded

    def _propagate_to_downstream(self, payload: dict[str, Any], policy_hash: str) -> dict[str, int]:
        evicted: dict[str, int] = {}
        if self._bm25 is not None:
            bm25_cfg = Bm25Config.from_dict(payload.get("bm25", {}))
            evicted["species_bm25_lane"] = self._bm25.apply_policy_update(bm25_cfg, policy_hash)

        if self._gate is not None:
            gate_cfg = EmbargoFilterConfig.from_policy_dict(payload)
            permits = (
                [CitesPermitRecord.from_dict(p) for p in payload["cites_permits"]]
                if "cites_permits" in payload
                else None
            )
            windows = (
                [WeatherCorridorWindow.from_dict(w) for w in payload["weather_corridors"]]
                if "weather_corridors" in payload
                else None
            )
            evicted["cites_embargo_gate"] = self._gate.apply_policy_update(
                new_config=gate_cfg,
                new_policy_hash=policy_hash,
                permits=permits,
                weather_windows=windows,
            )

        if self._calibrator is not None:
            rrf_cfg = RrfCalibratorConfig.from_policy_dict(payload)
            evicted["coral_rrf_calibrator"] = self._calibrator.apply_policy_update(rrf_cfg, policy_hash)

        return evicted

    def _void_affected_pending_orders(
        self, new_policy_hash: str, voided_at: str
    ) -> tuple[tuple[dict[str, Any], ...], int]:
        """Re-evaluate PENDING orders under the new policy and void those now blocked.

        Late-arriving permit revocations or cold-snap embargo windows take effect the
        moment the rollout commits: every affected pending order is voided immediately
        with the blocking reason recorded for the receipt.
        """
        if self._journal is None or self._gate is None or self._sku_resolver is None:
            return (), 0
        pendings = self._store.list_pending_shipments(status="PENDING")
        voided: list[dict[str, Any]] = []
        for order in pendings:
            sku = self._sku_resolver(str(order["sku_id"]))
            if sku is None:
                continue
            decision, _cache_hit = self._gate.evaluate_sku(
                sku,
                corridor=str(order["corridor"]),
                ship_ts=str(order["ship_ts"]),
                policy_hash=new_policy_hash,
            )
            if decision.allowed:
                continue
            if self._store.void_pending_shipment(
                batch_id=str(order["batch_id"]),
                sku_id=str(order["sku_id"]),
                reason=decision.primary_reason,
                voided_at=voided_at,
            ):
                voided.append(
                    {
                        "order_id": order["order_id"],
                        "batch_id": order["batch_id"],
                        "sku_id": order["sku_id"],
                        "corridor": order["corridor"],
                        "ship_ts": order["ship_ts"],
                        "void_reason": decision.primary_reason,
                    }
                )
        return tuple(voided), len(pendings)

    def rollout_policy(self, request: PolicyRolloutRequest) -> PolicyRolloutReceipt:
        """Atomically commit a policy rollout with optimistic version lock and invalidate caches."""
        current = self.current_policy()
        merged_payload = merge_policy_payload(
            base_payload=self._with_registry_seeded(current.payload),
            thermal_patch=request.thermal_embargo_patch,
            cites_patch=request.cites_gate_patch,
            bm25_patch=request.bm25_patch,
            rrf_patch=request.rrf_calibrator_patch,
            weather_corridors=request.weather_corridors,
            cites_permits=request.cites_permits,
        )
        merged_payload["policy_edition"] = request.edition
        ts = now_utc_iso()
        committed = self._store.commit_policy_edition(
            expected_version=request.expected_version,
            edition=request.edition,
            payload=merged_payload,
            updated_by=request.updated_by,
            updated_at=ts,
        )
        new_hash = str(committed["policy_hash"])
        new_ver = int(committed["version"])
        evicted = self._propagate_to_downstream(merged_payload, new_hash)
        modules = tuple(sorted(evicted.keys()))

        voided_orders, rechecked_count = self._void_affected_pending_orders(new_hash, ts)

        journal_id: int | None = None
        if self._journal is not None:
            journal_id = self._journal.record_policy_rollout(
                edition=request.edition,
                from_version=current.version,
                to_version=new_ver,
                policy_hash=new_hash,
                invalidated_modules=list(modules),
                reason=request.reason,
                voided_pending_orders=voided_orders,
            )

        return PolicyRolloutReceipt(
            from_version=current.version,
            to_version=new_ver,
            edition=request.edition,
            policy_hash=new_hash,
            evicted_counts=evicted,
            invalidated_modules=modules,
            journal_entry_id=journal_id,
            updated_at=ts,
            voided_pending_orders=voided_orders,
            rechecked_pending_count=rechecked_count,
        )
