"""Facade service for recording and querying coral embargo dockets and rollout audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aquarium_coral_recall.cites_embargo_gate.contracts import GateBatchReport
from aquarium_coral_recall.coral_rrf_calibrator.contracts import CalibratedPoolResult
from aquarium_coral_recall.core.reef_sqlite import ReefSqliteStore, resolve_state_dir
from aquarium_coral_recall.reef_recall_journal.contracts import (
    JournalAuditSummary,
    ReconciliationReceipt,
)
from aquarium_coral_recall.reef_recall_journal.embargo_journal import (
    build_reconciliation_receipt,
    export_docket_snapshot,
    summarize_journal_rows,
    utc_now_iso,
)


class ReefRecallJournalService:
    """Records immutable recall/embargo dockets and policy rollout events in SQLite WAL."""

    def __init__(self, store: ReefSqliteStore, snapshot_dir: Path | None = None) -> None:
        self._store = store
        self._snapshot_dir = snapshot_dir

    def record_recall_run(
        self,
        scenario_id: str,
        policy_version: int,
        gate_report: GateBatchReport,
        calibrated: CalibratedPoolResult,
        export_snapshot: bool = True,
        batch_id: str = "",
        corridor: str = "",
        ship_ts: str = "",
    ) -> tuple[int, ReconciliationReceipt, Path | None]:
        """Reconcile a recall pass, append to SQLite WAL, and register pending orders.

        Submissions carrying a batch_id are idempotent: retrying the same batch returns
        the original journal entry and never adds new interception dockets or pending
        orders, while distinct batches each keep their own ledger rows.
        """
        if batch_id:
            existing = self._store.find_journal_entry("RECALL_AND_GATE", batch_id)
            if existing is not None:
                pending_ids = self._batch_order_ids(batch_id)
                receipt = build_reconciliation_receipt(
                    scenario_id=scenario_id,
                    policy_version=policy_version,
                    gate_report=gate_report,
                    calibrated=calibrated,
                    batch_id=batch_id,
                    duplicate_batch=True,
                    pending_order_ids=pending_ids,
                )
                snapshot_path = self._existing_snapshot(scenario_id) if export_snapshot else None
                return int(existing["entry_id"]), receipt, snapshot_path

        pending_ids: tuple[str, ...] = ()
        if batch_id:
            self._store.register_pending_orders(
                batch_id=batch_id,
                corridor=corridor,
                ship_ts=ship_ts,
                policy_version=policy_version,
                policy_hash=calibrated.policy_hash,
                sku_ids=list(gate_report.passable_sku_ids),
                created_at=utc_now_iso(),
            )
            pending_ids = self._batch_order_ids(batch_id)

        receipt = build_reconciliation_receipt(
            scenario_id=scenario_id,
            policy_version=policy_version,
            gate_report=gate_report,
            calibrated=calibrated,
            batch_id=batch_id,
            duplicate_batch=False,
            pending_order_ids=pending_ids,
        )
        summary_payload: dict[str, Any] = {
            "receipt": receipt.to_dict(),
            "metrics": calibrated.metrics.to_dict() if calibrated.metrics else None,
            "overlap_warnings": list(gate_report.overlap_warnings),
        }
        entry_id, _created = self._store.append_journal_entry(
            event_type="RECALL_AND_GATE",
            scenario_id=scenario_id,
            policy_version=policy_version,
            policy_hash=calibrated.policy_hash,
            pass_count=receipt.pass_count,
            embargo_count=receipt.embargo_count,
            summary=summary_payload,
            created_at=utc_now_iso(),
            batch_id=batch_id,
        )
        snapshot_path = (
            export_docket_snapshot(receipt, calibrated, export_dir=self._snapshot_dir)
            if export_snapshot
            else None
        )
        return entry_id, receipt, snapshot_path

    def record_policy_rollout(
        self,
        edition: str,
        from_version: int,
        to_version: int,
        policy_hash: str,
        invalidated_modules: list[str],
        reason: str,
        voided_pending_orders: tuple[dict[str, Any], ...] = (),
    ) -> int:
        """Record a policy version transition and cache invalidation in the audit journal."""
        now_ts = utc_now_iso()
        self._store.record_invalidation(
            from_version=from_version,
            to_version=to_version,
            new_policy_hash=policy_hash,
            invalidated_modules=invalidated_modules,
            reason=reason,
            created_at=now_ts,
        )
        entry_id, _created = self._store.append_journal_entry(
            event_type="POLICY_ROLLOUT",
            scenario_id=f"POLICY-V{to_version}",
            policy_version=to_version,
            policy_hash=policy_hash,
            pass_count=0,
            embargo_count=0,
            summary={
                "edition": edition,
                "from_version": from_version,
                "to_version": to_version,
                "invalidated_modules": invalidated_modules,
                "reason": reason,
                "voided_pending_orders": list(voided_pending_orders),
            },
            created_at=now_ts,
        )
        return entry_id

    def get_audit_summary(self, limit: int = 20) -> JournalAuditSummary:
        """Fetch and summarize recent journal entries from SQLite WAL."""
        rows = self._store.list_journal_entries(limit=limit)
        return summarize_journal_rows(rows)

    def get_pending_orders(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """List pending/voided shipment orders for dispatch auditing."""
        return self._store.list_pending_shipments(status=status, limit=limit)

    def _batch_order_ids(self, batch_id: str) -> tuple[str, ...]:
        rows = self._store.list_pending_shipments(batch_id=batch_id)
        return tuple(str(row["order_id"]) for row in rows)

    def _existing_snapshot(self, scenario_id: str) -> Path | None:
        candidate = resolve_state_dir(self._snapshot_dir) / f"docket_{scenario_id}.json"
        return candidate if candidate.exists() else None
