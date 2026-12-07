"""Unit tests for cites_embargo_gate subpackage."""

from __future__ import annotations

import json
from pathlib import Path
import random
import unittest

from aquarium_coral_recall.cites_embargo_gate import (
    CitesEmbargoGateService,
    CitesPermitRecord,
    EmbargoFilterConfig,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.cites_embargo_gate.embargo_filter import (
    DEFAULT_RULE_EVALUATORS,
    in_half_open_window,
)
from aquarium_coral_recall.core.reef_sqlite import ReasonCode, parse_utc_epoch
from aquarium_coral_recall.species_bm25_lane import CoralSkuRecord

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_gate_fixtures() -> tuple[dict[str, CoralSkuRecord], list[CitesPermitRecord], list[WeatherCorridorWindow]]:
    cat_raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
    win_raw = json.loads((PROJECT_ROOT / "sample_data" / "cites_and_weather_windows.json").read_text(encoding="utf-8"))
    skus = {item["sku_id"]: CoralSkuRecord.from_dict(item) for item in cat_raw["corals"]}
    permits = [CitesPermitRecord.from_dict(item) for item in win_raw["cites_permits"]]
    windows = [WeatherCorridorWindow.from_dict(item) for item in win_raw["weather_corridors"]]
    return skus, permits, windows


class TestCitesEmbargoGate(unittest.TestCase):
    def setUp(self) -> None:
        self.skus, self.permits, self.windows = _load_gate_fixtures()
        self.gate = CitesEmbargoGateService(self.permits, self.windows, policy_hash="gate_v1")

    def test_valid_cites_and_mild_corridor_passes(self) -> None:
        dec, cache_hit = self.gate.evaluate_sku(
            self.skus["CORAL-ACRO-001"],
            corridor="SZ-SH",
            ship_ts="2026-12-05T14:00:00Z",
        )
        self.assertFalse(cache_hit)
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.primary_reason, ReasonCode.PASS_LIVE_SHIP.value)

    def test_rule_priority_order_invariant(self) -> None:
        """Permuting rule evaluation order never changes winning blocking rule or conflict report."""
        # Construct an SKU simultaneously hitting REVOKED permit (P10), THERMAL_COLD_SNAP (P30),
        # HARVEST_QUOTA_EXHAUSTED (P40), and ORIGIN_QUARANTINE_HOLD (P50)
        base = self.skus["CORAL-RICO-016"]
        multi_fault_sku = CoralSkuRecord(
            **{
                **base.__dict__,
                "origin_region": "RedSea-Wild",
                "harvest_quota_remaining": 0,
            }
        )
        baseline, _ = self.gate.evaluate_sku(
            multi_fault_sku,
            corridor="QD-HRB",
            ship_ts="2026-12-05T08:00:00Z",
            evaluators_override=DEFAULT_RULE_EVALUATORS,
        )
        self.assertFalse(baseline.allowed)
        self.assertEqual(baseline.primary_reason, ReasonCode.CITES_PERMIT_REVOKED.value)
        self.assertIsNotNone(baseline.conflict_report)
        assert baseline.conflict_report is not None
        self.assertIn(ReasonCode.THERMAL_COLD_SNAP.value, baseline.conflict_report.superseded_rules)
        self.assertIn(ReasonCode.HARVEST_QUOTA_EXHAUSTED.value, baseline.conflict_report.superseded_rules)
        self.assertIn(ReasonCode.ORIGIN_QUARANTINE_HOLD.value, baseline.conflict_report.superseded_rules)

        rng = random.Random(20261205)
        eval_list = list(DEFAULT_RULE_EVALUATORS)
        for _ in range(6):
            rng.shuffle(eval_list)
            permuted, _ = self.gate.evaluate_sku(
                multi_fault_sku,
                corridor="QD-HRB",
                ship_ts="2026-12-05T08:00:00Z",
                evaluators_override=eval_list,
            )
            self.assertEqual(permuted.primary_reason, baseline.primary_reason)
            self.assertEqual(permuted.triggered_rules, baseline.triggered_rules)
            self.assertEqual(permuted.conflict_report, baseline.conflict_report)

    def test_half_open_window_boundaries(self) -> None:
        """[start, end) includes start and excludes end across adjacent windows & CITES expiry."""
        # CITES-AU-2026-EXPIRED is [2025-12-01T00:00:00Z, 2026-12-05T12:00:00Z)
        trachy = self.skus["CORAL-TRAC-010"]
        before_end, _ = self.gate.evaluate_sku(trachy, corridor="SZ-SH", ship_ts="2026-12-05T11:59:59Z")
        at_exact_end, _ = self.gate.evaluate_sku(trachy, corridor="SZ-SH", ship_ts="2026-12-05T12:00:00Z")
        self.assertTrue(before_end.allowed)
        self.assertFalse(at_exact_end.allowed)
        self.assertEqual(at_exact_end.primary_reason, ReasonCode.CITES_WINDOW_INACTIVE.value)

        # Adjacent weather windows on QD-HRB:
        # morning [00:00Z, 12:00Z) (-6.5..1.2C EMBARGO) and afternoon [12:00Z, 24:00Z) (3.5..9.8C INSULATED_PACK)
        milli_check = self.skus["CORAL-ZOAN-013"]  # thermal_tolerance_min_c=1.5
        ts_boundary = "2026-12-05T12:00:00Z"
        epoch = parse_utc_epoch(ts_boundary)
        self.assertFalse(in_half_open_window(epoch, "2026-12-05T00:00:00Z", "2026-12-05T12:00:00Z"))
        self.assertTrue(in_half_open_window(epoch, "2026-12-05T12:00:00Z", "2026-12-06T00:00:00Z"))

        dec_boundary, _ = self.gate.evaluate_sku(milli_check, corridor="QD-HRB", ship_ts=ts_boundary)
        self.assertTrue(dec_boundary.allowed)
        self.assertEqual(dec_boundary.matched_window_id, "WX-QD-HRB-AFTERNOON-THAW")
        self.assertEqual(dec_boundary.overlap_flags, ())

    def test_cold_snap_and_heat_wave_embargo_thresholds(self) -> None:
        zoan = self.skus["CORAL-ZOAN-013"]
        cold_dec, _ = self.gate.evaluate_sku(zoan, corridor="QD-HRB", ship_ts="2026-12-05T08:00:00Z")
        self.assertFalse(cold_dec.allowed)
        self.assertEqual(cold_dec.primary_reason, ReasonCode.THERMAL_COLD_SNAP.value)

        heat_dec, _ = self.gate.evaluate_sku(zoan, corridor="GZ-TP", ship_ts="2026-12-05T15:00:00Z")
        self.assertFalse(heat_dec.allowed)
        self.assertEqual(heat_dec.primary_reason, ReasonCode.THERMAL_HEAT_WAVE.value)

    def test_missing_permit_and_exhausted_quota_blocked(self) -> None:
        elegance = self.skus["CORAL-CATA-012"]
        dec_missing, _ = self.gate.evaluate_sku(elegance, corridor="SZ-SH", ship_ts="2026-12-05T14:00:00Z")
        self.assertFalse(dec_missing.allowed)
        self.assertEqual(dec_missing.primary_reason, ReasonCode.CITES_PERMIT_MISSING.value)

        red_planet = self.skus["CORAL-ACRO-003"]
        dec_quota, _ = self.gate.evaluate_sku(red_planet, corridor="SZ-SH", ship_ts="2026-12-05T14:00:00Z")
        self.assertFalse(dec_quota.allowed)
        self.assertEqual(dec_quota.primary_reason, ReasonCode.HARVEST_QUOTA_EXHAUSTED.value)

    def test_batch_report_partitions_passable_and_embargoed_cleanly(self) -> None:
        batch = self.gate.evaluate_batch(
            list(self.skus.values()),
            corridor="SZ-SH",
            ship_ts="2026-12-05T14:00:00Z",
        )
        self.assertEqual(
            len(batch.passable_sku_ids) + len(batch.embargoed_sku_ids),
            len(self.skus),
        )
        self.assertIn("CORAL-ACRO-001", batch.passable_sku_ids)
        self.assertIn("CORAL-RICO-016", batch.embargoed_sku_ids)

    def test_gate_cache_eviction_on_policy_hash_update(self) -> None:
        """Updating cold_floor_c and policy_hash invalidates cached gate decisions."""
        milli = self.skus["CORAL-MONTI-004"]  # thermal_tolerance_min_c=2.5
        dec_before, _ = self.gate.evaluate_sku(milli, corridor="QD-HRB", ship_ts="2026-12-05T14:00:00Z")
        self.assertTrue(dec_before.allowed)
        self.assertEqual(self.gate.cache_size, 1)

        evicted = self.gate.apply_policy_update(
            EmbargoFilterConfig(cold_floor_c=4.5),
            new_policy_hash="gate_v2",
        )
        self.assertEqual(evicted, 1)
        dec_after, cache_hit = self.gate.evaluate_sku(milli, corridor="QD-HRB", ship_ts="2026-12-05T14:00:00Z")
        self.assertFalse(cache_hit)
        self.assertFalse(dec_after.allowed)
        self.assertEqual(dec_after.primary_reason, ReasonCode.THERMAL_COLD_SNAP.value)

    def test_weather_gap_adjudicates_per_sku_tolerance(self) -> None:
        """Forecast gap: tolerant SKUs ship insulated, others held — no blanket stop/insulate."""
        # SZ-SH forecast ended 2026-12-06T00:00Z; ship one day later => gap.
        # Assumed envelope from the last known window: [14.5, 22.0].
        acro = self.skus["CORAL-ACRO-001"]  # tolerance [4.0, 34.0] covers envelope
        dec_gap, _ = self.gate.evaluate_sku(acro, corridor="SZ-SH", ship_ts="2026-12-07T14:00:00Z")
        self.assertTrue(dec_gap.allowed)
        self.assertEqual(dec_gap.primary_reason, ReasonCode.PASS_WITH_INSULATED_PACK.value)
        self.assertEqual(dec_gap.packing_advisory, ReasonCode.PASS_WITH_INSULATED_PACK.value)
        self.assertTrue(dec_gap.weather_gap)
        self.assertEqual(dec_gap.gap_assumed_min_c, 14.5)
        self.assertEqual(dec_gap.gap_assumed_max_c, 22.0)
        self.assertIn(ReasonCode.WEATHER_WINDOW_GAP.value, [r.rule_code for r in dec_gap.triggered_rules])

    def test_weather_gap_holds_sku_when_envelope_exceeds_tolerance(self) -> None:
        """QD-HRB gap after the thaw window: envelope [3.5, 9.8] from nearest report."""
        zoan = self.skus["CORAL-ZOAN-013"]  # tolerance [1.5, 36.5] covers
        dec_ok, _ = self.gate.evaluate_sku(zoan, corridor="QD-HRB", ship_ts="2026-12-06T12:00:00Z")
        self.assertTrue(dec_ok.allowed)
        self.assertEqual(dec_ok.packing_advisory, ReasonCode.PASS_WITH_INSULATED_PACK.value)

        acro = self.skus["CORAL-ACRO-001"]  # tolerance_min 4.0 > assumed 3.5 => held
        dec_hold, _ = self.gate.evaluate_sku(acro, corridor="QD-HRB", ship_ts="2026-12-06T12:00:00Z")
        self.assertFalse(dec_hold.allowed)
        self.assertEqual(dec_hold.primary_reason, ReasonCode.WEATHER_WINDOW_GAP.value)
        self.assertEqual(dec_hold.packing_advisory, "DO_NOT_SHIP")
        self.assertTrue(dec_hold.weather_gap)

    def test_weather_gap_unknown_corridor_falls_back_to_policy_red_lines(self) -> None:
        """Corridor with zero reports: assumed envelope = [cold_floor_c, heat_ceiling_c]."""
        zoan = self.skus["CORAL-ZOAN-013"]  # [1.5, 36.5] covers [2.0, 36.0]
        dec_ok, _ = self.gate.evaluate_sku(zoan, corridor="JP-KY", ship_ts="2026-12-07T08:00:00Z")
        self.assertTrue(dec_ok.allowed)
        self.assertEqual(dec_ok.gap_assumed_min_c, 2.0)
        self.assertEqual(dec_ok.gap_assumed_max_c, 36.0)

        monti = self.skus["CORAL-MONTI-004"]  # tolerance_min 2.5 > 2.0 => held
        dec_hold, _ = self.gate.evaluate_sku(monti, corridor="JP-KY", ship_ts="2026-12-07T08:00:00Z")
        self.assertFalse(dec_hold.allowed)
        self.assertEqual(dec_hold.primary_reason, ReasonCode.WEATHER_WINDOW_GAP.value)

    def test_weather_gap_extreme_neighbor_envelope_holds_all(self) -> None:
        """Insulated pack cannot cover extreme deltas: heat-wave neighbor holds even hardy soft corals."""
        zoan = self.skus["CORAL-ZOAN-013"]  # tolerance_max 36.5 < assumed 38.4
        dec, _ = self.gate.evaluate_sku(zoan, corridor="GZ-TP", ship_ts="2026-12-07T15:00:00Z")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.primary_reason, ReasonCode.WEATHER_WINDOW_GAP.value)
        self.assertEqual(dec.gap_assumed_max_c, 38.4)

    def test_weather_gap_priority_arbitration_with_cites_revoked(self) -> None:
        """A revoked permit (P10) still outranks the weather gap hold (P34)."""
        rico = self.skus["CORAL-RICO-016"]  # permit CITES-ID-2026-REVOKED, tolerance [2.0, 35.5]
        dec, _ = self.gate.evaluate_sku(rico, corridor="JP-KY", ship_ts="2026-12-07T08:00:00Z")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.primary_reason, ReasonCode.CITES_PERMIT_REVOKED.value)
        self.assertIsNotNone(dec.conflict_report)
        assert dec.conflict_report is not None
        self.assertIn(ReasonCode.WEATHER_WINDOW_GAP.value, dec.conflict_report.superseded_rules)

    def test_batch_report_surfaces_weather_gap_sku_ids(self) -> None:
        batch = self.gate.evaluate_batch(
            [self.skus["CORAL-ACRO-001"], self.skus["CORAL-ZOAN-013"]],
            corridor="SZ-SH",
            ship_ts="2026-12-07T14:00:00Z",
        )
        report = batch.to_dict()
        self.assertEqual(
            sorted(report["weather_gap_sku_ids"]),
            ["CORAL-ACRO-001", "CORAL-ZOAN-013"],
        )
        self.assertEqual(batch.passable_sku_ids, ("CORAL-ACRO-001", "CORAL-ZOAN-013"))


if __name__ == "__main__":
    unittest.main()
