"""End-to-end integration tests for CoralRecallPipeline, CLI, HTTP API, and readonly fallback."""

from __future__ import annotations

from contextlib import redirect_stdout
from http import HTTPStatus
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from aquarium_coral_recall.cli import main as cli_main
from aquarium_coral_recall.core.reef_sqlite import ReasonCode, resolve_state_dir
from aquarium_coral_recall.live_freight_policy.contracts import PolicyRolloutRequest
from aquarium_coral_recall.pipeline import CoralRecallPipeline
from aquarium_coral_recall.server import dispatch_request, serve

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestE2EPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "e2e.sqlite"
        self.pipeline = CoralRecallPipeline(
            data_dir=PROJECT_ROOT / "sample_data",
            config_path=PROJECT_ROOT / "configs" / "reef_policy.json",
            db_path=self.db_path,
            snapshot_dir=self.tmp_dir,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_demo_suite_runs_all_sample_scenarios_with_conservation(self) -> None:
        demo = self.pipeline.run_demo_suite()
        self.assertEqual(demo["mode"], "demo")
        self.assertEqual(demo["scenario_count"], 4)
        for run in demo["results"]:
            self.assertTrue(run["reconciliation"]["conservation_ok"])
            self.assertIsNotNone(run["snapshot_path"])
            self.assertTrue(Path(run["snapshot_path"]).exists())

        # Cold-snap Harbin route must embargo candidates; heat-wave GZ-TP route must embargo candidates
        cold_run = next(r for r in demo["results"] if r["scenario_id"] == "SCN-COLD-EMBARGO-MORNING")
        self.assertEqual(cold_run["calibrated_result"]["shippable_pool"], [])
        self.assertEqual(
            cold_run["calibrated_result"]["metrics"]["status"],
            ReasonCode.ALL_EMBARGOED_EMPTY_POOL.value,
        )

    def test_degraded_suite_and_cross_module_policy_rollout_end_to_end(self) -> None:
        degraded = self.pipeline.run_degraded_suite()
        self.assertEqual(degraded["mode"], "degraded")
        d_run = degraded["degraded_runs"][0]
        self.assertFalse(d_run["intent"]["is_marine_viable"])
        self.assertEqual(
            d_run["calibrated_result"]["metrics"]["status"],
            ReasonCode.EMPTY_RELEVANT_SET.value,
        )
        probe = degraded["post_rollout_probe"]
        self.assertFalse(probe["bm25_cache_hit"])
        self.assertGreater(probe["gate_cache_misses"], 0)

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc1 = cli_main(["--db-path", str(self.tmp_dir / "cli1.sqlite"), "demo"])
        self.assertEqual(rc1, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_json["scenario_count"], 4)

        buf_deg = io.StringIO()
        with redirect_stdout(buf_deg):
            rc2 = cli_main(["--db-path", str(self.tmp_dir / "cli2.sqlite"), "degraded"])
        self.assertEqual(rc2, 0)
        deg_json = json.loads(buf_deg.getvalue())
        self.assertEqual(deg_json["rollout_receipt"]["to_version"], 2)

    def test_http_pure_dispatch_routes_and_conflict_status(self) -> None:
        code_h, health = dispatch_request(self.pipeline, "GET", "/healthz")
        self.assertEqual(code_h, HTTPStatus.OK)
        self.assertEqual(health["status"], "ok")

        code_r, routes = dispatch_request(self.pipeline, "GET", "/routes")
        self.assertEqual(code_r, HTTPStatus.OK)
        self.assertGreaterEqual(len(routes["routes"]), 6)

        code_rec, rec = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/recall",
            {
                "query": "Acropora tenuis 长枝",
                "route_corridor": "SZ-SH",
                "ship_ts": "2026-12-05T14:00:00Z",
                "tank": {"par_umol": 350.0, "flow_index": 0.85, "alk_dkh": 7.8, "salinity_ppt": 35.0},
            },
        )
        self.assertEqual(code_rec, HTTPStatus.OK)
        self.assertGreater(len(rec["calibrated_result"]["shippable_pool"]), 0)

        # Stale expected_version=99 must return HTTP 409 CONFLICT
        code_stale, stale_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/policy/rollout",
            {"expected_version": 99, "edition": "stale-test", "thermal_embargo_patch": {"cold_floor_c": 3.0}},
        )
        self.assertEqual(code_stale, HTTPStatus.CONFLICT)
        self.assertEqual(stale_body["error"], ReasonCode.ERR_STALE_POLICY_VERSION.value)

    def test_live_threading_http_server_ephemeral_port(self) -> None:
        httpd = serve(
            host="127.0.0.1",
            port=0,
            data_dir=str(PROJECT_ROOT / "sample_data"),
            config_path=str(PROJECT_ROOT / "configs" / "reef_policy.json"),
            db_path=str(self.tmp_dir / "httpd.sqlite"),
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["service"], "aquarium-coral-recall")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)

    def test_readonly_state_dir_falls_back_to_temp_dir(self) -> None:
        # Simulate an unwritable /work:ro path by pointing to a file as parent dir
        blocker = self.tmp_dir / "readonly_blocker"
        blocker.write_text("file", encoding="utf-8")
        resolved = resolve_state_dir(blocker / "nested_state")
        self.assertTrue(resolved.exists())
        self.assertTrue(resolved.is_dir())

    def test_weather_gap_batch_idempotency_and_rollout_voiding_end_to_end(self) -> None:
        """温窗断档回执 + 同批重试幂等 + 迟到寒潮窗生效即作废待发单."""
        tank = {
            "par_umol": 120.0,
            "flow_index": 0.35,
            "alk_dkh": 8.4,
            "salinity_ppt": 34.6,
            "calcium_ppm": 420.0,
            "magnesium_ppm": 1310.0,
            "nitrate_ppm": 12.0,
            "temp_c": 25.4,
        }
        # SZ-SH forecast expired 2026-12-06T00:00Z => weather window gap at 12-07.
        first = self.pipeline.run_query(
            query="纽扣 菇 皮革 软体珊瑚",
            tank=tank,
            route_corridor="SZ-SH",
            ship_ts="2026-12-07T14:00:00Z",
            scenario_id="SCN-GAP-E2E",
            batch_id="BATCH-GAP-E2E",
        )
        receipt1 = first["reconciliation"]
        self.assertTrue(receipt1["conservation_ok"])
        self.assertFalse(receipt1["duplicate_batch"])
        self.assertGreater(len(receipt1["weather_gap_sku_ids"]), 0)
        self.assertGreater(len(receipt1["pending_order_ids"]), 0)
        # Tolerant SKUs still ship (insulated) instead of a blanket stop.
        self.assertIn("PASS_WITH_INSULATED_PACK", receipt1["reason_histogram"])
        self.assertGreater(receipt1["pass_count"], 0)

        # Retrying the same batch adds neither docket entries nor pending orders.
        retry = self.pipeline.run_query(
            query="纽扣 菇 皮革 软体珊瑚",
            tank=tank,
            route_corridor="SZ-SH",
            ship_ts="2026-12-07T14:00:00Z",
            scenario_id="SCN-GAP-E2E",
            batch_id="BATCH-GAP-E2E",
        )
        self.assertTrue(retry["reconciliation"]["duplicate_batch"])
        self.assertEqual(retry["journal_entry_id"], first["journal_entry_id"])
        summary = self.pipeline.journal.get_audit_summary(limit=20)
        self.assertEqual(summary.total_entries, 1)
        self.assertEqual(
            len(self.pipeline.journal.get_pending_orders(status="PENDING")),
            len(receipt1["pending_order_ids"]),
        )

        # A late-arriving cold-snap embargo window takes effect: pending orders void at once.
        snap = self.pipeline.policy_manager.current_policy()
        rollout_receipt = self.pipeline.policy_manager.rollout_policy(
            PolicyRolloutRequest(
                expected_version=snap.version,
                edition="2026.12.07-late-coldsnap",
                updated_by="ops",
                reason="Late cold-snap embargo record for SZ-SH corridor",
                weather_corridors=[
                    {
                        "window_id": "WX-SZ-SH-LATE-COLD",
                        "corridor": "SZ-SH",
                        "start_ts": "2026-12-07T00:00:00Z",
                        "end_ts": "2026-12-08T00:00:00Z",
                        "min_route_temp_c": -5.0,
                        "max_route_temp_c": 1.0,
                        "advisory": "COLD_SNAP_EMBARGO",
                    }
                ],
            )
        )
        self.assertEqual(
            sorted(o["order_id"] for o in rollout_receipt.voided_pending_orders),
            sorted(receipt1["pending_order_ids"]),
        )
        self.assertTrue(
            all(o["void_reason"] == "THERMAL_COLD_SNAP" for o in rollout_receipt.voided_pending_orders)
        )
        self.assertEqual(self.pipeline.journal.get_pending_orders(status="PENDING"), [])

        # Other corridors' embargo windows were not deleted by the SZ-SH backfill.
        window_ids = {
            w["window_id"] for w in self.pipeline.policy_manager.current_policy().payload["weather_corridors"]
        }
        self.assertIn("WX-QD-HRB-COLD-MORNING", window_ids)
        self.assertIn("WX-GZ-TP-HEATWAVE", window_ids)

        # The voided scope is queryable through the HTTP pending-orders route.
        code, body = dispatch_request(
            self.pipeline, "GET", "/api/v1/reef/pending-orders?status=VOIDED"
        )
        self.assertEqual(code, HTTPStatus.OK)
        self.assertEqual(body["count"], len(receipt1["pending_order_ids"]))
        self.assertEqual(
            {o["batch_id"] for o in body["pending_orders"]},
            {"BATCH-GAP-E2E"},
        )


if __name__ == "__main__":
    unittest.main()
