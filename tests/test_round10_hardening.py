"""Round 10 hardening & mutation-kill tests for Shared Drift Index & CLI."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from harnessdrift.cli import main as cli_main
from harnessdrift.drift_index import (
    DEFAULT_INDEX_URL,
    resolve_index_endpoint,
    _sanitize_label,
    build_share_payload,
    compare_local_to_world,
    get_or_create_install_id,
    query_world_index,
    submit_share_payload,
    validate_share_payload,
)
from harnessdrift.models import SessionRecord, ToolEvent

WORKER_DIR = next(
    (
        p
        for p in (
            Path(__file__).resolve().parents[1] / "worker",
            Path(__file__).resolve().parents[3] / "worker",
        )
        if p.exists()
    ),
    Path(__file__).resolve().parents[1] / "worker",
)


class TestRound10DriftIndexHardening(unittest.TestCase):
    def test_sanitize_label_and_boundary_validation(self) -> None:
        self.assertEqual(_sanitize_label(""), "unknown")
        self.assertEqual(_sanitize_label("   "), "unknown")
        self.assertEqual(_sanitize_label("/abs/path"), "unknown")
        self.assertEqual(_sanitize_label("win\\path"), "unknown")
        self.assertEqual(_sanitize_label("model$bad!chars"), "model_bad_chars")

        # Validate exact boundary: tool_mix < 0 and non-finite metric
        rec = SessionRecord(
            session_id="s1", timestamp="2026-12-15T12:00:00Z", harness="opencode",
            harness_version="1.19.6", declared_model="example-model-a",
            steps=2, tool_events=[ToolEvent(name="read_file", category="read")],
        )
        p = build_share_payload([rec], install_id="a" * 32)
        p_neg = json.loads(json.dumps(p))
        p_neg["cells"][0]["tool_mix"]["read"] = -0.01
        with self.assertRaises(ValueError):
            validate_share_payload(p_neg)

        p_inf = json.loads(json.dumps(p))
        p_inf["cells"][0]["metrics"]["steps"] = float("inf")
        with self.assertRaises(ValueError):
            validate_share_payload(p_inf)

        # compare_local_to_world: mean_dev <= 0.75 BUT max_dev > 2.0 must still be local_outlier!
        cell = p["cells"][0]
        world = {
            "status": "ok", "contributors": 5, "live_contributors": 5, "demo_contributors": 0,
            "metrics": dict(cell["metrics"]),
            "iqr": {k: 1.0 for k in cell["metrics"]},
        }
        cell_one_spike = json.loads(json.dumps(cell))
        cell_one_spike["metrics"]["steps"] = cell["metrics"]["steps"] + 3.0
        res = compare_local_to_world(cell_one_spike, world)
        self.assertEqual(res["verdict"], "local_outlier")
        self.assertFalse(res["contains_demo_data"])

    def test_cli_share_yes_and_error_paths_and_include_demo_flag(self) -> None:
        if str(WORKER_DIR) not in sys.path:
            sys.path.insert(0, str(WORKER_DIR))
        from local_server import DriftIndexStore, create_server

        store = DriftIndexStore(":memory:", k_anonymity=5, max_per_day=20, trim_fraction=0.10)
        srv = create_server("127.0.0.1", 0, store)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        endpoint = f"http://127.0.0.1:{port}"
        try:
            with tempfile.TemporaryDirectory() as td:
                trace_file = Path(td) / "sess.jsonl"
                trace_file.write_text(
                    json.dumps({
                        "session_id": "cli-2", "timestamp": "2026-12-15T12:00:00Z",
                        "harness": "opencode", "harness_version": "1.19.6",
                        "declared_model": "example-model-a", "response_model": "example-model-a",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                    }) + "\n",
                    encoding="utf-8",
                )
                # --yes without --endpoint uses HARNESSDRIFT_INDEX_URL (never the live default in tests)
                import os
                old_env = os.environ.get("HARNESSDRIFT_INDEX_URL")
                os.environ["HARNESSDRIFT_INDEX_URL"] = endpoint
                try:
                    out_env = io.StringIO()
                    with contextlib.redirect_stdout(out_env):
                        rc_env = cli_main(["share", str(trace_file), "--yes", "--demo", "--install-id", "c" * 32])
                    self.assertEqual(rc_env, 0)
                    self.assertIn('"status": "accepted"', out_env.getvalue())
                finally:
                    if old_env is None:
                        os.environ.pop("HARNESSDRIFT_INDEX_URL", None)
                    else:
                        os.environ["HARNESSDRIFT_INDEX_URL"] = old_env

                # --yes with --endpoint -> uploads cleanly and returns 0
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    rc_ok = cli_main([
                        "share", str(trace_file), "--yes", "--demo",
                        "--install-id", "d" * 32, "--endpoint", endpoint,
                    ])
                self.assertEqual(rc_ok, 0)
                self.assertIn('"status": "accepted"', out_buf.getvalue())

                # include_demo=False excludes demo cells
                w_no_demo = query_world_index(
                    endpoint, harness="opencode", harness_version="1.19.6",
                    model="example-model-a", week_bucket="2026-W51", include_demo=False,
                )
                self.assertEqual(w_no_demo["contributors"], 0)
                w_with_demo = query_world_index(
                    endpoint, harness="opencode", harness_version="1.19.6",
                    model="example-model-a", week_bucket="2026-W51", include_demo=True,
                )
                self.assertEqual(w_with_demo["contributors"], 2)
        finally:
            srv.shutdown()
            srv.server_close()
            store.close()



class TestIndexUrlResolution(unittest.TestCase):
    def test_flag_beats_env_beats_default(self) -> None:
        import os

        old = os.environ.pop("HARNESSDRIFT_INDEX_URL", None)
        try:
            self.assertEqual(resolve_index_endpoint(None), DEFAULT_INDEX_URL)
            self.assertEqual(resolve_index_endpoint(""), DEFAULT_INDEX_URL)
            self.assertTrue(DEFAULT_INDEX_URL.startswith("https://harnessdrift-index."))
            os.environ["HARNESSDRIFT_INDEX_URL"] = "http://127.0.0.1:9999/"
            self.assertEqual(resolve_index_endpoint(None), "http://127.0.0.1:9999")
            self.assertEqual(resolve_index_endpoint("http://127.0.0.1:8787/"), "http://127.0.0.1:8787")
        finally:
            os.environ.pop("HARNESSDRIFT_INDEX_URL", None)
            if old is not None:
                os.environ["HARNESSDRIFT_INDEX_URL"] = old


if __name__ == "__main__":
    unittest.main()
