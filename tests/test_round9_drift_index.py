"""Round 9 hardening tests (unittest + pytest compatible) for Shared Drift Index."""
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
    build_share_payload,
    compare_local_to_world,
    get_or_create_install_id,
    iso_week_bucket,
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


def _make_session(
    sid: str,
    harness: str = "opencode",
    ver: str = "1.19.6",
    model: str = "example-model-a",
    tool_count: int = 4,
    ts: str = "2026-12-15T12:00:00Z",
) -> SessionRecord:
    return SessionRecord(
        session_id=sid,
        timestamp=ts,
        harness=harness,
        harness_version=ver,
        declared_model=model,
        response_model=model,
        repo="secret-org/private-repo",
        task_id="secret-task-123",
        prompt_chars=500,
        steps=4,
        tool_events=[ToolEvent(name="read_file", category="read") for _ in range(tool_count)],
        input_tokens=400,
        output_tokens=200,
        assistant_texts=["SECRET PROMPT AND CODE SNIPPET /Users/alice/secret.py"],
        source_path="/Users/alice/private/session.jsonl",
    )


class TestSharedDriftIndex(unittest.TestCase):
    def test_share_payload_strips_all_private_data(self) -> None:
        sessions = [_make_session(f"s-{i}") for i in range(4)]
        payload = build_share_payload(sessions, install_id="a" * 32)
        raw = json.dumps(payload)
        for forbidden in ("secret-org", "private-repo", "secret-task-123", "SECRET PROMPT", "/Users/alice", "s-0"):
            self.assertNotIn(forbidden, raw)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(len(payload["cells"]), 1)
        self.assertEqual(payload["cells"][0]["week_bucket"], "2026-W51")
        self.assertEqual(payload["cells"][0]["session_count"], 4)
        # min_sessions_per_cell filter
        empty_p = build_share_payload(sessions, install_id="a" * 32, min_sessions_per_cell=10)
        self.assertEqual(empty_p["cells"], [])

    def test_validate_share_payload_rejects_disallowed_fields_and_edges(self) -> None:
        good = build_share_payload([_make_session("s-1")], install_id="b" * 32)
        validate_share_payload(good)

        with self.assertRaises(ValueError):
            validate_share_payload("not-a-dict")  # type: ignore[arg-type]

        bad_top = dict(good)
        bad_top["prompt"] = "leak"
        with self.assertRaises(ValueError):
            validate_share_payload(bad_top)

        bad_ver = dict(good)
        bad_ver["schema_version"] = 2
        with self.assertRaises(ValueError):
            validate_share_payload(bad_ver)

        bad_id = dict(good)
        bad_id["install_id"] = "not-hex!"
        with self.assertRaises(ValueError):
            validate_share_payload(bad_id)

        bad_cell = json.loads(json.dumps(good))
        bad_cell["cells"][0]["repo"] = "org/repo"
        with self.assertRaises(ValueError):
            validate_share_payload(bad_cell)

        bad_path = json.loads(json.dumps(good))
        bad_path["cells"][0]["harness"] = "/etc/passwd"
        with self.assertRaises(ValueError):
            validate_share_payload(bad_path)

        bad_week = json.loads(json.dumps(good))
        bad_week["cells"][0]["week_bucket"] = "2026-12-15"
        with self.assertRaises(ValueError):
            validate_share_payload(bad_week)

        bad_count = json.loads(json.dumps(good))
        bad_count["cells"][0]["session_count"] = 0
        with self.assertRaises(ValueError):
            validate_share_payload(bad_count)

        bad_metric = json.loads(json.dumps(good))
        bad_metric["cells"][0]["metrics"]["steps"] = float("nan")
        with self.assertRaises(ValueError):
            validate_share_payload(bad_metric)

        bad_mix = json.loads(json.dumps(good))
        bad_mix["cells"][0]["tool_mix"]["read"] = 1.5
        with self.assertRaises(ValueError):
            validate_share_payload(bad_mix)

        with self.assertRaises(ValueError):
            submit_share_payload(good, "ftp://example.com")

    def test_install_id_persistence_and_week_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            iid1 = get_or_create_install_id(p)
            iid2 = get_or_create_install_id(p)
            self.assertEqual(iid1, iid2)
            self.assertEqual(len(iid1), 32)
        self.assertEqual(iso_week_bucket("2026-12-15T00:00:00Z"), "2026-W51")
        self.assertEqual(iso_week_bucket("2026-12-15T00:00:00"), "2026-W51")
        self.assertTrue(iso_week_bucket("").startswith("20"))
        self.assertTrue(iso_week_bucket("invalid-ts").startswith("20"))

    def test_compare_local_to_world_verdicts(self) -> None:
        cell = build_share_payload([_make_session("s-1", tool_count=5)], install_id="c" * 32)["cells"][0]
        suppressed = compare_local_to_world(
            cell, {"status": "suppressed_k_anonymity", "contributors": 2, "k_required": 5}
        )
        self.assertEqual(suppressed["verdict"], "index_insufficient_data")

        world_ok = {
            "status": "ok",
            "contributors": 8,
            "live_contributors": 5,
            "demo_contributors": 3,
            "metrics": dict(cell["metrics"]),
            "iqr": {k: 1.0 for k in cell["metrics"]},
        }
        match = compare_local_to_world(cell, world_ok)
        self.assertEqual(match["verdict"], "global_shift_matches_you")
        self.assertTrue(match["contains_demo_data"])

        outlier_cell = json.loads(json.dumps(cell))
        outlier_cell["metrics"]["tool_calls"] = 500.0
        outlier = compare_local_to_world(outlier_cell, world_ok)
        self.assertEqual(outlier["verdict"], "local_outlier")

    def test_local_worker_e2e_k_anonymity_poisoning_rate_limit_and_cli(self) -> None:
        if str(WORKER_DIR) not in sys.path:
            sys.path.insert(0, str(WORKER_DIR))
        from local_server import DriftIndexStore, create_server

        store = DriftIndexStore(":memory:", k_anonymity=5, max_per_day=6, trim_fraction=0.10)
        srv = create_server("127.0.0.1", 0, store)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        endpoint = f"http://127.0.0.1:{port}"
        try:
            for i in range(4):
                p = build_share_payload([_make_session(f"s-{i}", tool_count=6)], install_id=f"{i:032x}")
                submit_share_payload(p, endpoint)
            w4 = query_world_index(
                endpoint, harness="opencode", harness_version="1.19.6",
                model="example-model-a", week_bucket="2026-W51",
            )
            self.assertEqual(w4["status"], "suppressed_k_anonymity")
            self.assertNotIn("metrics", w4)

            p5 = build_share_payload([_make_session("s-5", tool_count=6)], install_id=f"{5:032x}")
            submit_share_payload(p5, endpoint)
            w5 = query_world_index(
                endpoint, harness="opencode", harness_version="1.19.6",
                model="example-model-a", week_bucket="2026-W51",
            )
            self.assertEqual(w5["status"], "ok")
            self.assertEqual(w5["contributors"], 5)
            self.assertEqual(w5["metrics"]["tool_calls"], 6.0)

            for extra in range(6, 10):
                pe = build_share_payload([_make_session(f"s-{extra}", tool_count=6)], install_id=f"{extra:032x}")
                submit_share_payload(pe, endpoint)
            poison = build_share_payload([_make_session("s-p", tool_count=6)], install_id="f" * 32)
            poison["cells"][0]["metrics"]["tool_calls"] = 999999.0
            submit_share_payload(poison, endpoint)
            w_after = query_world_index(
                endpoint, harness="opencode", harness_version="1.19.6",
                model="example-model-a", week_bucket="2026-W51",
            )
            self.assertEqual(w_after["metrics"]["tool_calls"], 6.0)

            flood_id = "e" * 32
            for k_i in range(6):
                pf = build_share_payload([_make_session(f"f-{k_i}", tool_count=6)], install_id=flood_id)
                submit_share_payload(pf, endpoint)
            with self.assertRaises(RuntimeError):
                pf_over = build_share_payload([_make_session("f-over", tool_count=6)], install_id=flood_id)
                submit_share_payload(pf_over, endpoint)

            with tempfile.TemporaryDirectory() as td:
                trace_file = Path(td) / "sess.jsonl"
                trace_file.write_text(
                    json.dumps({
                        "session_id": "cli-1", "timestamp": "2026-12-15T12:00:00Z",
                        "harness": "opencode", "harness_version": "1.19.6",
                        "declared_model": "example-model-a", "response_model": "example-model-a",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                    }) + "\n",
                    encoding="utf-8",
                )
                buf_out, buf_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                    rc_dry = cli_main(["share", str(trace_file)])
                self.assertEqual(rc_dry, 0)
                self.assertIn("Exact anonymized payload", buf_out.getvalue())
                self.assertIn("Dry run only", buf_err.getvalue())

                buf_out2 = io.StringIO()
                with contextlib.redirect_stdout(buf_out2):
                    rc_world = cli_main(["world", str(trace_file), "--endpoint", endpoint])
                self.assertEqual(rc_world, 0)
                w_out = json.loads(buf_out2.getvalue())
                self.assertEqual(len(w_out["comparisons"]), 1)
                self.assertEqual(w_out["comparisons"][0]["index_status"], "ok")
        finally:
            srv.shutdown()
            srv.server_close()
            store.close()


if __name__ == "__main__":
    unittest.main()
