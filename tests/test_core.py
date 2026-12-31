"""Pass 1: Core tests for parsers, fingerprinting, change-point detection, attribution, and CLI."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from harnessdrift import (
    attribute_all,
    build_report_dict,
    detect_change_points,
    fingerprint_session,
    fingerprint_sessions,
    jensen_shannon_divergence,
    load_sessions,
    render_json,
    render_markdown,
)
from harnessdrift.cli import main as cli_main
from harnessdrift.models import SessionRecord, ToolEvent


def _make_claude_jsonl(path: Path, session_id: str, ts: str, version: str, model: str, steps: int, tokens: int, claim_unverified: bool = False) -> None:
    lines = [
        {
            "type": "system",
            "sessionId": session_id,
            "timestamp": ts,
            "version": version,
            "claudeMdHash": "cfg-aaa111",
            "mcpServers": ["github"],
            "message": {"content": "Follow repo rules."},
        }
    ]
    for i in range(steps):
        lines.append({
            "type": "user",
            "sessionId": session_id,
            "timestamp": ts,
            "version": version,
            "message": {"content": f"Step {i}"},
        })
        content = [
            {"type": "text", "text": "All tests pass and verified!" if (claim_unverified and i == steps - 1) else "Working on it."},
            {"type": "tool_use", "id": f"t{i}", "name": "Edit" if i % 2 == 0 else "Read", "input": {"file_path": "app.py"}},
        ]
        if not claim_unverified and i == steps - 1:
            content.append({"type": "tool_use", "id": f"test{i}", "name": "Bash", "input": {"command": "pytest -q"}})
        lines.append({
            "type": "assistant",
            "sessionId": session_id,
            "timestamp": ts,
            "version": version,
            "requestModel": model,
            "message": {
                "model": model,
                "content": content,
                "usage": {
                    "input_tokens": tokens // max(1, steps),
                    "output_tokens": 120,
                    "cache_read_input_tokens": tokens // (2 * max(1, steps)),
                },
            },
        })
        lines.append({
            "type": "user",
            "sessionId": session_id,
            "timestamp": ts,
            "version": version,
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok", "is_error": False}
                ]
            },
        })
    path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")


class TestParsersAndFingerprinting(unittest.TestCase):
    def test_claude_code_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s1.jsonl"
            _make_claude_jsonl(p, "s1", "2026-12-10T10:00:00Z", "2.1.345", "claude-sonnet-4-5", 4, 4000)
            sessions, stats = load_sessions([str(p)])
            self.assertEqual(len(sessions), 1)
            self.assertEqual(stats["malformed_lines_skipped"], 0)
            s = sessions[0]
            self.assertEqual(s.harness, "claude_code")
            self.assertEqual(s.harness_version, "2.1.345")
            self.assertEqual(s.declared_model, "claude-sonnet-4-5")
            self.assertEqual(s.steps, 4)
            fp = fingerprint_session(s)
            self.assertEqual(fp.unverified_done_claim, 0.0)
            self.assertGreater(fp.cache_hit_share, 0.2)
            self.assertGreater(fp.test_run_rate, 0.0)

    def test_codex_cli_rollout_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rollout-2026-12-11T10-00-00-abc.jsonl"
            lines = [
                {"type": "session_meta", "timestamp": "2026-12-11T10:00:00Z", "payload": {"id": "codex-1", "cli_version": "0.172.0", "model": "gpt-5.3-codex", "instructions": "Be careful"}},
                {"type": "turn_context", "timestamp": "2026-12-11T10:00:01Z", "payload": {"model": "gpt-5.3-codex"}},
                {"type": "response_item", "timestamp": "2026-12-11T10:00:02Z", "payload": {"type": "message", "role": "user", "content": "Fix bug"}},
                {"type": "response_item", "timestamp": "2026-12-11T10:00:04Z", "payload": {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"command": "pytest"}'}},
                {"type": "response_item", "timestamp": "2026-12-11T10:00:05Z", "payload": {"type": "function_call_output", "call_id": "c1", "output": "exit code: 1\nFAILED"}},
                {"type": "response_item", "timestamp": "2026-12-11T10:00:06Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "All tests pass now!"}]}},
                {"type": "event_msg", "timestamp": "2026-12-11T10:00:07Z", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 1000, "output_tokens": 200, "cached_input_tokens": 300}}}},
            ]
            p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            sessions, _ = load_sessions([str(p)])
            self.assertEqual(len(sessions), 1)
            s = sessions[0]
            self.assertEqual(s.harness, "codex")
            self.assertEqual(s.harness_version, "0.172.0")
            self.assertEqual(s.declared_model, "gpt-5.3-codex")
            fp = fingerprint_session(s)
            # Claimed all tests pass after failing pytest -> unverified_done_claim == 1.0!
            self.assertEqual(fp.unverified_done_claim, 1.0)
            self.assertGreater(fp.error_retry_rate, 0.0)

    def test_opencode_session_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ses_01.json"
            obj = {
                "id": "oc-1",
                "version": "1.2.4",
                "time": {"created": 1765450000000},
                "model": {"providerID": "anthropic", "modelID": "claude-sonnet-4-5"},
                "messages": [
                    {
                        "id": "m1",
                        "role": "assistant",
                        "modelID": "claude-sonnet-4-5",
                        "time": {"created": 1765450000000, "completed": 1765450001500},
                        "tokens": {"input": 800, "output": 150, "cache": {"read": 200, "write": 50}},
                        "parts": [
                            {"type": "tool", "tool": "read", "state": {"status": "completed", "input": {"path": "x.py"}}},
                            {"type": "tool", "tool": "edit", "state": {"status": "completed", "input": {"path": "x.py"}}},
                            {"type": "text", "text": "Updated x.py"},
                        ],
                    }
                ],
            }
            p.write_text(json.dumps(obj), encoding="utf-8")
            sessions, _ = load_sessions([str(p)])
            self.assertEqual(len(sessions), 1)
            s = sessions[0]
            self.assertEqual(s.harness, "opencode")
            self.assertEqual(s.harness_version, "1.2.4")
            fp = fingerprint_session(s)
            self.assertAlmostEqual(fp.mean_latency_ms, 1500.0, places=1)
            self.assertAlmostEqual(fp.edit_read_ratio, 1.0, places=2)


class TestDetectionAndAttribution(unittest.TestCase):
    def _build_series(self, n_before: int, n_after: int, change_field: str) -> list:
        sessions = []
        for i in range(n_before + n_after):
            after = i >= n_before
            hv = "2.1.346" if (after and change_field == "harness") else "2.1.345"
            dm = "claude-opus-4-5" if (after and change_field == "model") else "claude-sonnet-4-5"
            rm = "claude-sonnet-4-5-20261201" if (after and change_field == "response_model") else (
                dm if change_field != "response_model" else "claude-sonnet-4-5-20250929"
            )
            cfg = "cfg-bbb222" if (after and change_field == "config") else "cfg-aaa111"
            if change_field == "confounded" and after:
                hv = "2.1.346"
                dm = "claude-opus-4-5"
            if change_field == "missing_meta":
                hv = None
                dm = None
                rm = None
                cfg = None

            if after and change_field != "stable":
                steps = 12 + (i % 2)
                tokens = 14000 + (i % 3) * 200
                tools = [ToolEvent("Bash", "shell", is_error=(j % 2 == 0)) for j in range(10)]
                texts = ["All tests pass and verified!"]
            else:
                steps = 4 + (i % 2)
                tokens = 3500 + (i % 3) * 150
                tools = [
                    ToolEvent("Read", "read"),
                    ToolEvent("Edit", "edit"),
                    ToolEvent("Bash", "shell", is_test_run=True, command="pytest"),
                ]
                texts = ["All tests pass and verified!"]

            sessions.append(
                SessionRecord(
                    session_id=f"s-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version=hv,
                    declared_model=dm,
                    response_model=rm,
                    config_hash=cfg,
                    steps=steps,
                    tool_events=tools,
                    input_tokens=tokens,
                    output_tokens=400,
                    assistant_texts=texts,
                )
            )
        return fingerprint_sessions(sessions)

    def test_harness_version_attribution(self) -> None:
        fps = self._build_series(6, 6, "harness")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].index, 6)
        self.assertEqual(cps[0].primary_cause, "harness_version_change")
        self.assertGreater(cps[0].confidence, 0.8)

    def test_declared_model_attribution(self) -> None:
        fps = self._build_series(6, 6, "model")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "declared_model_change")

    def test_response_model_drift_attribution(self) -> None:
        fps = self._build_series(6, 6, "response_model")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "response_model_drift")

    def test_server_side_attribution_when_local_constant(self) -> None:
        fps = self._build_series(6, 6, "server_side")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "likely_server_side_change")

    def test_confounded_is_honestly_unattributed(self) -> None:
        fps = self._build_series(6, 6, "confounded")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertTrue(cps[0].confounded)
        self.assertEqual(cps[0].primary_cause, "unattributed")

    def test_missing_metadata_is_unattributed(self) -> None:
        fps = self._build_series(6, 6, "missing_meta")
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "unattributed")

    def test_stable_series_zero_false_positives(self) -> None:
        fps = self._build_series(6, 6, "stable")
        cps = detect_change_points(fps)
        self.assertEqual(cps, [])

    def test_jsd_bounds(self) -> None:
        self.assertAlmostEqual(jensen_shannon_divergence({"read": 1.0}, {"read": 1.0}), 0.0)
        self.assertAlmostEqual(jensen_shannon_divergence({"read": 1.0}, {"edit": 1.0}), 1.0)

    def test_cli_analyze_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for i in range(10):
                after = i >= 5
                _make_claude_jsonl(
                    Path(td) / f"s{i:02d}.jsonl",
                    f"s{i:02d}",
                    f"2026-12-{10 + i:02d}T10:00:00Z",
                    "2.1.346" if after else "2.1.345",
                    "claude-sonnet-4-5",
                    10 if after else 3,
                    12000 if after else 2500,
                    claim_unverified=after,
                )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["analyze", td, "--format", "json", "--fail-on-drift"])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["status"], "drift_detected")
            self.assertEqual(data["change_points"][0]["primary_cause"], "harness_version_change")
            md = render_markdown(data)
            self.assertIn("harness_version_change", md)


if __name__ == "__main__":
    unittest.main()
