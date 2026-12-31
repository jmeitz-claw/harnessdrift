"""Hardening Round 4: Behavioral coverage targeting models, report, parsers, detector, attribution, and CLI edges."""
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
from harnessdrift.models import ChangePoint, SessionRecord, ToolEvent
from harnessdrift.parsers import classify_tool, detect_format, parse_file


class TestRound4MutationHardening(unittest.TestCase):
    def test_model_defaults_explicit(self) -> None:
        te = ToolEvent(name="Read")
        self.assertFalse(te.is_error)
        self.assertFalse(te.is_test_run)
        self.assertFalse(te.is_permission_prompt)
        cp = ChangePoint(index=1, timestamp="2026-12-10T00:00:00Z", session_id="s1", score=2.0, p_value=0.01, tool_mix_jsd=0.2)
        self.assertFalse(cp.confounded)

    def test_report_markdown_and_json_stable_and_drift(self) -> None:
        s1 = SessionRecord("s1", "2026-12-10T00:00:00Z", "claude_code", steps=2, tool_events=[ToolEvent("Edit", "edit")], assistant_texts=["Done."])
        fps = fingerprint_sessions([s1])
        rep = build_report_dict(fps, [], {"files_scanned": 1, "malformed_lines_skipped": 0})
        self.assertEqual(rep["summary"]["unverified_done_claims"], 0)
        self.assertEqual(rep["status"], "stable")
        md = render_markdown(rep)
        self.assertIn("No statistically significant behavioral change points", md)
        js = render_json(rep)
        parsed = json.loads(js)
        self.assertEqual(list(parsed.keys())[0], "tool")

        # Report with JSD > 0 and unverified claim == 1
        s2 = SessionRecord("s2", "2026-12-11T00:00:00Z", "claude_code", steps=2, tool_events=[ToolEvent("Edit", "edit")], assistant_texts=["All tests pass!"])
        fps2 = fingerprint_sessions([s2])
        cp = ChangePoint(index=0, timestamp="2026-12-11T00:00:00Z", session_id="s2", score=3.0, p_value=0.005, tool_mix_jsd=0.25, primary_cause="config_change", confidence=0.8, summary="Config shifted")
        rep2 = build_report_dict(fps2, [cp], {"files_scanned": 1, "malformed_lines_skipped": 0})
        self.assertEqual(rep2["summary"]["unverified_done_claims"], 1)
        md2 = render_markdown(rep2)
        self.assertIn("Tool-mix divergence (JSD)", md2)

    def test_parser_tool_classification_and_generic_api_formats(self) -> None:
        self.assertEqual(classify_tool("mcp__slack__post"), "mcp")
        self.assertEqual(classify_tool("grep_search"), "search")
        self.assertEqual(classify_tool("unknown_widget"), "other")
        self.assertEqual(detect_format([]), "generic")

        with tempfile.TemporaryDirectory() as td:
            # JSON array of generic OpenAI-style API traces with tool_calls & prompt_tokens_details
            p_arr = Path(td) / "traces.json"
            p_arr.write_text(json.dumps([
                {
                    "id": "tr-1",
                    "timestamp": 1765450000,
                    "harness": "custom",
                    "request": {"model": "gpt-4o"},
                    "response": {"model": "gpt-4o-2024-11-20", "system_fingerprint": "fp_1", "usage": {"prompt_tokens": 500, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 200}}},
                    "messages": [
                        {"role": "assistant", "content": "Checking", "tool_calls": [{"function": {"name": "Bash", "arguments": '{"command": "pytest"}'}}]},
                        {"role": "tool", "content": "exit code: 1"},
                    ],
                }
            ]), encoding="utf-8")
            sessions, skipped = parse_file(p_arr)
            self.assertEqual(skipped, 0)
            self.assertEqual(len(sessions), 1)
            s = sessions[0]
            self.assertEqual(s.declared_model, "gpt-4o")
            self.assertEqual(s.response_model, "gpt-4o-2024-11-20")
            self.assertEqual(s.system_fingerprint, "fp_1")
            self.assertEqual(s.cache_read_tokens, 200)
            self.assertTrue(s.tool_events[0].is_test_run)
            self.assertTrue(s.tool_events[0].is_error)

            # OpenCode error tool part
            p_oc = Path(td) / "oc_err.json"
            p_oc.write_text(json.dumps({
                "id": "oc-err",
                "harness": "opencode",
                "model": {"providerID": "anthropic", "modelID": "claude-sonnet-4-5"},
                "messages": [{
                    "role": "assistant",
                    "parts": [{"type": "tool", "tool": "bash", "state": {"status": "error", "input": {"command": "npm test"}, "output": "Permission denied"}}],
                }],
            }), encoding="utf-8")
            oc_sessions, _ = parse_file(p_oc)
            self.assertEqual(len(oc_sessions), 1)
            self.assertTrue(oc_sessions[0].tool_events[0].is_error)
            self.assertTrue(oc_sessions[0].tool_events[0].is_permission_prompt)

    def test_attribution_config_and_skills_only_and_partial_edge(self) -> None:
        # Config-only change
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"cfg-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-v2" if after else "cfg-v1",
                    skills=("review", "lint") if after else ("review",),
                    steps=12 if after else 3,
                    input_tokens=10000 if after else 2000,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        # Both config and skills changed simultaneously -> confounded
        self.assertTrue(cps[0].confounded)

        # Skills-only change (config constant)
        for s in sessions:
            s.config_hash = "cfg-v1"
        fps2 = fingerprint_sessions(sessions)
        cps2 = attribute_all(fps2, detect_change_points(fps2))
        self.assertEqual(len(cps2), 1)
        self.assertEqual(cps2[0].primary_cause, "mcp_or_skills_change")
        self.assertIn("skills", cps2[0].candidates[0].evidence)

    def test_detector_edge_cases(self) -> None:
        self.assertEqual(jensen_shannon_divergence({}, {"read": 1.0}), 0.0)
        # min_window < 2 gets clamped to 2
        s = [SessionRecord(f"s{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "codex", steps=10 if i >= 3 else 1) for i in range(6)]
        cps = detect_change_points(fingerprint_sessions(s), min_window=1, n_permutations=200)
        self.assertIsInstance(cps, list)

    def test_cli_markdown_output_file_and_fingerprint_and_empty_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "report.md"
            log = Path(td) / "one.jsonl"
            log.write_text(json.dumps({"session_id": "x1", "timestamp": "2026-12-10T00:00:00Z", "steps": 3}), encoding="utf-8")
            rc = cli_main(["analyze", str(log), "--format", "markdown", "--output", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertIn("HarnessDrift Report", out_md.read_text(encoding="utf-8"))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc2 = cli_main(["fingerprint", str(log)])
            self.assertEqual(rc2, 0)
            self.assertEqual(len(json.loads(buf.getvalue())), 1)

            # Empty/missing path returns exit code 2
            rc3 = cli_main(["analyze", str(Path(td) / "missing.jsonl")])
            self.assertEqual(rc3, 2)


if __name__ == "__main__":
    unittest.main()
