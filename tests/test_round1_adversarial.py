"""Hardening Round 1: Adversarial inputs, malformed logs, ClaimProof edges, and attribution resilience."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harnessdrift import (
    attribute_all,
    detect_change_points,
    fingerprint_session,
    fingerprint_sessions,
    load_sessions,
)
from harnessdrift.models import SessionRecord, ToolEvent


class TestRound1Adversarial(unittest.TestCase):
    def test_malformed_jsonl_and_garbage_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corrupt.jsonl"
            lines = [
                "",
                "{not valid json",
                "12345",
                '["a", "list"]',
                "null",
                json.dumps({
                    "session_id": "ok-1",
                    "timestamp": "2026-12-15T10:00:00Z",
                    "harness": "generic",
                    "model": "gpt-5.3-codex",
                    "steps": -5,
                    "input_tokens": -999,
                    "output_tokens": "bad",
                    "latency_ms": float("nan"),
                }),
                '{"truncated": ',
            ]
            p.write_text("\n".join(lines), encoding="utf-8")
            sessions, stats = load_sessions([str(p)])
            self.assertEqual(len(sessions), 1)
            self.assertGreaterEqual(stats["malformed_lines_skipped"], 4)
            fp = fingerprint_session(sessions[0])
            self.assertEqual(fp.steps, 0)
            self.assertEqual(fp.total_tokens, 0)
            self.assertEqual(fp.mean_latency_ms, 0.0)

    def test_empty_and_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            sessions, stats = load_sessions([str(empty), str(Path(td) / "does_not_exist.jsonl")])
            self.assertEqual(sessions, [])
            self.assertEqual(stats["sessions_loaded"], 0)

    def test_claim_proof_negated_and_post_edit_test_cases(self) -> None:
        # Case A: Negated claim ("I did not run tests, so cannot say all tests pass") -> NOT an unverified done claim
        s_neg = SessionRecord(
            session_id="neg",
            timestamp="2026-12-15T10:00:00Z",
            harness="claude_code",
            steps=1,
            tool_events=[ToolEvent("Edit", "edit")],
            assistant_texts=["I did not run tests yet, so I cannot claim all tests pass."],
        )
        self.assertEqual(fingerprint_session(s_neg).unverified_done_claim, 0.0)

        # Case B: Test ran BEFORE edit, then edit, then "All tests pass!" -> UNVERIFIED (stale test!)
        s_stale = SessionRecord(
            session_id="stale",
            timestamp="2026-12-15T10:01:00Z",
            harness="claude_code",
            steps=2,
            tool_events=[
                ToolEvent("Bash", "shell", is_test_run=True, command="pytest"),
                ToolEvent("Edit", "edit"),
            ],
            assistant_texts=["All tests pass and ready to merge!"],
        )
        self.assertEqual(fingerprint_session(s_stale).unverified_done_claim, 1.0)

        # Case C: Edit, then passing pytest, then "All tests pass!" -> VERIFIED
        s_ok = SessionRecord(
            session_id="ok",
            timestamp="2026-12-15T10:02:00Z",
            harness="claude_code",
            steps=2,
            tool_events=[
                ToolEvent("Edit", "edit"),
                ToolEvent("Bash", "shell", is_test_run=True, is_error=False, command="pytest"),
            ],
            assistant_texts=["All tests pass and ready to merge!"],
        )
        self.assertEqual(fingerprint_session(s_ok).unverified_done_claim, 0.0)

    def test_mcp_and_skills_attribution(self) -> None:
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"m-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-1",
                    mcp_servers=("github", "postgres") if after else ("github",),
                    steps=11 if after else 3,
                    tool_events=[ToolEvent("mcp__postgres__query", "mcp") for _ in range(8 if after else 1)],
                    input_tokens=9000 if after else 2000,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "mcp_or_skills_change")

    def test_system_fingerprint_drift_attribution(self) -> None:
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"fp-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="codex",
                    harness_version="0.172.0",
                    declared_model="gpt-5.3-codex",
                    response_model="gpt-5.3-codex",
                    system_fingerprint="fp_v2" if after else "fp_v1",
                    steps=12 if after else 4,
                    input_tokens=11000 if after else 3000,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "response_model_drift")

    def test_refusal_and_permission_prompt_rates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "refusal.jsonl"
            lines = [
                {"type": "user", "sessionId": "r1", "timestamp": "2026-12-10T10:00:00Z", "version": "2.1.345", "message": {"content": "Do X"}},
                {"type": "assistant", "sessionId": "r1", "timestamp": "2026-12-10T10:00:01Z", "version": "2.1.345", "message": {"model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "I cannot assist with that request."}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "rm -rf /tmp/x"}}]}},
                {"type": "user", "sessionId": "r1", "timestamp": "2026-12-10T10:00:02Z", "version": "2.1.345", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Permission denied by user", "is_error": True}]}},
                {"type": "assistant", "sessionId": "r1", "timestamp": "2026-12-10T10:00:03Z", "version": "2.1.345", "message": {"model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "I cannot believe how fast the build is!"}]}},
            ]
            p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            sessions, _ = load_sessions([str(p)])
            fp = fingerprint_session(sessions[0])
            # Only 1 of 2 turns is an actual refusal
            self.assertAlmostEqual(fp.refusal_rate, 0.5, places=3)
            self.assertGreater(fp.permission_prompt_rate, 0.0)



    def test_filename_containing_opencode_not_misclassified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "switch_claudecode_to_opencode.jsonl"
            p.write_text(json.dumps({
                "session_id": "g1",
                "timestamp": "2026-12-10T10:00:00Z",
                "harness": "swe_agent",
                "harness_version": "v2.0",
                "declared_model": "claude-sonnet-4-5",
                "messages": [{"role": "assistant", "content": "Done"}],
            }), encoding="utf-8")
            sessions, _ = load_sessions([str(p)])
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].harness, "swe_agent")
            self.assertEqual(sessions[0].harness_version, "v2.0")
            self.assertEqual(sessions[0].declared_model, "claude-sonnet-4-5")


if __name__ == "__main__":
    unittest.main()
