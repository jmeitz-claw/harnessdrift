"""Hardening Round 2: Scale, Unicode, chronological ordering, and multi-change-point detection."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from harnessdrift import (
    attribute_all,
    detect_change_points,
    fingerprint_sessions,
    load_sessions,
)
from harnessdrift.models import SessionRecord, ToolEvent


class TestRound2ScaleAndUnicode(unittest.TestCase):
    def test_large_claude_log_fast_parse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "huge.jsonl"
            lines = []
            for i in range(1500):
                lines.append(json.dumps({
                    "type": "assistant",
                    "sessionId": "huge-1",
                    "timestamp": f"2026-12-15T10:{(i // 60) % 60:02d}:{i % 60:02d}Z",
                    "version": "2.1.345",
                    "message": {
                        "model": "claude-sonnet-4-5",
                        "content": [{"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"file_path": f"f{i}.py"}}],
                        "usage": {"input_tokens": 100, "output_tokens": 20},
                    },
                }))
            p.write_text("\n".join(lines), encoding="utf-8")
            t0 = time.monotonic()
            sessions, _ = load_sessions([str(p)])
            elapsed = time.monotonic() - t0
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].steps, 1500)
            self.assertLess(elapsed, 3.0)

    def test_unicode_session_content_and_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Write files in reverse timestamp order with unicode names/content
            p_late = Path(td) / "a_first_alpha.jsonl"
            p_early = Path(td) / "z_last_alpha.jsonl"
            p_late.write_text(json.dumps({
                "session_id": "ses-日本語-2",
                "timestamp": "2026-12-20T12:00:00Z",
                "harness": "opencode",
                "model": "claude-sonnet-4-5",
                "steps": 3,
                "messages": [{"role": "assistant", "content": "修正完了 🚀 مرحبا"}],
            }), encoding="utf-8")
            p_early.write_text(json.dumps({
                "session_id": "ses-日本語-1",
                "timestamp": "2026-12-10T12:00:00Z",
                "harness": "opencode",
                "model": "claude-sonnet-4-5",
                "steps": 2,
                "messages": [{"role": "assistant", "content": "開始"}],
            }), encoding="utf-8")
            sessions, _ = load_sessions([td])
            self.assertEqual([s.session_id for s in sessions], ["ses-日本語-1", "ses-日本語-2"])

    def test_multiple_change_points_binary_segmentation(self) -> None:
        # 24 sessions: 0..7 baseline, 8..15 harness update (steps & tokens jump), 16..23 model swap (errors & unverified done jump)
        sessions = []
        for i in range(24):
            if i < 8:
                hv, dm = "2.1.345", "claude-sonnet-4-5"
                steps, tokens = 3 + (i % 2), 2000 + (i % 2) * 100
                tools = [ToolEvent("Read", "read"), ToolEvent("Edit", "edit"), ToolEvent("Bash", "shell", is_test_run=True, command="pytest")]
                texts = ["All tests pass!"]
            elif i < 16:
                hv, dm = "2.1.346", "claude-sonnet-4-5"
                steps, tokens = 12 + (i % 2), 14000 + (i % 2) * 200
                tools = [ToolEvent("Read", "read")] * 6 + [ToolEvent("Edit", "edit"), ToolEvent("Bash", "shell", is_test_run=True, command="pytest")]
                texts = ["All tests pass!"]
            else:
                hv, dm = "2.1.346", "claude-opus-4-5"
                steps, tokens = 25 + (i % 2), 32000 + (i % 2) * 300
                tools = [ToolEvent("Bash", "shell", is_error=True, command="make")] * 8
                texts = ["All tests pass and verified!"]
            sessions.append(
                SessionRecord(
                    session_id=f"multi-{i:02d}",
                    timestamp=f"2026-12-{1 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version=hv,
                    declared_model=dm,
                    response_model=dm,
                    config_hash="cfg-1",
                    steps=steps,
                    tool_events=tools,
                    input_tokens=tokens,
                    assistant_texts=texts,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps, min_window=4))
        self.assertGreaterEqual(len(cps), 2)
        causes = {cp.primary_cause for cp in cps}
        self.assertIn("harness_version_change", causes)
        self.assertIn("declared_model_change", causes)


if __name__ == "__main__":
    unittest.main()
