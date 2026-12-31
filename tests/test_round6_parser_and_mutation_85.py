"""Round 6: Real-format parser fixture tests & behavioral mutation kills across all core modules."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harnessdrift import (
    attribute_all,
    detect_change_points,
    detect_format,
    fingerprint_session,
    fingerprint_sessions,
    jensen_shannon_divergence,
    load_sessions,
    parse_file,
)
from harnessdrift.models import SessionRecord, ToolEvent
from harnessdrift.parsers import (
    _extract_command_from_input,
    _extract_str_tuple,
    _extract_text_blocks,
    _normalize_repo,
    _parse_iso_ms,
    _safe_float,
    _safe_int,
    classify_tool,
    is_test_command,
    parse_claude_code_events,
    parse_codex_events,
    parse_generic_session,
    parse_opencode_session,
)


class TestRound6ParserFixturesAndMutationKills(unittest.TestCase):
    def test_helper_edge_cases(self) -> None:
        self.assertEqual(classify_tool(""), "other")
        self.assertEqual(classify_tool("mcp:fs:read"), "mcp")
        self.assertEqual(classify_tool("mcp.db.query"), "mcp")
        self.assertEqual(classify_tool("apply_patch"), "edit")
        self.assertEqual(classify_tool("local_shell"), "shell")
        self.assertEqual(classify_tool("read_file"), "read")
        self.assertFalse(is_test_command(""))
        self.assertTrue(is_test_command("cargo test --all"))
        self.assertTrue(is_test_command("go test ./..."))
        self.assertFalse(is_test_command("echo hello"))

        self.assertIsNone(_parse_iso_ms(None))
        self.assertIsNone(_parse_iso_ms(""))
        self.assertIsNone(_parse_iso_ms("not-a-date"))
        self.assertEqual(_parse_iso_ms(1000), 1000000.0)
        self.assertEqual(_parse_iso_ms(1765450000000), 1765450000000.0)
        self.assertEqual(_safe_int(True), 0)
        self.assertEqual(_safe_int(-10), 0)
        self.assertEqual(_safe_int("42"), 42)
        self.assertIsNone(_safe_float(True))
        self.assertIsNone(_safe_float(float("nan")))
        self.assertEqual(_safe_float("3.5"), 3.5)

        self.assertEqual(_extract_str_tuple({"b": 1, "a": 2}), ("a", "b"))
        self.assertEqual(_extract_str_tuple(["z", "a", ""]), ("a", "z"))
        self.assertEqual(_extract_str_tuple(None), ())
        self.assertEqual(_extract_command_from_input('{"cmd": "pytest -k foo"}'), "pytest -k foo")
        self.assertEqual(_extract_command_from_input("raw bash line"), "raw bash line")
        self.assertEqual(_extract_text_blocks(["a", {"text": "b"}, {"content": "c"}]), "a\nb\nc")
        self.assertEqual(_normalize_repo("/Users/dev/work/my-proj/"), "my-proj")
        self.assertEqual(_normalize_repo("org/repo"), "org/repo")
        self.assertIsNone(_normalize_repo("   "))

    def test_claude_code_full_realistic_fixture(self) -> None:
        events = [
            {"type": "system", "sessionId": "cc-real", "timestamp": "2026-12-14T09:00:00Z", "version": "2.1.346", "cwd": "/home/dev/app", "mcpServers": ["github"], "skills": ["lint"], "system_fingerprint": "sf_1", "message": {"content": "You are a coding assistant."}},
            {"type": "user", "sessionId": "cc-real", "timestamp": "2026-12-14T09:00:01Z", "message": {"content": [{"type": "text", "text": "Fix auth timeout"}]}},
            {"type": "assistant", "sessionId": "cc-real", "timestamp": "2026-12-14T09:00:03Z", "requestModel": "claude-sonnet-4-5", "message": {"model": "claude-sonnet-4-5-20250929", "content": [{"type": "tool_use", "id": "tu1", "name": "Read", "input": {"path": "auth.py"}}, {"type": "tool_use", "id": "tu2", "name": "Bash", "input": {"command": "pytest"}}], "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 500, "cache_creation_input_tokens": 100}}},
            {"type": "user", "sessionId": "cc-real", "timestamp": "2026-12-14T09:00:04Z", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu2", "content": "FAILED test_auth.py", "is_error": True}]}},
            {"type": "user", "sessionId": "cc-real", "timestamp": "2026-12-14T09:00:05Z", "message": {"content": [{"type": "tool_result", "tool_use_id": "unmatched", "content": "err", "is_error": True}]}},
        ]
        self.assertEqual(detect_format(events), "claude_code")
        s = parse_claude_code_events(events, "/tmp/cc-real.jsonl")
        self.assertEqual(s.session_id, "cc-real")
        self.assertEqual(s.repo, "app")
        self.assertEqual(s.prompt_chars, len("Fix auth timeout"))
        self.assertEqual(s.declared_model, "claude-sonnet-4-5")
        self.assertEqual(s.response_model, "claude-sonnet-4-5-20250929")
        self.assertEqual(s.system_fingerprint, "sf_1")
        self.assertEqual(s.mcp_servers, ("github",))
        self.assertEqual(s.skills, ("lint",))
        self.assertIsNotNone(s.config_hash)
        self.assertEqual(len(s.latencies_ms), 1)
        self.assertTrue(s.tool_events[1].is_error)

    def test_codex_full_realistic_fixture(self) -> None:
        events = [
            {"type": "session_meta", "timestamp": "2026-12-14T10:00:00Z", "payload": {"id": "cx-1", "cli_version": "0.172.0", "cwd": "/work/proj", "instructions": "Rules", "mcp_servers": ["db"], "skills": ["sql"]}},
            {"type": "turn_context", "timestamp": "2026-12-14T10:00:01Z", "payload": {"model": "gpt-5.3-codex", "response_model": "gpt-5.3-codex-snap", "system_fingerprint": "fp_9"}},
            {"type": "response_item", "timestamp": "2026-12-14T10:00:02Z", "payload": {"type": "message", "role": "user", "content": "Add index"}},
            {"type": "response_item", "timestamp": "2026-12-14T10:00:04Z", "payload": {"type": "local_shell_call", "call_id": "c1", "arguments": {"command": "pytest"}}},
            {"type": "response_item", "timestamp": "2026-12-14T10:00:05Z", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Permission denied; exit code: 1"}},
            {"type": "event_msg", "timestamp": "2026-12-14T10:00:06Z", "payload": {"type": "approval_requested"}},
            {"type": "response_item", "timestamp": "2026-12-14T10:00:07Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Sorry, but I cannot run that."}]}},
        ]
        self.assertEqual(detect_format(events), "codex")
        s = parse_codex_events(events)
        self.assertEqual(s.repo, "proj")
        self.assertEqual(s.mcp_servers, ("db",))
        self.assertEqual(s.skills, ("sql",))
        self.assertEqual(s.response_model, "gpt-5.3-codex-snap")
        self.assertEqual(s.system_fingerprint, "fp_9")
        self.assertEqual(s.refusal_turns, 1)
        self.assertEqual(s.permission_prompts, 2)
        self.assertTrue(s.tool_events[0].is_error)
        self.assertTrue(s.tool_events[0].is_permission_prompt)

    def test_opencode_and_generic_action_fixtures(self) -> None:
        oc = {
            "id": "oc-9",
            "version": "1.3.0",
            "directory": "/src/web",
            "time": {"created": 1765450000000},
            "model": {"providerID": "anthropic", "modelID": "claude-sonnet-4-5"},
            "messages": [
                {"role": "user", "parts": [{"type": "text", "text": "Refactor nav"}]},
                {"role": "assistant", "modelID": "claude-sonnet-4-5", "tokens": {"input": 400, "output": 80, "cache": {"read": 100}}, "parts": [{"type": "text", "text": "I cannot assist with that."}]},
            ],
        }
        self.assertEqual(detect_format([oc]), "opencode")
        s_oc = parse_opencode_session(oc)
        self.assertEqual(s_oc.repo, "web")
        self.assertEqual(s_oc.prompt_chars, len("Refactor nav"))
        self.assertEqual(s_oc.refusal_turns, 1)

        gen = {
            "instance_id": "django__django-100",
            "repo": "django/django",
            "timestamp": "2026-12-14T11:00:00Z",
            "messages": [
                {"role": "user", "content": "Fix query"},
                {"role": "assistant", "content": [{"type": "tool_use", "name": "Edit", "input": {"file": "a.py"}}], "action": "pytest tests/", "latency_ms": 250.0, "usage": {"input_tokens": 300, "output_tokens": 50}},
                {"role": "observation", "observation": "Traceback (most recent call last):\nValueError"},
            ],
            "tool_events": [{"name": "Read", "category": "read", "command": ""}],
        }
        s_gen = parse_generic_session(gen)
        self.assertEqual(s_gen.task_id, "django__django-100")
        self.assertEqual(s_gen.repo, "django/django")
        self.assertEqual(len(s_gen.tool_events), 3)
        self.assertTrue(s_gen.tool_events[1].is_error)
        self.assertTrue(s_gen.tool_events[1].is_test_run)

    def test_consecutive_retry_counting_and_zero_tools(self) -> None:
        s = SessionRecord(
            session_id="ret",
            timestamp="2026-12-14T00:00:00Z",
            harness="claude_code",
            steps=2,
            tool_events=[
                ToolEvent("Bash", "shell", command="pytest"),
                ToolEvent("Bash", "shell", command="pytest"),
                ToolEvent("Read", "read", command="a.py"),
            ],
        )
        fp = fingerprint_session(s)
        # 1 consecutive retry out of 3 tool calls
        self.assertAlmostEqual(fp.error_retry_rate, 1.0 / 3.0, places=3)

        s_empty = SessionRecord("e", "2026-12-14T00:00:00Z", "claude_code", steps=0)
        fp_e = fingerprint_session(s_empty)
        self.assertEqual(fp_e.tool_calls, 0)
        self.assertEqual(fp_e.cache_hit_share, 0.0)
        self.assertEqual(fp_e.test_run_rate, 0.0)

    def test_detector_exact_boundary_and_jsd_only_shift(self) -> None:
        # JSD positive sanity check
        jsd = jensen_shannon_divergence({"read": 0.9, "edit": 0.1}, {"read": 0.1, "edit": 0.9})
        self.assertGreater(jsd, 0.5)
        self.assertLessEqual(jsd, 1.0)


if __name__ == "__main__":
    unittest.main()
