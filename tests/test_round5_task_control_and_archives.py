"""Round 5: Passive task-difficulty control (task_mix_shift, paired tasks) and .gz/.zst compressed archives."""
from __future__ import annotations

import gzip
import io
import json
import os
import stat
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from harnessdrift import (
    attribute_all,
    classify_prompt_bucket,
    compare_paired_tasks,
    detect_change_points,
    fingerprint_sessions,
    load_sessions,
    parse_file,
)
from harnessdrift.cli import main as cli_main
from harnessdrift.models import SessionRecord, ToolEvent


class TestTaskDifficultyControl(unittest.TestCase):
    def test_prompt_bucket_classification(self) -> None:
        self.assertEqual(classify_prompt_bucket(0), "unknown")
        self.assertEqual(classify_prompt_bucket(120), "short")
        self.assertEqual(classify_prompt_bucket(900), "medium")
        self.assertEqual(classify_prompt_bucket(2500), "long")

    def test_repo_shift_attributes_to_task_mix_shift_not_server_side(self) -> None:
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"tm-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-1",
                    repo=f"org/hard-repo-{i}" if after else "org/easy-repo",
                    prompt_chars=2400 if after else 250,
                    steps=16 if after else 4,
                    input_tokens=15000 if after else 2500,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "task_mix_shift")
        self.assertGreaterEqual(cps[0].confidence, 0.7)
        # Secondary candidate still mentions likely_server_side_change at lower confidence
        causes = [c.cause for c in cps[0].candidates]
        self.assertEqual(causes[0], "task_mix_shift")
        self.assertIn("likely_server_side_change", causes)

    def test_same_repo_and_stable_prompts_still_attributes_server_side(self) -> None:
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"ss-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-1",
                    repo="org/same-repo",
                    prompt_chars=600 + (i % 2) * 20,
                    steps=16 if after else 4,
                    input_tokens=15000 if after else 2500,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "likely_server_side_change")

    def test_prompt_length_shift_alone_triggers_task_mix_shift(self) -> None:
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"pl-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-1",
                    repo="org/same-repo",
                    prompt_chars=3000 + (i % 3) * 50 if after else 200 + (i % 3) * 10,
                    steps=14 if after else 4,
                    input_tokens=12000 if after else 2500,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "task_mix_shift")

    def test_paired_per_task_comparison_cancels_task_difficulty(self) -> None:
        # Tasks have wildly varying difficulty (steps 3 to 50), but baseline == candidate per task
        base = []
        cand_same = []
        cand_drift = []
        for i, diff in enumerate([3, 8, 15, 22, 30, 40, 50, 12]):
            tid = f"repo__issue-{i}"
            base.append(SessionRecord(f"b{i}", f"2026-12-1{i}T00:00:00Z", "claude_code", task_id=tid, steps=diff, input_tokens=diff * 500))
            cand_same.append(SessionRecord(f"cs{i}", f"2026-12-2{i}T00:00:00Z", "claude_code", task_id=tid, steps=diff, input_tokens=diff * 500))
            cand_drift.append(SessionRecord(f"cd{i}", f"2026-12-2{i}T00:00:00Z", "claude_code", task_id=tid, steps=diff + 10, input_tokens=(diff + 10) * 500))

        res_same = compare_paired_tasks(fingerprint_sessions(base), fingerprint_sessions(cand_same))
        self.assertEqual(res_same["status"], "paired_stable")
        self.assertEqual(res_same["paired_tasks"], 8)
        self.assertEqual(res_same["significant_shifts"], [])

        res_drift = compare_paired_tasks(fingerprint_sessions(base), fingerprint_sessions(cand_drift))
        self.assertEqual(res_drift["status"], "paired_drift_detected")
        self.assertEqual(res_drift["paired_tasks"], 8)
        shifted_metrics = {m["metric"] for m in res_drift["significant_shifts"]}
        self.assertIn("steps", shifted_metrics)

    def test_paired_no_shared_tasks_and_cli_subcommand(self) -> None:
        b = fingerprint_sessions([SessionRecord("b1", "2026-12-10T00:00:00Z", "codex", task_id="t1", steps=4)])
        c = fingerprint_sessions([SessionRecord("c1", "2026-12-11T00:00:00Z", "codex", task_id="t2", steps=9)])
        self.assertEqual(compare_paired_tasks(b, c)["status"], "no_shared_tasks")

        with tempfile.TemporaryDirectory() as td:
            pb = Path(td) / "base.jsonl"
            pc = Path(td) / "cand.jsonl"
            pb.write_text("\n".join(json.dumps({"session_id": f"b{i}", "instance_id": f"id-{i}", "timestamp": f"2026-12-1{i}T00:00:00Z", "steps": 4 + i}) for i in range(6)), encoding="utf-8")
            pc.write_text("\n".join(json.dumps({"session_id": f"c{i}", "instance_id": f"id-{i}", "timestamp": f"2026-12-2{i}T00:00:00Z", "steps": 14 + i}) for i in range(6)), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["paired", "--baseline", str(pb), "--candidate", str(pc), "--fail-on-drift"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "paired_drift_detected")


class TestCompressedArchives(unittest.TestCase):
    def test_gzip_jsonl_and_json_decompression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_gz = Path(td) / "rollout-1.jsonl.gz"
            payload = "\n".join([
                json.dumps({"type": "session_meta", "timestamp": "2026-12-15T10:00:00Z", "payload": {"id": "gz-codex", "cli_version": "0.172.0", "model": "gpt-5.3-codex", "cwd": "/work/my-repo"}}),
                json.dumps({"type": "response_item", "timestamp": "2026-12-15T10:00:01Z", "payload": {"type": "message", "role": "user", "content": "Fix parser bug"}}),
                json.dumps({"type": "response_item", "timestamp": "2026-12-15T10:00:02Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Done"}]}}),
            ])
            with gzip.open(p_gz, "wt", encoding="utf-8") as fh:
                fh.write(payload)

            sessions, stats = load_sessions([td])
            self.assertEqual(stats["files_scanned"], 1)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].session_id, "gz-codex")
            self.assertEqual(sessions[0].repo, "my-repo")
            self.assertEqual(sessions[0].prompt_chars, len("Fix parser bug"))

    def test_zst_missing_binary_warns_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_zst = Path(td) / "rollout-old.jsonl.zst"
            p_zst.write_bytes(b"fake-zst-bytes")
            with mock.patch("harnessdrift.parsers.shutil.which", return_value=None):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    recs, skipped = parse_file(p_zst)
                    self.assertEqual(recs, [])
                    self.assertEqual(skipped, 1)
                    self.assertTrue(any("zstd" in str(item.message) and "PATH" in str(item.message) for item in w))

    def test_zst_uses_zstd_binary_when_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_zst = Path(td) / "rollout-archived.jsonl.zst"
            # Create a tiny executable stub 'zstd' script that prints valid JSONL
            fake_zstd = Path(td) / "zstd"
            fake_zstd.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                'print(json.dumps({"session_id": "zst-ok", "timestamp": "2026-12-16T00:00:00Z", "harness": "codex", "steps": 3}))\n',
                encoding="utf-8",
            )
            fake_zstd.chmod(fake_zstd.stat().st_mode | stat.S_IEXEC)
            p_zst.write_bytes(b"dummy")
            with mock.patch("harnessdrift.parsers.shutil.which", return_value=str(fake_zstd)):
                recs, skipped = parse_file(p_zst)
                self.assertEqual(skipped, 0)
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0].session_id, "zst-ok")


if __name__ == "__main__":
    unittest.main()
