"""Round 7: Deep behavioral tests targeting attribution, CLI exit-0 paths, detector, paired, and parser edges."""
from __future__ import annotations

import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from harnessdrift import (
    attribute_change_point,
    compare_paired_tasks,
    fingerprint_sessions,
    load_sessions,
)
from harnessdrift.attribution import _assess_task_mix_shift, _boundary_alignment
from harnessdrift.cli import build_parser, main as cli_main
from harnessdrift.detector import _cohens_d, _cusum_split_scores, _max_scan_permutation_p
from harnessdrift.models import ChangePoint, SessionRecord
from harnessdrift.paired import _paired_sign_flip_p, _std


class TestRound7DeepBehavioralCoverage(unittest.TestCase):
    def test_boundary_alignment_empty_and_partial_tuple(self) -> None:
        fps = fingerprint_sessions([SessionRecord("s0", "2026-12-10T00:00:00Z", "claude_code", steps=2)])
        b, a, sc, has = _boundary_alignment(fps, 0, lambda f: f.harness_version)
        self.assertFalse(has)
        self.assertEqual(sc, 0.0)
        b2, a2, sc2, has2 = _boundary_alignment(fps, 1, lambda f: f.harness_version)
        self.assertFalse(has2)

        fps2 = fingerprint_sessions([
            SessionRecord("s0", "2026-12-10T00:00:00Z", "claude_code", mcp_servers=()),
            SessionRecord("s1", "2026-12-11T00:00:00Z", "claude_code", mcp_servers=("github",)),
        ])
        tb, ta, tsc, thas = _boundary_alignment(fps2, 1, lambda f: f.mcp_servers)
        self.assertTrue(thas)
        self.assertEqual(tb, "(none)")
        self.assertEqual(ta, "github")
        self.assertGreater(tsc, 0.5)

        fps3 = fingerprint_sessions([
            SessionRecord("s0", "2026-12-10T00:00:00Z", "claude_code", mcp_servers=("github",)),
            SessionRecord("s1", "2026-12-11T00:00:00Z", "claude_code", mcp_servers=("github",)),
        ])
        _, _, tsc3, thas3 = _boundary_alignment(fps3, 1, lambda f: f.mcp_servers)
        self.assertTrue(thas3)
        self.assertEqual(tsc3, 0.0)

    def test_boundary_exact_edge_bonus_vs_non_exact(self) -> None:
        exact = fingerprint_sessions([
            SessionRecord(f"e{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", harness_version="v1" if i < 4 else "v2")
            for i in range(8)
        ])
        noisy = fingerprint_sessions([
            SessionRecord(f"n{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", harness_version="v2" if i == 3 else ("v1" if i < 4 else "v2"))
            for i in range(8)
        ])
        _, _, sc_exact, _ = _boundary_alignment(exact, 4, lambda f: f.harness_version)
        _, _, sc_noisy, _ = _boundary_alignment(noisy, 4, lambda f: f.harness_version)
        self.assertGreater(sc_exact, sc_noisy)

    def test_assess_task_mix_shift_empty_and_bucket_shift(self) -> None:
        fps = fingerprint_sessions([SessionRecord("s0", "2026-12-10T00:00:00Z", "claude_code", prompt_chars=100)])
        sc, ev, _, _ = _assess_task_mix_shift(fps, 0)
        self.assertEqual(sc, 0.0)
        self.assertEqual(ev, "")

        fps_mix = fingerprint_sessions([
            SessionRecord(f"b{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", repo="org/a", prompt_chars=150 if i < 4 else 2500)
            for i in range(8)
        ])
        sc2, ev2, _, _ = _assess_task_mix_shift(fps_mix, 4)
        self.assertGreater(sc2, 0.6)
        self.assertIn("prompt-complexity bucket", ev2)

    def test_server_side_confidence_without_response_or_config(self) -> None:
        fps = fingerprint_sessions([
            SessionRecord(f"s{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", harness_version="v1", declared_model="m1", steps=10 if i >= 4 else 2)
            for i in range(8)
        ])
        cp = ChangePoint(index=4, timestamp="2026-12-14T00:00:00Z", session_id="s4", score=3.0, p_value=0.01, tool_mix_jsd=0.0)
        out = attribute_change_point(fps, cp)
        self.assertEqual(out.primary_cause, "likely_server_side_change")
        self.assertAlmostEqual(out.confidence, 0.62, places=2)

    def test_config_only_change_attribution(self) -> None:
        fps = fingerprint_sessions([
            SessionRecord(
                f"c{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code",
                harness_version="v1", declared_model="m1", response_model="m1",
                config_hash="h2" if i >= 4 else "h1",
            )
            for i in range(8)
        ])
        cp = ChangePoint(index=4, timestamp="2026-12-14T00:00:00Z", session_id="c4", score=3.0, p_value=0.01, tool_mix_jsd=0.0)
        out = attribute_change_point(fps, cp)
        self.assertEqual(out.primary_cause, "config_change")
        self.assertFalse(out.confounded)

    def test_detector_cohens_d_and_permutation_guards(self) -> None:
        self.assertEqual(_cohens_d([5.0], [5.0]), 0.0)
        self.assertEqual(_cohens_d([1.0], [5.0]), 10.0)
        self.assertEqual(_cohens_d([5.0], [1.0]), -10.0)
        self.assertEqual(_cusum_split_scores({}, 10, 3), [])
        self.assertEqual(_max_scan_permutation_p({"a": [1.0, 2.0]}, 2, 1, 1.0, 0, 42), 1.0)
        self.assertEqual(_max_scan_permutation_p({}, 4, 2, 1.0, 10, 42), 1.0)

    def test_paired_std_and_sign_flip_and_ordering(self) -> None:
        self.assertEqual(_std([3.0], 3.0), 0.0)
        self.assertEqual(_paired_sign_flip_p([], 100, 42), 1.0)
        self.assertEqual(_paired_sign_flip_p([0.0, 0.0], 100, 42), 1.0)
        base = fingerprint_sessions([
            SessionRecord(f"b{i}", f"2026-12-1{i}T00:00:00Z", "claude_code", task_id=f"t{i}", steps=2, input_tokens=1000 + i * 100)
            for i in range(6)
        ])
        cand = fingerprint_sessions([
            SessionRecord(f"c{i}", f"2026-12-2{i}T00:00:00Z", "claude_code", task_id=f"t{i}", steps=10, input_tokens=1500 + i * 120)
            for i in range(6)
        ])
        res = compare_paired_tasks(base, cand)
        self.assertEqual(res["status"], "paired_drift_detected")
        dzs = [abs(x["paired_effect_dz"]) for x in res["significant_shifts"]]
        self.assertEqual(dzs, sorted(dzs, reverse=True))

    def test_cli_fail_on_drift_returns_0_when_stable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stable.jsonl"
            p.write_text("\n".join(json.dumps({"session_id": f"s{i}", "instance_id": f"t{i}", "timestamp": f"2026-12-1{i}T00:00:00Z", "steps": 4}) for i in range(6)), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["analyze", str(p), "--format", "json", "--fail-on-drift"])
            self.assertEqual(rc, 0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["paired", "--baseline", str(p), "--candidate", str(p), "--fail-on-drift"])
            self.assertEqual(rc2, 0)

            parser = build_parser()
            with self.assertRaises(SystemExit):
                parser.parse_args([])

            rc3 = cli_main(["paired", "--baseline", str(p), "--candidate", str(Path(td) / "nope.jsonl")])
            self.assertEqual(rc3, 2)

            rc4 = cli_main(["fingerprint", str(Path(td) / "nope.jsonl")])
            self.assertEqual(rc4, 2)

    def test_parser_claude_string_content_and_codex_exit_zero_and_json_gz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_cc = Path(td) / "cc_str.jsonl"
            p_cc.write_text("\n".join([
                json.dumps({"type": "user", "sessionId": "s-str", "timestamp": "2026-12-10T00:00:00Z", "message": {"content": "Hello world"}}),
                json.dumps({"type": "assistant", "sessionId": "s-str", "timestamp": "2026-12-10T00:00:02Z", "message": {"model": "claude-sonnet-4-5", "content": "Plain reply"}}),
            ]), encoding="utf-8")
            recs, _ = load_sessions([str(p_cc)])
            self.assertEqual(recs[0].assistant_texts, ["Plain reply"])
            self.assertEqual(recs[0].prompt_chars, len("Hello world"))

            p_cx = Path(td) / "cx_ok.jsonl"
            p_cx.write_text("\n".join([
                json.dumps({"type": "session_meta", "timestamp": "2026-12-10T00:00:00Z", "payload": {"id": "cx-ok"}}),
                json.dumps({"type": "response_item", "timestamp": "2026-12-10T00:00:01Z", "payload": {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"command": "pytest"}'}}),
                json.dumps({"type": "response_item", "timestamp": "2026-12-10T00:00:02Z", "payload": {"type": "function_call_output", "call_id": "c1", "output": "exit code: 0\n1 passed"}}),
            ]), encoding="utf-8")
            cx_recs, _ = load_sessions([str(p_cx)])
            self.assertFalse(cx_recs[0].tool_events[0].is_error)

            p_ocgz = Path(td) / "oc.json.gz"
            with gzip.open(p_ocgz, "wt", encoding="utf-8") as fh:
                json.dump({"id": "oc-gz", "model": {"providerID": "anthropic", "modelID": "claude-sonnet-4-5"}, "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "parts": [{"type": "text", "text": "Yo"}]}]}, fh)
            oc_recs, _ = load_sessions([str(p_ocgz)])
            self.assertEqual(len(oc_recs), 1)
            self.assertEqual(oc_recs[0].session_id, "oc-gz")
            self.assertEqual(oc_recs[0].prompt_chars, 2)



    def test_load_sessions_ignores_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "notes.txt").write_text("ignore me", encoding="utf-8")
            (Path(td) / "ok.jsonl").write_text(json.dumps({"session_id": "ok", "timestamp": "2026-12-10T00:00:00Z", "steps": 2}), encoding="utf-8")
            recs, stats = load_sessions([td])
            self.assertEqual(stats["files_scanned"], 1)
            self.assertEqual(len(recs), 1)

    def test_paired_deduplicates_duplicate_candidate_task_ids(self) -> None:
        base = fingerprint_sessions([SessionRecord("b1", "2026-12-10T00:00:00Z", "codex", task_id="t1", steps=4)])
        cand = fingerprint_sessions([
            SessionRecord("c1", "2026-12-11T00:00:00Z", "codex", task_id="t1", steps=8),
            SessionRecord("c2", "2026-12-12T00:00:00Z", "codex", task_id="t1", steps=9),
        ])
        res = compare_paired_tasks(base, cand)
        self.assertEqual(res["paired_tasks"], 1)

    def test_paired_falls_back_to_prompt_hash_when_task_id_none(self) -> None:
        base = fingerprint_sessions([SessionRecord("b1", "2026-12-10T00:00:00Z", "codex", prompt_hash="ph1", steps=3)])
        cand = fingerprint_sessions([SessionRecord("c1", "2026-12-11T00:00:00Z", "codex", prompt_hash="ph1", steps=3)])
        res = compare_paired_tasks(base, cand)
        self.assertEqual(res["paired_tasks"], 1)
        self.assertEqual(res["status"], "paired_stable")

    def test_fingerprint_to_dict_contains_task_fields(self) -> None:
        fp = fingerprint_sessions([
            SessionRecord("s1", "2026-12-10T00:00:00Z", "claude_code", task_id="repo__1", repo="org/repo", prompt_chars=500, prompt_hash="abc")
        ])[0]
        d = fp.to_dict()
        self.assertEqual(d["task_id"], "repo__1")
        self.assertEqual(d["repo"], "org/repo")
        self.assertEqual(d["prompt_bucket"], "medium")
        self.assertEqual(d["prompt_hash"], "abc")

    def test_corrupt_gzip_archive_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.jsonl.gz"
            bad.write_bytes(b"not-a-real-gzip-stream")
            recs, stats = load_sessions([str(bad)])
            self.assertEqual(recs, [])
            self.assertEqual(stats["malformed_lines_skipped"], 1)

    def test_attribution_preserves_index_and_session_id(self) -> None:
        fps = fingerprint_sessions([
            SessionRecord(f"s{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", harness_version="v1" if i < 3 else "v2", declared_model="m1")
            for i in range(6)
        ])
        cp = ChangePoint(index=3, timestamp="2026-12-13T00:00:00Z", session_id="s3", score=2.5, p_value=0.01, tool_mix_jsd=0.1)
        out = attribute_change_point(fps, cp)
        self.assertEqual(out.index, 3)
        self.assertEqual(out.session_id, "s3")
        self.assertEqual(out.primary_cause, "harness_version_change")

    def test_task_mix_shift_skipped_when_metadata_changed(self) -> None:
        # Even if repos changed, an explicit harness_version change takes precedence
        fps = fingerprint_sessions([
            SessionRecord(f"s{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "claude_code", harness_version="v1" if i < 4 else "v2", declared_model="m1", repo=f"org/r{i}")
            for i in range(8)
        ])
        cp = ChangePoint(index=4, timestamp="2026-12-14T00:00:00Z", session_id="s4", score=3.0, p_value=0.01, tool_mix_jsd=0.1)
        out = attribute_change_point(fps, cp)
        self.assertEqual(out.primary_cause, "harness_version_change")

    def test_claude_code_cache_write_and_duration_ms_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dur.jsonl"
            p.write_text(json.dumps({
                "type": "assistant", "sessionId": "d1", "timestamp": "2026-12-10T00:00:00Z", "durationMs": 420.5,
                "message": {"model": "claude-sonnet-4-5", "content": "ok", "usage": {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 25}},
            }), encoding="utf-8")
            recs, _ = load_sessions([str(p)])
            self.assertEqual(recs[0].cache_write_tokens, 25)
            self.assertEqual(recs[0].latencies_ms, [420.5])

    def test_generic_json_invalid_array_falls_back_to_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weird.jsonl"
            p.write_text("[not valid json array\n" + json.dumps({"session_id": "g1", "timestamp": "2026-12-10T00:00:00Z", "steps": 1}), encoding="utf-8")
            recs, stats = load_sessions([str(p)])
            self.assertEqual(len(recs), 1)
            self.assertEqual(stats["malformed_lines_skipped"], 1)

    def test_changepoint_to_dict_serializable(self) -> None:
        cp = ChangePoint(index=2, timestamp="2026-12-12T00:00:00Z", session_id="s2", score=2.123456, p_value=0.01234, tool_mix_jsd=0.05)
        d = cp.to_dict()
        raw = json.dumps(d)
        self.assertIn("unattributed", raw)


if __name__ == "__main__":
    unittest.main()
