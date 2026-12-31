"""Hardening Round 3: False-positive stress test on stable sessions + single-metric shift sensitivity."""
from __future__ import annotations

import random
import unittest

from harnessdrift import (
    attribute_all,
    detect_change_points,
    fingerprint_sessions,
)
from harnessdrift.models import SessionRecord, ToolEvent


class TestRound3FalsePositivesAndEdges(unittest.TestCase):
    def test_zero_false_positives_across_25_stationary_noisy_timelines(self) -> None:
        fp_count = 0
        for trial in range(25):
            rng = random.Random(1000 + trial)
            sessions = []
            for i in range(16):
                steps = max(1, int(round(rng.gauss(6.0, 1.5))))
                tokens = max(500, int(round(rng.gauss(4500.0, 700.0))))
                lat = max(100.0, rng.gauss(1200.0, 200.0))
                n_read = rng.randint(2, 4)
                n_edit = rng.randint(1, 3)
                tools = (
                    [ToolEvent("Read", "read") for _ in range(n_read)]
                    + [ToolEvent("Edit", "edit") for _ in range(n_edit)]
                    + [ToolEvent("Bash", "shell", is_test_run=True, command="pytest")]
                )
                sessions.append(
                    SessionRecord(
                        session_id=f"st-{trial}-{i:02d}",
                        timestamp=f"2026-12-{1 + i:02d}T10:00:00Z",
                        harness="claude_code",
                        harness_version="2.1.345",
                        declared_model="claude-sonnet-4-5",
                        response_model="claude-sonnet-4-5",
                        config_hash="cfg-stable",
                        steps=steps,
                        tool_events=tools,
                        input_tokens=tokens,
                        output_tokens=300,
                        cache_read_tokens=int(tokens * rng.uniform(0.45, 0.55)),
                        latencies_ms=[lat],
                    )
                )
            cps = detect_change_points(fingerprint_sessions(sessions), n_permutations=300, seed=42 + trial)
            if cps:
                fp_count += 1
        # Expect <= 1 false positive in 25 stationary trials at alpha=0.02 (ideally 0)
        self.assertLessEqual(fp_count, 1, f"Too many false positives on stationary noise: {fp_count}/25")

    def test_single_metric_cache_hit_regression_detected(self) -> None:
        # Everything stays identical except cache_hit_share drops from ~0.80 to ~0.10
        sessions = []
        for i in range(12):
            after = i >= 6
            sessions.append(
                SessionRecord(
                    session_id=f"cache-{i:02d}",
                    timestamp=f"2026-12-{10 + i:02d}T10:00:00Z",
                    harness="claude_code",
                    harness_version="2.1.346" if after else "2.1.345",
                    declared_model="claude-sonnet-4-5",
                    response_model="claude-sonnet-4-5",
                    config_hash="cfg-1",
                    steps=5,
                    tool_events=[ToolEvent("Read", "read"), ToolEvent("Edit", "edit")],
                    input_tokens=2000,
                    output_tokens=300,
                    cache_read_tokens=200 if after else 8000,
                )
            )
        fps = fingerprint_sessions(sessions)
        cps = attribute_all(fps, detect_change_points(fps))
        self.assertEqual(len(cps), 1)
        self.assertEqual(cps[0].primary_cause, "harness_version_change")
        self.assertEqual(cps[0].metric_shifts[0].metric, "cache_hit_share")

    def test_short_and_constant_timelines_safe(self) -> None:
        # Short timeline (< 2 * min_window)
        short = [SessionRecord(f"s{i}", f"2026-12-1{i}T00:00:00Z", "codex", steps=i + 1) for i in range(4)]
        self.assertEqual(detect_change_points(fingerprint_sessions(short), min_window=3), [])
        # Perfectly constant timeline
        const = [SessionRecord(f"c{i}", f"2026-12-{10 + i:02d}T00:00:00Z", "codex", steps=5, input_tokens=1000) for i in range(10)]
        self.assertEqual(detect_change_points(fingerprint_sessions(const)), [])


if __name__ == "__main__":
    unittest.main()
