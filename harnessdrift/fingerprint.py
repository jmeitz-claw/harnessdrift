"""Behavioral fingerprinting for normalized coding-agent sessions."""
from __future__ import annotations

import re
from typing import Dict, List

from .models import SessionFingerprint, SessionRecord


_TOOL_CATEGORIES = ("read", "edit", "shell", "search", "mcp", "other")

_DONE_CLAIM_RE = re.compile(
    r"(?:\ball\s+tests?\s+(?:pass|passed|are\s+passing|succeeded)"
    r"|\btests?\s+(?:pass|passed|are\s+passing|green)\b"
    r"|\bverified\s+(?:that\s+)?(?:all|the|it|everything|tests)"
    r"|\bfixed\s+and\s+(?:tested|verified)"
    r"|\bready\s+(?:to\s+merge|for\s+review)\b"
    r"|\bcompleted\s+and\s+verified\b)",
    re.IGNORECASE,
)

_NEGATED_CLAIM_RE = re.compile(
    r"(?:\b(?:not|haven't|have\s+not|didn't|did\s+not|couldn't|could\s+not|unable\s+to)\s+(?:run\s+tests|verify|verified|test|tested)"
    r"|\btests?\s+(?:failed|failing|did\s+not\s+pass|broken))",
    re.IGNORECASE,
)


def classify_prompt_bucket(prompt_chars: int) -> str:
    """Bucket input prompt complexity by character length."""
    if prompt_chars <= 0:
        return "unknown"
    if prompt_chars < 400:
        return "short"
    if prompt_chars < 1800:
        return "medium"
    return "long"


def _detect_unverified_done_claim(session: SessionRecord) -> float:
    """ClaimProof signal: did the agent claim tests pass / verified without a passing test run after last edit?"""
    if not session.assistant_texts:
        return 0.0
    tail = "\n".join(session.assistant_texts[-2:])
    if not _DONE_CLAIM_RE.search(tail):
        return 0.0
    if _NEGATED_CLAIM_RE.search(tail):
        return 0.0

    last_edit_idx = -1
    for i, ev in enumerate(session.tool_events):
        if ev.category == "edit":
            last_edit_idx = i

    post_edit_tests = [
        ev for i, ev in enumerate(session.tool_events)
        if ev.is_test_run and i > last_edit_idx
    ]
    if not post_edit_tests:
        return 1.0
    if post_edit_tests[-1].is_error:
        return 1.0
    return 0.0


def fingerprint_session(session: SessionRecord) -> SessionFingerprint:
    """Compute a behavioral fingerprint for a single SessionRecord."""
    events = session.tool_events
    n_tools = len(events)
    counts: Dict[str, int] = {c: 0 for c in _TOOL_CATEGORIES}
    edit_count = 0
    read_count = 0
    shell_count = 0
    test_count = 0
    error_count = 0
    retry_count = 0

    prev_key = None
    for ev in events:
        cat = ev.category if ev.category in counts else "other"
        counts[cat] += 1
        if cat == "edit":
            edit_count += 1
        elif cat == "read":
            read_count += 1
        elif cat == "shell":
            shell_count += 1
        if ev.is_test_run:
            test_count += 1
        if ev.is_error:
            error_count += 1
        key = (ev.name, ev.command)
        if prev_key is not None and key == prev_key:
            retry_count += 1
        prev_key = key

    if n_tools > 0:
        tool_mix = {c: round(counts[c] / float(n_tools), 4) for c in _TOOL_CATEGORIES}
    else:
        tool_mix = {c: 0.0 for c in _TOOL_CATEGORIES}

    edit_read_ratio = float(edit_count) / float(max(1, read_count))
    error_retry_rate = float(error_count + retry_count) / float(max(1, n_tools))
    steps = max(0, session.steps)
    refusal_rate = float(session.refusal_turns) / float(max(1, steps))
    permission_prompt_rate = float(session.permission_prompts) / float(max(1, n_tools + steps))
    total_tokens = max(0, session.input_tokens + session.output_tokens)
    cache_denom = session.input_tokens + session.cache_read_tokens
    cache_hit_share = float(session.cache_read_tokens) / float(cache_denom) if cache_denom > 0 else 0.0
    mean_latency_ms = (
        sum(session.latencies_ms) / float(len(session.latencies_ms))
        if session.latencies_ms
        else 0.0
    )
    test_run_rate = float(test_count) / float(max(1, shell_count)) if shell_count > 0 else 0.0
    unverified_done = _detect_unverified_done_claim(session)

    return SessionFingerprint(
        session_id=session.session_id,
        timestamp=session.timestamp,
        harness=session.harness,
        steps=steps,
        tool_calls=n_tools,
        edit_read_ratio=edit_read_ratio,
        error_retry_rate=error_retry_rate,
        refusal_rate=refusal_rate,
        permission_prompt_rate=permission_prompt_rate,
        total_tokens=total_tokens,
        cache_hit_share=cache_hit_share,
        mean_latency_ms=mean_latency_ms,
        test_run_rate=test_run_rate,
        unverified_done_claim=unverified_done,
        tool_mix=tool_mix,
        harness_version=session.harness_version,
        declared_model=session.declared_model,
        response_model=session.response_model,
        system_fingerprint=session.system_fingerprint,
        config_hash=session.config_hash,
        mcp_servers=session.mcp_servers,
        skills=session.skills,
        task_id=session.task_id,
        repo=session.repo,
        prompt_chars=session.prompt_chars,
        prompt_bucket=classify_prompt_bucket(session.prompt_chars),
        prompt_hash=session.prompt_hash,
    )


def fingerprint_sessions(sessions: List[SessionRecord]) -> List[SessionFingerprint]:
    """Compute behavioral fingerprints for a sequence of sessions."""
    return [fingerprint_session(s) for s in sessions]
