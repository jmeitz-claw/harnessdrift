"""Evidence-backed cause attribution with passive task-difficulty control."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .detector import _cohens_d, jensen_shannon_divergence
from .models import CauseCandidate, ChangePoint, SessionFingerprint


def _dominant(values: Sequence[Optional[str]]) -> Tuple[Optional[str], float]:
    """Return (most_common_non_empty_value, purity_ratio)."""
    non_empty = [v for v in values if v is not None and str(v).strip() != ""]
    if not non_empty:
        return None, 0.0
    counts = Counter(non_empty)
    val, cnt = counts.most_common(1)[0]
    return val, float(cnt) / float(len(values))


def _dominant_tuple(values: Sequence[Tuple[str, ...]]) -> Tuple[Optional[str], float]:
    non_empty = [",".join(v) for v in values if v]
    if not non_empty:
        return None, 0.0
    counts = Counter(non_empty)
    val, cnt = counts.most_common(1)[0]
    return val, float(cnt) / float(len(values))


def _boundary_alignment(
    fps: Sequence[SessionFingerprint],
    cp_index: int,
    getter,
) -> Tuple[Optional[str], Optional[str], float, bool]:
    """Measure how cleanly a metadata field changed at cp_index."""
    win = 8
    left = fps[max(0, cp_index - win):cp_index]
    right = fps[cp_index:min(len(fps), cp_index + win)]
    if not left or not right:
        return None, None, 0.0, False

    l_vals = [getter(fp) for fp in left]
    r_vals = [getter(fp) for fp in right]

    if isinstance(l_vals[0], tuple):
        l_dom, l_pur = _dominant_tuple(l_vals)
        r_dom, r_pur = _dominant_tuple(r_vals)
        has_data = bool(any(l_vals) or any(r_vals))
        l_str = l_dom or "(none)"
        r_str = r_dom or "(none)"
        if not has_data:
            return None, None, 0.0, False
        if l_str == r_str:
            return l_str, r_str, 0.0, True
        score = min(0.95, 0.55 + 0.4 * min(l_pur if l_dom else 1.0, r_pur if r_dom else 1.0))
        return l_str, r_str, score, True

    l_dom, l_pur = _dominant(l_vals)
    r_dom, r_pur = _dominant(r_vals)
    has_data = (l_dom is not None) and (r_dom is not None)
    if not has_data:
        return l_dom, r_dom, 0.0, False
    if l_dom == r_dom:
        return l_dom, r_dom, 0.0, True

    exact_edge = (getter(left[-1]) == l_dom) and (getter(right[0]) == r_dom)
    purity = 0.5 * (l_pur + r_pur)
    score = 0.55 + 0.27 * purity + (0.08 if exact_edge else 0.0)
    return l_dom, r_dom, min(0.90, score), True


def _assess_task_mix_shift(
    fps: Sequence[SessionFingerprint],
    cp_index: int,
) -> Tuple[float, str, Optional[str], Optional[str]]:
    """Passive task-difficulty control: check whether input repos or prompt complexity shifted.

    Returns (shift_confidence, evidence_text, before_desc, after_desc).
    """
    win = 8
    left = fps[max(0, cp_index - win):cp_index]
    right = fps[cp_index:min(len(fps), cp_index + win)]
    if not left or not right:
        return 0.0, "", None, None

    reasons: List[str] = []
    score = 0.0
    before_desc: Optional[str] = None
    after_desc: Optional[str] = None

    # 1. Repo distribution overlap (only when repos are recorded on both sides)
    l_repos = {fp.repo for fp in left if fp.repo}
    r_repos = {fp.repo for fp in right if fp.repo}
    if l_repos and r_repos:
        union = l_repos | r_repos
        overlap = float(len(l_repos & r_repos)) / float(len(union))
        if overlap < 0.25 and l_repos != r_repos:
            score = max(score, 0.78 if overlap == 0.0 else 0.68)
            reasons.append(
                f"repository mix shifted across boundary (Jaccard overlap {overlap:.2f}: "
                f"{len(l_repos)} pre-window vs {len(r_repos)} post-window repos)"
            )
            before_desc = ",".join(sorted(l_repos)[:3])
            after_desc = ",".join(sorted(r_repos)[:3])

    # 2. Input prompt-length complexity shift (independent of agent behavior)
    l_chars = [float(fp.prompt_chars) for fp in left if fp.prompt_chars > 0]
    r_chars = [float(fp.prompt_chars) for fp in right if fp.prompt_chars > 0]
    if len(l_chars) >= 2 and len(r_chars) >= 2:
        d_chars = _cohens_d(l_chars, r_chars)
        if abs(d_chars) >= 0.75:
            score = max(score, min(0.84, 0.65 + 0.08 * min(abs(d_chars), 2.5)))
            lm = sum(l_chars) / float(len(l_chars))
            rm = sum(r_chars) / float(len(r_chars))
            reasons.append(f"input prompt length shifted ({lm:.0f} -> {rm:.0f} chars, d={d_chars:+.2f})")
            if before_desc is None:
                before_desc = f"{lm:.0f} chars"
                after_desc = f"{rm:.0f} chars"

    # 3. Prompt-bucket distribution shift
    l_buckets = [fp.prompt_bucket for fp in left if fp.prompt_bucket != "unknown"]
    r_buckets = [fp.prompt_bucket for fp in right if fp.prompt_bucket != "unknown"]
    if len(l_buckets) >= 2 and len(r_buckets) >= 2:
        cats = ("short", "medium", "long")
        l_dist: Dict[str, float] = {c: l_buckets.count(c) / float(len(l_buckets)) for c in cats}
        r_dist: Dict[str, float] = {c: r_buckets.count(c) / float(len(r_buckets)) for c in cats}
        # Compute JSD directly on the 3 buckets
        m_dist = {c: 0.5 * (l_dist[c] + r_dist[c]) for c in cats}
        kl_l = sum(l_dist[c] * math.log2(l_dist[c] / m_dist[c]) for c in cats if l_dist[c] > 0 and m_dist[c] > 0)
        kl_r = sum(r_dist[c] * math.log2(r_dist[c] / m_dist[c]) for c in cats if r_dist[c] > 0 and m_dist[c] > 0)
        b_jsd = 0.5 * (kl_l + kl_r)
        if b_jsd >= 0.15:
            score = max(score, 0.72)
            reasons.append(f"prompt-complexity bucket distribution shifted (JSD={b_jsd:.2f})")

    if not reasons:
        return 0.0, "", None, None
    evidence = (
        "Passive task-difficulty control flagged task-mix shift: "
        + "; ".join(reasons)
        + ". Use paired per-task comparison or controlled A/B replay to rule out a provider change."
    )
    return min(0.85, score), evidence, before_desc, after_desc


def attribute_change_point(
    fingerprints: Sequence[SessionFingerprint],
    cp: ChangePoint,
) -> ChangePoint:
    """Attribute a ChangePoint to candidate causes with evidence and confidence."""
    k = cp.index
    candidates: List[CauseCandidate] = []

    hv_b, hv_a, hv_score, hv_has = _boundary_alignment(
        fingerprints,
        k,
        lambda f: f"{f.harness}@{f.harness_version}" if f.harness_version else f.harness,
    )
    if hv_score > 0.0:
        candidates.append(
            CauseCandidate(
                cause="harness_version_change",
                confidence=hv_score,
                evidence=f"Harness version changed from {hv_b} to {hv_a} at session {cp.session_id}.",
                before_value=hv_b,
                after_value=hv_a,
            )
        )

    dm_b, dm_a, dm_score, dm_has = _boundary_alignment(
        fingerprints, k, lambda f: f.declared_model
    )
    if dm_score > 0.0:
        candidates.append(
            CauseCandidate(
                cause="declared_model_change",
                confidence=dm_score,
                evidence=f"Declared model changed from {dm_b} to {dm_a} at session {cp.session_id}.",
                before_value=dm_b,
                after_value=dm_a,
            )
        )

    rm_b, rm_a, rm_score, rm_has = _boundary_alignment(
        fingerprints, k, lambda f: f.response_model
    )
    sf_b, sf_a, sf_score, sf_has = _boundary_alignment(
        fingerprints, k, lambda f: f.system_fingerprint
    )
    if dm_score == 0.0 and (rm_score > 0.0 or sf_score > 0.0):
        if rm_score >= sf_score:
            candidates.append(
                CauseCandidate(
                    cause="response_model_drift",
                    confidence=min(0.95, rm_score + 0.03),
                    evidence=(
                        f"Declared model stayed {dm_b or 'unchanged'}, but served response model "
                        f"changed from {rm_b} to {rm_a} at session {cp.session_id}."
                    ),
                    before_value=rm_b,
                    after_value=rm_a,
                )
            )
        else:
            candidates.append(
                CauseCandidate(
                    cause="response_model_drift",
                    confidence=min(0.92, sf_score),
                    evidence=(
                        f"Declared model stayed {dm_b or 'unchanged'}, but system_fingerprint "
                        f"changed from {sf_b} to {sf_a} at session {cp.session_id}."
                    ),
                    before_value=sf_b,
                    after_value=sf_a,
                )
            )

    cfg_b, cfg_a, cfg_score, cfg_has = _boundary_alignment(
        fingerprints, k, lambda f: f.config_hash
    )
    if cfg_score > 0.0:
        candidates.append(
            CauseCandidate(
                cause="config_change",
                confidence=cfg_score * 0.92,
                evidence=f"Local config/instructions hash changed from {cfg_b} to {cfg_a}.",
                before_value=cfg_b,
                after_value=cfg_a,
            )
        )

    mcp_b, mcp_a, mcp_score, mcp_has = _boundary_alignment(
        fingerprints, k, lambda f: f.mcp_servers
    )
    sk_b, sk_a, sk_score, sk_has = _boundary_alignment(
        fingerprints, k, lambda f: f.skills
    )
    if mcp_score > 0.0 or sk_score > 0.0:
        best_ext = max(mcp_score, sk_score) * 0.90
        parts = []
        if mcp_score > 0.0:
            parts.append(f"MCP servers ({mcp_b} -> {mcp_a})")
        if sk_score > 0.0:
            parts.append(f"skills ({sk_b} -> {sk_a})")
        candidates.append(
            CauseCandidate(
                cause="mcp_or_skills_change",
                confidence=best_ext,
                evidence="Extension set changed: " + "; ".join(parts) + ".",
                before_value=mcp_b if mcp_score >= sk_score else sk_b,
                after_value=mcp_a if mcp_score >= sk_score else sk_a,
            )
        )

    candidates.sort(key=lambda c: c.confidence, reverse=True)

    if len(candidates) >= 2 and (candidates[0].confidence - candidates[1].confidence) < 0.12:
        cp.confounded = True
        cp.primary_cause = "unattributed"
        cp.confidence = round(candidates[0].confidence * 0.5, 4)
        cp.candidates = candidates
        top_names = ", ".join(c.cause for c in candidates[:3])
        cp.summary = (
            f"Confounded change point at {cp.session_id} ({cp.timestamp}): multiple factors changed "
            f"simultaneously ({top_names}). Cannot separate without controlled A/B replay."
        )
        return cp

    if candidates:
        cp.primary_cause = candidates[0].cause
        cp.confidence = candidates[0].confidence
        cp.candidates = candidates
        cp.summary = (
            f"Behavioral shift at {cp.session_id} ({cp.timestamp}) attributed to "
            f"{cp.primary_cause} (confidence {cp.confidence:.0%}): {candidates[0].evidence}"
        )
        return cp

    # No local metadata changed: run passive task-difficulty control before blaming server-side!
    tm_score, tm_evidence, tm_b, tm_a = _assess_task_mix_shift(fingerprints, k)
    observed_fields = sum(1 for flag in (hv_has, dm_has, rm_has, cfg_has) if flag)

    if hv_has and dm_has:
        srv_conf = 0.72 if (rm_has or cfg_has) else 0.62
        srv_cand = CauseCandidate(
            cause="likely_server_side_change",
            confidence=0.45 if tm_score > 0.0 else srv_conf,
            evidence=(
                f"Harness version ({hv_b}) and declared model ({dm_b}) remained constant across "
                f"the change point"
                + (f" (response_model={rm_b})" if rm_has else "")
                + (f" (config_hash={cfg_b})" if cfg_has else "")
                + (", though task mix also shifted." if tm_score > 0.0 else ", indicating a likely server-side routing, quantization, or backend change.")
            ),
            before_value=dm_b,
            after_value=dm_a,
        )
        if tm_score > 0.0:
            tm_cand = CauseCandidate(
                cause="task_mix_shift",
                confidence=tm_score,
                evidence=tm_evidence,
                before_value=tm_b,
                after_value=tm_a,
            )
            ranked = sorted([tm_cand, srv_cand], key=lambda c: c.confidence, reverse=True)
            cp.primary_cause = ranked[0].cause
            cp.confidence = ranked[0].confidence
            cp.candidates = ranked
            cp.summary = (
                f"Behavioral shift at {cp.session_id} ({cp.timestamp}) with constant harness/model; "
                f"ranked {cp.primary_cause} ({cp.confidence:.0%}): {ranked[0].evidence}"
            )
            return cp

        cp.primary_cause = srv_cand.cause
        cp.confidence = srv_cand.confidence
        cp.candidates = [srv_cand]
        cp.summary = (
            f"Behavioral shift at {cp.session_id} ({cp.timestamp}) with constant local metadata "
            f"attributed to likely_server_side_change (confidence {cp.confidence:.0%})."
        )
        return cp

    if tm_score > 0.0:
        tm_cand = CauseCandidate(
            cause="task_mix_shift",
            confidence=tm_score,
            evidence=tm_evidence,
            before_value=tm_b,
            after_value=tm_a,
        )
        cp.primary_cause = tm_cand.cause
        cp.confidence = tm_cand.confidence
        cp.candidates = [tm_cand]
        cp.summary = (
            f"Behavioral shift at {cp.session_id} ({cp.timestamp}) attributed to task_mix_shift "
            f"(confidence {cp.confidence:.0%}): {tm_evidence}"
        )
        return cp

    unattr = CauseCandidate(
        cause="unattributed",
        confidence=0.35 if observed_fields > 0 else 0.25,
        evidence=(
            f"Insufficient metadata to attribute shift at {cp.session_id} "
            f"({observed_fields} metadata fields observed)."
        ),
    )
    cp.primary_cause = unattr.cause
    cp.confidence = unattr.confidence
    cp.candidates = [unattr]
    cp.summary = (
        f"Behavioral shift at {cp.session_id} ({cp.timestamp}) could not be attributed "
        f"(confidence {cp.confidence:.0%})."
    )
    return cp


def attribute_all(
    fingerprints: Sequence[SessionFingerprint],
    change_points: Sequence[ChangePoint],
) -> List[ChangePoint]:
    """Attribute every detected change point in order."""
    return [attribute_change_point(fingerprints, cp) for cp in change_points]
