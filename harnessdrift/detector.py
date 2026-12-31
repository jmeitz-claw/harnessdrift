"""Stdlib-only multivariate change-point detection (CUSUM + L2 fingerprint distance + max-scan permutation test)."""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from .models import ChangePoint, MetricShift, SessionFingerprint


_TOOL_CATS = ("read", "edit", "shell", "search", "mcp", "other")


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def _std(xs: Sequence[float], m: float) -> float:
    if len(xs) < 2:
        return 0.0
    var = sum((x - m) ** 2 for x in xs) / float(len(xs) - 1)
    return math.sqrt(max(0.0, var))


def _cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    ma, mb = _mean(a), _mean(b)
    diff = mb - ma
    if abs(diff) < 1e-12:
        return 0.0
    sa, sb = _std(a, ma), _std(b, mb)
    na, nb = len(a), len(b)
    if na + nb > 2:
        pooled_var = (((na - 1) * (sa ** 2)) + ((nb - 1) * (sb ** 2))) / float(na + nb - 2)
    else:
        pooled_var = 0.0
    pooled = math.sqrt(max(0.0, pooled_var))
    if pooled < 1e-9:
        return 10.0 if diff > 0 else -10.0
    return diff / pooled


def jensen_shannon_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Symmetric Jensen-Shannon divergence (base 2, in [0, 1]) between two tool_mix dicts."""
    p_vals = [max(0.0, float(p.get(c, 0.0))) for c in _TOOL_CATS]
    q_vals = [max(0.0, float(q.get(c, 0.0))) for c in _TOOL_CATS]
    ps = sum(p_vals)
    qs = sum(q_vals)
    if ps <= 0.0 or qs <= 0.0:
        return 0.0
    p_norm = [v / ps for v in p_vals]
    q_norm = [v / qs for v in q_vals]
    m = [0.5 * (a + b) for a, b in zip(p_norm, q_norm)]
    kl_pm = sum(a * math.log2(a / mv) for a, mv in zip(p_norm, m) if a > 0.0 and mv > 0.0)
    kl_qm = sum(b * math.log2(b / mv) for b, mv in zip(q_norm, m) if b > 0.0 and mv > 0.0)
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def _mean_tool_mix(fps: Sequence[SessionFingerprint]) -> Dict[str, float]:
    if not fps:
        return {c: 0.0 for c in _TOOL_CATS}
    n = float(len(fps))
    return {c: sum(fp.tool_mix.get(c, 0.0) for fp in fps) / n for c in _TOOL_CATS}


def _standardize_series(values: Sequence[float]) -> List[float]:
    m = _mean(values)
    s = _std(values, m)
    if s < 1e-12:
        return [0.0 for _ in values]
    return [(v - m) / s for v in values]


def _extract_feature_matrix(fps: Sequence[SessionFingerprint]) -> Dict[str, List[float]]:
    """Combine numeric behavioral metrics + tool_mix proportions into a unified feature matrix."""
    raw: Dict[str, List[float]] = {}
    for fp in fps:
        for k, v in fp.numeric_metrics().items():
            raw.setdefault(k, []).append(v)
        for cat in _TOOL_CATS:
            raw.setdefault(f"mix_{cat}", []).append(float(fp.tool_mix.get(cat, 0.0)))
    return raw


def _cusum_split_scores(
    z_matrix: Dict[str, List[float]],
    n: int,
    min_window: int,
) -> List[Tuple[int, float]]:
    """Compute multivariate fingerprint distance + top-k CUSUM split score for each split k."""
    if not z_matrix:
        return []
    active_series = list(z_matrix.values())
    m_count = float(len(active_series))
    prefixes = []
    for seq in active_series:
        pref = [0.0] * (n + 1)
        acc = 0.0
        for i, v in enumerate(seq):
            acc += v
            pref[i + 1] = acc
        prefixes.append(pref)

    scores: List[Tuple[int, float]] = []
    for k in range(min_window, n - min_window + 1):
        scale = math.sqrt((k * (n - k)) / float(n))
        metric_scores: List[float] = []
        sq_sum = 0.0
        for pref in prefixes:
            left_mean = pref[k] / float(k)
            right_mean = (pref[n] - pref[k]) / float(n - k)
            diff = right_mean - left_mean
            stat = abs(diff) * scale
            metric_scores.append(stat)
            sq_sum += stat * stat
        # Blend top-3 shifting metrics (sharp single/few-metric shifts) with multivariate L2 norm (joint shifts)
        metric_scores.sort(reverse=True)
        top = metric_scores[:3]
        top_mean = sum(top) / float(len(top))
        l2_norm = math.sqrt(sq_sum / m_count)
        combined = 0.65 * top_mean + 0.35 * l2_norm
        scores.append((k, combined))
    return scores


def _max_scan_permutation_p(
    z_matrix: Dict[str, List[float]],
    n: int,
    min_window: int,
    obs_score: float,
    n_permutations: int,
    seed: int,
) -> float:
    """Max-scan permutation test controlling for both split search and multiple features."""
    if n_permutations <= 0 or not z_matrix:
        return 1.0
    rng = random.Random(seed)
    keys = list(z_matrix.keys())
    idx = list(range(n))
    ge_count = 0
    for _ in range(n_permutations):
        rng.shuffle(idx)
        perm_matrix = {k: [z_matrix[k][i] for i in idx] for k in keys}
        perm_scores = _cusum_split_scores(perm_matrix, n, min_window)
        if perm_scores:
            perm_max = max(s for _, s in perm_scores)
            if perm_max >= obs_score - 1e-12:
                ge_count += 1
    return float(ge_count + 1) / float(n_permutations + 1)


def _metric_permutation_p(
    a: Sequence[float],
    b: Sequence[float],
    n_permutations: int,
    seed: int,
) -> float:
    obs = abs(_mean(b) - _mean(a))
    if obs < 1e-12:
        return 1.0
    pooled = list(a) + list(b)
    na = len(a)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        diff = abs(_mean(pooled[na:]) - _mean(pooled[:na]))
        if diff >= obs - 1e-12:
            ge += 1
    return float(ge + 1) / float(n_permutations + 1)


def _detect_segment(
    fps: Sequence[SessionFingerprint],
    offset: int,
    min_window: int,
    alpha: float,
    min_effect: float,
    min_jsd: float,
    n_permutations: int,
    seed: int,
    max_depth: int,
) -> List[ChangePoint]:
    n = len(fps)
    if n < 2 * min_window or max_depth <= 0:
        return []

    raw_metrics = _extract_feature_matrix(fps)

    z_matrix: Dict[str, List[float]] = {}
    for mname, vals in raw_metrics.items():
        if max(vals) - min(vals) > 1e-12:
            z_matrix[mname] = _standardize_series(vals)

    if not z_matrix:
        return []

    scores = _cusum_split_scores(z_matrix, n, min_window)
    if not scores:
        return []

    best_k, best_score = max(scores, key=lambda pair: pair[1])
    if best_score < 1.55:
        return []

    seg_p = _max_scan_permutation_p(
        z_matrix, n, min_window, best_score, n_permutations=n_permutations, seed=seed + offset
    )
    if seg_p > alpha:
        return []

    left_fps = fps[:best_k]
    right_fps = fps[best_k:]
    jsd = jensen_shannon_divergence(_mean_tool_mix(left_fps), _mean_tool_mix(right_fps))

    shifts: List[MetricShift] = []
    for mname, vals in raw_metrics.items():
        a = vals[:best_k]
        b = vals[best_k:]
        ma, mb = _mean(a), _mean(b)
        d = _cohens_d(a, b)
        if abs(d) < min_effect:
            continue
        mp = _metric_permutation_p(a, b, min(200, n_permutations), seed + offset + len(shifts))
        if mp <= max(alpha * 2.5, 0.05):
            shifts.append(
                MetricShift(
                    metric=mname,
                    before_mean=ma,
                    after_mean=mb,
                    delta=mb - ma,
                    effect_size=d,
                    p_value=mp,
                )
            )

    shifts.sort(key=lambda s: abs(s.effect_size), reverse=True)
    if not shifts and jsd < min_jsd:
        return []

    cp = ChangePoint(
        index=offset + best_k,
        timestamp=fps[best_k].timestamp,
        session_id=fps[best_k].session_id,
        score=best_score,
        p_value=seg_p,
        tool_mix_jsd=jsd,
        metric_shifts=shifts,
    )

    left_cps = _detect_segment(
        left_fps,
        offset=offset,
        min_window=min_window,
        alpha=alpha,
        min_effect=min_effect,
        min_jsd=min_jsd,
        n_permutations=n_permutations,
        seed=seed + 31,
        max_depth=max_depth - 1,
    )
    right_cps = _detect_segment(
        right_fps,
        offset=offset + best_k,
        min_window=min_window,
        alpha=alpha,
        min_effect=min_effect,
        min_jsd=min_jsd,
        n_permutations=n_permutations,
        seed=seed + 67,
        max_depth=max_depth - 1,
    )
    return sorted(left_cps + [cp] + right_cps, key=lambda c: c.index)


def detect_change_points(
    fingerprints: Sequence[SessionFingerprint],
    min_window: int = 3,
    alpha: float = 0.015,
    min_effect: float = 0.85,
    min_jsd: float = 0.10,
    n_permutations: int = 400,
    seed: int = 42,
    max_depth: int = 3,
) -> List[ChangePoint]:
    """Detect statistically significant behavioral change points in chronological fingerprints."""
    if min_window < 2:
        min_window = 2
    if len(fingerprints) < 2 * min_window:
        return []
    return _detect_segment(
        fingerprints,
        offset=0,
        min_window=min_window,
        alpha=alpha,
        min_effect=min_effect,
        min_jsd=min_jsd,
        n_permutations=n_permutations,
        seed=seed,
        max_depth=max_depth,
    )
