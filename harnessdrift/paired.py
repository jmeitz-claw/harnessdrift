"""Passive task-difficulty control: paired per-task behavioral comparison.

When two runs or windows share task identity (instance_id, task_id, or prompt_hash),
comparing paired differences (candidate[task] - baseline[task]) cancels out task difficulty
so a run of harder tasks cannot masquerade as a model or server-side regression.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple

from .detector import jensen_shannon_divergence
from .models import SessionFingerprint

_TOOL_CATS = ("read", "edit", "shell", "search", "mcp", "other")


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def _std(xs: Sequence[float], m: float) -> float:
    if len(xs) < 2:
        return 0.0
    var = sum((x - m) ** 2 for x in xs) / float(len(xs) - 1)
    return math.sqrt(max(0.0, var))


def _paired_sign_flip_p(diffs: Sequence[float], n_permutations: int = 500, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation test on per-task differences."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(_mean(diffs))
    if obs < 1e-12:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_permutations):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / float(n)) >= obs - 1e-12:
            ge += 1
    return float(ge + 1) / float(n_permutations + 1)


def _fp_features(fp: SessionFingerprint) -> Dict[str, float]:
    out = dict(fp.numeric_metrics())
    for cat in _TOOL_CATS:
        out[f"mix_{cat}"] = float(fp.tool_mix.get(cat, 0.0))
    return out


def compare_paired_tasks(
    baseline: Sequence[SessionFingerprint],
    candidate: Sequence[SessionFingerprint],
    alpha: float = 0.05,
    min_effect: float = 0.5,
    n_permutations: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare baseline vs candidate fingerprints paired on shared task_id / prompt_hash."""
    base_by_task: Dict[str, SessionFingerprint] = {}
    for fp in baseline:
        tid = fp.task_id or fp.prompt_hash
        if tid:
            base_by_task[tid] = fp

    pairs: List[Tuple[str, SessionFingerprint, SessionFingerprint]] = []
    seen: set = set()
    for fp in candidate:
        tid = fp.task_id or fp.prompt_hash
        if tid and tid in base_by_task and tid not in seen:
            pairs.append((tid, base_by_task[tid], fp))
            seen.add(tid)

    if not pairs:
        return {
            "status": "no_shared_tasks",
            "paired_tasks": 0,
            "baseline_total": len(baseline),
            "candidate_total": len(candidate),
            "mean_tool_mix_jsd": 0.0,
            "significant_shifts": [],
            "all_metrics": [],
        }

    metric_names = list(_fp_features(pairs[0][1]).keys())
    all_metrics: List[Dict[str, Any]] = []
    sig_shifts: List[Dict[str, Any]] = []
    pair_jsds = [jensen_shannon_divergence(b.tool_mix, c.tool_mix) for _, b, c in pairs]

    for idx, mname in enumerate(metric_names):
        b_vals = [_fp_features(b)[mname] for _, b, _ in pairs]
        c_vals = [_fp_features(c)[mname] for _, _, c in pairs]
        diffs = [cv - bv for bv, cv in zip(b_vals, c_vals)]
        m_diff = _mean(diffs)
        s_diff = _std(diffs, m_diff)
        if abs(m_diff) < 1e-12:
            dz = 0.0
        elif s_diff < 1e-9:
            dz = 10.0 if m_diff > 0 else -10.0
        else:
            dz = m_diff / s_diff

        pval = _paired_sign_flip_p(diffs, n_permutations=n_permutations, seed=seed + idx)
        entry = {
            "metric": mname,
            "baseline_mean": round(_mean(b_vals), 4),
            "candidate_mean": round(_mean(c_vals), 4),
            "mean_paired_diff": round(m_diff, 4),
            "paired_effect_dz": round(dz, 4),
            "p_value": round(pval, 4),
        }
        all_metrics.append(entry)
        if pval <= alpha and abs(dz) >= min_effect:
            sig_shifts.append(entry)

    sig_shifts.sort(key=lambda x: abs(x["paired_effect_dz"]), reverse=True)
    return {
        "status": "paired_drift_detected" if sig_shifts else "paired_stable",
        "paired_tasks": len(pairs),
        "baseline_total": len(baseline),
        "candidate_total": len(candidate),
        "shared_task_ids": [tid for tid, _, _ in pairs],
        "mean_tool_mix_jsd": round(_mean(pair_jsds), 4),
        "significant_shifts": sig_shifts,
        "all_metrics": all_metrics,
    }
