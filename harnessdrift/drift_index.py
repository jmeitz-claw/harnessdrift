"""Opt-in Shared Drift Index client (harnessdrift share / harnessdrift world).

Privacy contract:
- Uploads ONLY anonymized aggregate fingerprints per (harness, harness_version, model, week_bucket).
- NEVER includes prompts, code, file paths, repo names, task text, or session IDs.
- Always prints the exact payload to stdout and requires explicit --yes before sending.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request
import uuid

from .fingerprint import fingerprint_sessions

DEFAULT_INDEX_URL = "https://harnessdrift-index.j-meitz.workers.dev"
INDEX_URL_ENV = "HARNESSDRIFT_INDEX_URL"
from .models import SessionFingerprint, SessionRecord

ALLOWED_TOP_KEYS = frozenset({"schema_version", "install_id", "demo", "cells"})
ALLOWED_CELL_KEYS = frozenset(
    {"harness", "harness_version", "model", "week_bucket", "session_count", "metrics", "tool_mix"}
)
ALLOWED_METRIC_KEYS = frozenset(
    {
        "steps",
        "tool_calls",
        "edit_read_ratio",
        "error_retry_rate",
        "refusal_rate",
        "permission_prompt_rate",
        "total_tokens",
        "cache_hit_share",
        "mean_latency_ms",
        "test_run_rate",
        "unverified_done_claim",
    }
)
ALLOWED_TOOL_MIX_KEYS = frozenset({"read", "edit", "exec", "search", "test", "other"})
WEEK_RE = re.compile(r"^\d{4}-W\d{2}$")
INSTALL_ID_RE = re.compile(r"^[a-f0-9]{16,64}$")
SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9._:@/+ -]{1,80}$")


def get_or_create_install_id(config_dir: Optional[Path] = None) -> str:
    """Return a random local install_id with no PII or machine identity."""
    base = config_dir if config_dir is not None else (Path.home() / ".config" / "harnessdrift")
    id_file = base / "install_id"
    try:
        if id_file.exists():
            existing = id_file.read_text(encoding="utf-8").strip().lower()
            if INSTALL_ID_RE.match(existing):
                return existing
    except OSError:
        pass
    new_id = uuid.uuid4().hex
    try:
        base.mkdir(parents=True, exist_ok=True)
        id_file.write_text(new_id + "\n", encoding="utf-8")
    except OSError:
        pass
    return new_id


def iso_week_bucket(timestamp: str) -> str:
    """Convert an ISO timestamp into a coarse YYYY-Www UTC week bucket."""
    if not timestamp:
        now = datetime.now(timezone.utc)
        iso = now.isocalendar()
        return f"{iso[0]:04d}-W{iso[1]:02d}"
    clean = timestamp.strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
    except ValueError:
        dt = datetime.now(timezone.utc)
    iso = dt.isocalendar()
    return f"{iso[0]:04d}-W{iso[1]:02d}"


def _sanitize_label(val: str, fallback: str = "unknown") -> str:
    cleaned = (val or "").strip()
    if not cleaned:
        return fallback
    # Strip any path-like prefix if a caller accidentally had a slash path
    if cleaned.startswith("/") or "\\" in cleaned:
        return fallback
    cleaned = cleaned[:80]
    if not SAFE_LABEL_RE.match(cleaned):
        cleaned = re.sub(r"[^A-Za-z0-9._:@/+ -]", "_", cleaned)[:80]
    return cleaned or fallback


def _safe_median(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return 0.0
    return round(float(median(finite)), 4)


def build_share_payload(
    sessions: Sequence[SessionRecord],
    *,
    install_id: Optional[str] = None,
    demo: bool = False,
    min_sessions_per_cell: int = 1,
) -> Dict[str, Any]:
    """Build a strictly anonymized aggregate share payload from local sessions."""
    fps = fingerprint_sessions(sessions)
    grouped: Dict[Tuple[str, str, str, str], List[SessionFingerprint]] = defaultdict(list)
    for fp in fps:
        key = (
            _sanitize_label(fp.harness, "unknown"),
            _sanitize_label(fp.harness_version or "", "unknown"),
            _sanitize_label(fp.response_model or fp.declared_model or "", "unknown"),
            iso_week_bucket(fp.timestamp),
        )
        grouped[key].append(fp)

    cells: List[Dict[str, Any]] = []
    for (harness, h_ver, model, week), items in sorted(grouped.items()):
        if len(items) < min_sessions_per_cell:
            continue
        metrics = {
            "steps": _safe_median([float(x.steps) for x in items]),
            "tool_calls": _safe_median([float(x.tool_calls) for x in items]),
            "edit_read_ratio": _safe_median([x.edit_read_ratio for x in items]),
            "error_retry_rate": _safe_median([x.error_retry_rate for x in items]),
            "refusal_rate": _safe_median([x.refusal_rate for x in items]),
            "permission_prompt_rate": _safe_median([x.permission_prompt_rate for x in items]),
            "total_tokens": _safe_median([float(x.total_tokens) for x in items]),
            "cache_hit_share": _safe_median([x.cache_hit_share for x in items]),
            "mean_latency_ms": _safe_median([x.mean_latency_ms for x in items]),
            "test_run_rate": _safe_median([x.test_run_rate for x in items]),
            "unverified_done_claim": _safe_median([x.unverified_done_claim for x in items]),
        }
        tool_mix = {
            k: _safe_median([x.tool_mix.get(k, 0.0) for x in items])
            for k in sorted(ALLOWED_TOOL_MIX_KEYS)
        }
        cells.append(
            {
                "harness": harness,
                "harness_version": h_ver,
                "model": model,
                "week_bucket": week,
                "session_count": len(items),
                "metrics": metrics,
                "tool_mix": tool_mix,
            }
        )

    payload = {
        "schema_version": 1,
        "install_id": (install_id or get_or_create_install_id()).lower(),
        "demo": bool(demo),
        "cells": cells,
    }
    validate_share_payload(payload)
    return payload


def validate_share_payload(payload: Dict[str, Any]) -> None:
    """Enforce the strict privacy allowlist before any network send."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    extra_top = set(payload.keys()) - ALLOWED_TOP_KEYS
    if extra_top:
        raise ValueError(f"Disallowed top-level keys: {sorted(extra_top)}")
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported schema_version")
    iid = str(payload.get("install_id", ""))
    if not INSTALL_ID_RE.match(iid):
        raise ValueError("install_id must be 16-64 lowercase hex chars")
    cells = payload.get("cells")
    if not isinstance(cells, list):
        raise ValueError("cells must be a list")
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError("Each cell must be an object")
        extra_cell = set(cell.keys()) - ALLOWED_CELL_KEYS
        if extra_cell:
            raise ValueError(f"Disallowed cell keys: {sorted(extra_cell)}")
        if not WEEK_RE.match(str(cell.get("week_bucket", ""))):
            raise ValueError(f"Invalid week_bucket: {cell.get('week_bucket')!r}")
        for field in ("harness", "harness_version", "model"):
            val = str(cell.get(field, ""))
            if not SAFE_LABEL_RE.match(val) or val.startswith("/") or "\\" in val:
                raise ValueError(f"Unsafe {field} value: {val!r}")
        sc = cell.get("session_count")
        if not isinstance(sc, int) or sc < 1 or sc > 100000:
            raise ValueError("session_count must be an integer between 1 and 100000")
        metrics = cell.get("metrics")
        if not isinstance(metrics, dict) or set(metrics.keys()) - ALLOWED_METRIC_KEYS:
            raise ValueError("Invalid metrics keys")
        for k, v in metrics.items():
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Non-finite metric {k}")
        tm = cell.get("tool_mix")
        if not isinstance(tm, dict) or set(tm.keys()) - ALLOWED_TOOL_MIX_KEYS:
            raise ValueError("Invalid tool_mix keys")
        for k, v in tm.items():
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or v < 0.0 or v > 1.0:
                raise ValueError(f"Invalid tool_mix value for {k}")


def resolve_index_endpoint(flag_value: Optional[str] = None) -> str:
    """Resolve the Shared Drift Index URL: --endpoint flag, then HARNESSDRIFT_INDEX_URL, then the live default."""
    import os

    if flag_value is not None and str(flag_value).strip():
        return str(flag_value).strip().rstrip("/")
    env_value = os.environ.get(INDEX_URL_ENV, "").strip()
    if env_value:
        return env_value.rstrip("/")
    return DEFAULT_INDEX_URL


def _validate_endpoint(endpoint: str) -> str:
    parsed = urllib_parse.urlparse(endpoint.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid endpoint URL: {endpoint!r}")
    return endpoint.rstrip("/")


def submit_share_payload(
    payload: Dict[str, Any],
    endpoint: str,
    *,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """POST a validated anonymized payload to <endpoint>/v1/share."""
    validate_share_payload(payload)
    base = _validate_endpoint(endpoint)
    url = f"{base}/v1/share"
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "harnessdrift/1.0"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Share failed (HTTP {exc.code}): {body}") from exc


def query_world_index(
    endpoint: str,
    *,
    harness: str,
    harness_version: str,
    model: str,
    week_bucket: Optional[str] = None,
    include_demo: bool = True,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """GET <endpoint>/v1/world for a (harness, harness_version, model, week) cell."""
    base = _validate_endpoint(endpoint)
    params = {
        "harness": harness,
        "harness_version": harness_version,
        "model": model,
        "include_demo": "1" if include_demo else "0",
    }
    if week_bucket:
        params["week_bucket"] = week_bucket
    url = f"{base}/v1/world?{urllib_parse.urlencode(params)}"
    req = urllib_request.Request(url, headers={"User-Agent": "harnessdrift/1.0"}, method="GET")
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"World query failed (HTTP {exc.code}): {body}") from exc


def compare_local_to_world(
    local_cell: Dict[str, Any],
    world_response: Dict[str, Any],
) -> Dict[str, Any]:
    """Answer 'is it me or everyone?' by comparing local metrics against the world cell."""
    status = world_response.get("status", "unknown")
    if status != "ok":
        return {
            "harness": local_cell["harness"],
            "harness_version": local_cell["harness_version"],
            "model": local_cell["model"],
            "week_bucket": local_cell["week_bucket"],
            "verdict": "index_insufficient_data",
            "index_status": status,
            "contributors": world_response.get("contributors", 0),
            "k_required": world_response.get("k_required", 5),
            "message": world_response.get(
                "message", "Not enough contributors in the Shared Drift Index for k-anonymity."
            ),
            "metric_deltas": {},
        }

    world_metrics = world_response.get("metrics", {})
    world_iqr = world_response.get("iqr", {})
    local_metrics = local_cell.get("metrics", {})
    deltas: Dict[str, Dict[str, float]] = {}
    normalized_devs: List[float] = []

    for k in sorted(ALLOWED_METRIC_KEYS):
        lv = float(local_metrics.get(k, 0.0))
        wv = float(world_metrics.get(k, 0.0))
        scale = max(float(world_iqr.get(k, 0.0)), abs(wv) * 0.25, 0.15)
        z = abs(lv - wv) / scale
        normalized_devs.append(z)
        deltas[k] = {
            "local": round(lv, 4),
            "world_median": round(wv, 4),
            "delta": round(lv - wv, 4),
            "normalized_dev": round(z, 3),
        }

    mean_dev = sum(normalized_devs) / max(len(normalized_devs), 1)
    max_dev = max(normalized_devs) if normalized_devs else 0.0
    if mean_dev <= 0.75 and max_dev <= 2.0:
        verdict = "global_shift_matches_you"
        msg = (
            "Your local fingerprint tracks the global median for this harness/version/model "
            "(if you see drift, other users on the same stack are seeing it too)."
        )
    else:
        verdict = "local_outlier"
        msg = (
            "Your local fingerprint diverges from the global median for this harness/version/model "
            "(likely local prompt, repo, or environment differences rather than a global shift)."
        )

    return {
        "harness": local_cell["harness"],
        "harness_version": local_cell["harness_version"],
        "model": local_cell["model"],
        "week_bucket": local_cell["week_bucket"],
        "verdict": verdict,
        "index_status": "ok",
        "contributors": world_response.get("contributors", 0),
        "live_contributors": world_response.get("live_contributors", 0),
        "demo_contributors": world_response.get("demo_contributors", 0),
        "contains_demo_data": bool(world_response.get("demo_contributors", 0) > 0),
        "mean_normalized_dev": round(mean_dev, 3),
        "max_normalized_dev": round(max_dev, 3),
        "message": msg,
        "metric_deltas": deltas,
    }
