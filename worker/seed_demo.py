#!/usr/bin/env python3
"""Seed a HarnessDrift Shared Drift Index endpoint with the 300 public Open-SWE-Traces (labeled demo=True)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "editions" / "harnessdrift-lite"))
from harnessdrift.drift_index import build_share_payload, submit_share_payload  # noqa: E402
from harnessdrift.models import SessionRecord  # noqa: E402
from harnessdrift.parsers import parse_file, parse_generic_session  # noqa: E402


def _load_slice_sessions(fp: Path) -> List[SessionRecord]:
    if fp.suffix == ".json" and fp.name.startswith("openswe_"):
        parts = fp.stem.split("_")
        ver = parts[1] if len(parts) >= 3 else "unknown"
        harness = parts[2] if len(parts) >= 3 else "unknown"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        rows = raw.get("rows", []) if isinstance(raw, dict) else raw
        sessions: List[SessionRecord] = []
        for idx, item in enumerate(rows):
            row = item.get("row", item) if isinstance(item, dict) else {}
            msgs = row.get("messages") or row.get("trajectory") or []
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except json.JSONDecodeError:
                    msgs = []
            obj = {
                "session_id": str(row.get("instance_id") or f"{fp.stem}-{idx}"),
                "harness": harness,
                "harness_version": ver,
                "model": str(row.get("model") or row.get("model_name") or "open-swe-public"),
                "timestamp": f"2026-12-{(idx % 20) + 1:02d}T12:00:00Z",
                "messages": msgs,
            }
            rec = parse_generic_session(obj, source_path=str(fp))
            if rec is not None:
                sessions.append(rec)
        return sessions
    sessions, _ = parse_file(fp)
    return sessions


def seed_public_traces(
    endpoint: str,
    data_dir: Path,
    contributors_per_slice: int = 5,
) -> Dict[str, int]:
    total_sessions = 0
    total_cells = 0
    slice_files = sorted(list(data_dir.glob("*.json")) + list(data_dir.glob("*.jsonl")))
    for fp in slice_files:
        sessions = _load_slice_sessions(fp)
        if not sessions:
            continue
        total_sessions += len(sessions)
        buckets: List[List[SessionRecord]] = [[] for _ in range(contributors_per_slice)]
        for i, s in enumerate(sessions):
            buckets[i % contributors_per_slice].append(s)
        for b_idx, b_sessions in enumerate(buckets):
            if not b_sessions:
                continue
            iid = hashlib.sha256(f"demo-public-swe:{fp.stem}:{b_idx}".encode("utf-8")).hexdigest()[:32]
            payload = build_share_payload(b_sessions, install_id=iid, demo=True)
            resp = submit_share_payload(payload, endpoint)
            total_cells += int(resp.get("cells_stored", 0))
    return {"slices": len(slice_files), "sessions": total_sessions, "cells_stored": total_cells}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8787")
    ap.add_argument("--data-dir", default=str(ROOT / "benchmark" / "raw"))
    args = ap.parse_args()
    summary = seed_public_traces(args.endpoint, Path(args.data_dir))
    print(json.dumps(summary, indent=2))
