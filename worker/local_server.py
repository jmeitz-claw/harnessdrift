#!/usr/bin/env python3
"""Local stdlib SQLite server implementing the exact HarnessDrift Cloudflare Worker + D1 API.

Used for zero-cost local development and end-to-end testing without deploying.
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib import parse as urllib_parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "editions" / "harnessdrift-lite"))
from harnessdrift.drift_index import (  # noqa: E402
    ALLOWED_METRIC_KEYS,
    ALLOWED_TOOL_MIX_KEYS,
    validate_share_payload,
)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def trimmed_median_and_iqr(values: List[float], trim_fraction: float = 0.10) -> Tuple[float, float]:
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not nums:
        return 0.0, 0.0
    trim = int(len(nums) * trim_fraction)
    sliced = nums[trim : len(nums) - trim] if len(nums) > 2 * trim else nums
    mid = len(sliced) // 2
    med = sliced[mid] if len(sliced) % 2 == 1 else (sliced[mid - 1] + sliced[mid]) / 2.0
    q1 = sliced[int(len(sliced) * 0.25)]
    q3 = sliced[min(len(sliced) - 1, int(len(sliced) * 0.75))]
    return round(med, 4), round(q3 - q1, 4)


class DriftIndexStore:
    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        k_anonymity: int = 5,
        max_per_day: int = 20,
        trim_fraction: float = 0.10,
    ) -> None:
        self.k_anonymity = k_anonymity
        self.max_per_day = max_per_day
        self.trim_fraction = trim_fraction
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def share(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            validate_share_payload(payload)
        except ValueError as exc:
            return 400, {"error": str(exc)}
        cells = payload["cells"]
        if not cells or len(cells) > 50:
            return 400, {"error": "cells must be a non-empty list of at most 50 entries"}

        utc_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = datetime.now(timezone.utc).isoformat()
        is_demo = 1 if payload.get("demo") else 0

        with self._lock:
            row = self._conn.execute(
                "SELECT count FROM rate_limits WHERE install_id = ? AND utc_day = ?",
                (payload["install_id"], utc_day),
            ).fetchone()
            cur = int(row["count"]) if row else 0
            if cur + len(cells) > self.max_per_day:
                return 429, {"error": "Daily submission cap exceeded for this install_id"}

            for cell in cells:
                self._conn.execute(
                    """INSERT INTO submissions
                       (install_id, harness, harness_version, model, week_bucket, session_count,
                        metrics_json, tool_mix_json, is_demo, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(install_id, harness, harness_version, model, week_bucket)
                       DO UPDATE SET session_count = excluded.session_count,
                                     metrics_json = excluded.metrics_json,
                                     tool_mix_json = excluded.tool_mix_json,
                                     is_demo = excluded.is_demo,
                                     updated_at = excluded.updated_at""",
                    (
                        payload["install_id"],
                        cell["harness"],
                        cell["harness_version"],
                        cell["model"],
                        cell["week_bucket"],
                        cell["session_count"],
                        json.dumps(cell["metrics"]),
                        json.dumps(cell["tool_mix"]),
                        is_demo,
                        now,
                    ),
                )
            self._conn.execute(
                """INSERT INTO rate_limits (install_id, utc_day, count) VALUES (?, ?, ?)
                   ON CONFLICT(install_id, utc_day) DO UPDATE SET count = count + excluded.count""",
                (payload["install_id"], utc_day, len(cells)),
            )
            self._conn.commit()

        return 200, {"status": "accepted", "cells_stored": len(cells), "demo": bool(is_demo)}

    def world(
        self,
        *,
        harness: str,
        harness_version: str,
        model: str,
        week_bucket: str = "",
        include_demo: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        sql = (
            "SELECT install_id, session_count, metrics_json, tool_mix_json, is_demo "
            "FROM submissions WHERE harness = ? AND harness_version = ? AND model = ?"
        )
        params: List[Any] = [harness, harness_version, model]
        if week_bucket:
            sql += " AND week_bucket = ?"
            params.append(week_bucket)
        if not include_demo:
            sql += " AND is_demo = 0"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        distinct = len({r["install_id"] for r in rows})
        if distinct < self.k_anonymity:
            return 200, {
                "status": "suppressed_k_anonymity",
                "contributors": distinct,
                "k_required": self.k_anonymity,
                "message": f"Cell has {distinct} contributors (requires at least {self.k_anonymity} for k-anonymity).",
            }

        demo_c = len({r["install_id"] for r in rows if r["is_demo"] == 1})
        live_c = len({r["install_id"] for r in rows if r["is_demo"] == 0})
        total_sessions = sum(int(r["session_count"]) for r in rows)

        metrics_out: Dict[str, float] = {}
        iqr_out: Dict[str, float] = {}
        for k in sorted(ALLOWED_METRIC_KEYS):
            vals = [json.loads(r["metrics_json"]).get(k, 0.0) for r in rows]
            med, iqr = trimmed_median_and_iqr(vals, self.trim_fraction)
            metrics_out[k] = med
            iqr_out[k] = iqr

        tool_mix_out: Dict[str, float] = {}
        for k in sorted(ALLOWED_TOOL_MIX_KEYS):
            vals = [json.loads(r["tool_mix_json"]).get(k, 0.0) for r in rows]
            med, _ = trimmed_median_and_iqr(vals, self.trim_fraction)
            tool_mix_out[k] = med

        return 200, {
            "status": "ok",
            "harness": harness,
            "harness_version": harness_version,
            "model": model,
            "week_bucket": week_bucket or "all",
            "contributors": distinct,
            "live_contributors": live_c,
            "demo_contributors": demo_c,
            "total_sessions": total_sessions,
            "k_required": self.k_anonymity,
            "trim_fraction": self.trim_fraction,
            "metrics": metrics_out,
            "iqr": iqr_out,
            "tool_mix": tool_mix_out,
        }


def create_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    store: Optional[DriftIndexStore] = None,
) -> ThreadingHTTPServer:
    idx = store or DriftIndexStore(":memory:")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib_parse.urlparse(self.path)
            if parsed.path == "/v1/health":
                self._send(200, {"status": "ok", "k_anonymity": idx.k_anonymity, "trim_fraction": idx.trim_fraction})
                return
            if parsed.path == "/v1/world":
                qs = urllib_parse.parse_qs(parsed.query)
                code, obj = idx.world(
                    harness=qs.get("harness", [""])[0],
                    harness_version=qs.get("harness_version", [""])[0],
                    model=qs.get("model", [""])[0],
                    week_bucket=qs.get("week_bucket", [""])[0],
                    include_demo=qs.get("include_demo", ["1"])[0] != "0",
                )
                self._send(code, obj)
                return
            self._send(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urllib_parse.urlparse(self.path)
            if parsed.path != "/v1/share":
                self._send(404, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "Invalid JSON"})
                return
            code, obj = idx.share(body)
            self._send(code, obj)

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.store = idx  # type: ignore[attr-defined]
    return srv


if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else ":memory:"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8787
    server = create_server("127.0.0.1", port, DriftIndexStore(db))
    print(f"DRIFT_INDEX_READY:http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
