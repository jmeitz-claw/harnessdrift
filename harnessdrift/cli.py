"""Command-line interface for HarnessDrift Lite."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .attribution import attribute_all
from .detector import detect_change_points
from .fingerprint import fingerprint_sessions
from .paired import compare_paired_tasks
from .parsers import load_sessions
from .report import build_report_dict, render_json, render_markdown


def _run_analyze(args: argparse.Namespace) -> int:
    sessions, stats = load_sessions(args.paths)
    if not sessions:
        print("Error: no valid sessions found in provided paths.", file=sys.stderr)
        return 2
    fps = fingerprint_sessions(sessions)
    cps = detect_change_points(
        fps,
        min_window=args.min_window,
        alpha=args.alpha,
        min_effect=args.min_effect,
        n_permutations=args.permutations,
    )
    cps = attribute_all(fps, cps)
    report = build_report_dict(fps, cps, stats, edition="lite")

    output = render_json(report) if args.format == "json" else render_markdown(report)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        print(output)

    if args.fail_on_drift and cps:
        return 1
    return 0


def _run_fingerprint(args: argparse.Namespace) -> int:
    sessions, _stats = load_sessions(args.paths)
    if not sessions:
        print("Error: no valid sessions found in provided paths.", file=sys.stderr)
        return 2
    fps = fingerprint_sessions(sessions)
    print(json.dumps([fp.to_dict() for fp in fps], indent=2))
    return 0


def _run_paired(args: argparse.Namespace) -> int:
    b_sess, _ = load_sessions([args.baseline])
    c_sess, _ = load_sessions([args.candidate])
    if not b_sess or not c_sess:
        print("Error: both baseline and candidate paths must contain valid sessions.", file=sys.stderr)
        return 2
    res = compare_paired_tasks(
        fingerprint_sessions(b_sess),
        fingerprint_sessions(c_sess),
        alpha=args.alpha,
        min_effect=args.min_effect,
    )
    print(json.dumps(res, indent=2))
    if args.fail_on_drift and res["status"] == "paired_drift_detected":
        return 1
    return 0




def _run_share(args: argparse.Namespace) -> int:
    from .drift_index import build_share_payload, submit_share_payload

    sessions, _ = load_sessions(args.paths)
    if not sessions:
        print("No sessions found to share.", file=sys.stderr)
        return 2
    payload = build_share_payload(sessions, install_id=args.install_id, demo=args.demo)
    print("Exact anonymized payload to be sent (no prompts, code, paths, repos, or task text):")
    print(json.dumps(payload, indent=2))
    if not args.yes:
        print("\nDry run only. Re-run with --yes to upload this payload.", file=sys.stderr)
        return 0
    from .drift_index import resolve_index_endpoint

    endpoint = resolve_index_endpoint(args.endpoint)
    resp = submit_share_payload(payload, endpoint, timeout_s=args.timeout)
    print("\nUpload response:")
    print(json.dumps(resp, indent=2))
    return 0


def _run_world(args: argparse.Namespace) -> int:
    from .drift_index import build_share_payload, compare_local_to_world, query_world_index

    sessions, _ = load_sessions(args.paths)
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 2
    payload = build_share_payload(sessions)
    results = []
    for cell in payload["cells"]:
        week = args.week or cell["week_bucket"]
        from .drift_index import resolve_index_endpoint

        world_resp = query_world_index(
            resolve_index_endpoint(args.endpoint),
            harness=cell["harness"],
            harness_version=cell["harness_version"],
            model=cell["model"],
            week_bucket=week,
            include_demo=not args.no_demo,
            timeout_s=args.timeout,
        )
        results.append(compare_local_to_world(cell, world_resp))
    print(json.dumps({"comparisons": results}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harnessdrift",
        description="Detect and attribute behavioral drift in coding-agent session logs (Lite).",
    )
    parser.add_argument("--version", action="version", version=f"harnessdrift {__version__} (lite)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze session logs for behavioral drift and attribute causes.")
    p_an.add_argument("paths", nargs="+", help="Session JSON/JSONL/.gz/.zst files or directories.")
    p_an.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_an.add_argument("--output", "-o", help="Write report to file instead of stdout.")
    p_an.add_argument("--min-window", type=int, default=3, help="Minimum sessions per side of a split.")
    p_an.add_argument("--alpha", type=float, default=0.02, help="Permutation test significance threshold.")
    p_an.add_argument("--min-effect", type=float, default=0.85, help="Minimum |Cohen's d| for a metric shift.")
    p_an.add_argument("--permutations", type=int, default=400, help="Number of permutations for max-scan test.")
    p_an.add_argument("--fail-on-drift", action="store_true", help="Exit 1 when drift is detected (CI mode).")
    p_an.set_defaults(func=_run_analyze)

    p_fp = sub.add_parser("fingerprint", help="Print per-session behavioral fingerprints as JSON.")
    p_fp.add_argument("paths", nargs="+", help="Session files or directories.")
    p_fp.set_defaults(func=_run_fingerprint)

    p_pair = sub.add_parser("paired", help="Compare baseline vs candidate logs paired on shared task_id/prompt_hash.")
    p_pair.add_argument("--baseline", required=True, help="Baseline session file or directory.")
    p_pair.add_argument("--candidate", required=True, help="Candidate session file or directory.")
    p_pair.add_argument("--alpha", type=float, default=0.05)
    p_pair.add_argument("--min-effect", type=float, default=0.5)
    p_pair.add_argument("--fail-on-drift", action="store_true")
    p_pair.set_defaults(func=_run_paired)


    p_sh = sub.add_parser("share", help="Preview and opt-in upload anonymized aggregate fingerprints to the Shared Drift Index.")
    p_sh.add_argument("paths", nargs="+", help="Session files or directories.")
    p_sh.add_argument("--endpoint", default="", help="Shared Drift Index base URL. Overrides HARNESSDRIFT_INDEX_URL and the live default.")
    p_sh.add_argument("--install-id", default=None, help="Optional explicit hex install_id.")
    p_sh.add_argument("--demo", action="store_true", help="Label uploaded cells as demo data.")
    p_sh.add_argument("--timeout", type=float, default=15.0)
    p_sh.add_argument("--yes", action="store_true", help="Required explicit confirmation to upload.")
    p_sh.set_defaults(func=_run_share)

    p_wd = sub.add_parser("world", help="Compare local drift against the Shared Drift Index ('is it me or everyone?').")
    p_wd.add_argument("paths", nargs="+", help="Session files or directories.")
    p_wd.add_argument("--endpoint", default="", help="Shared Drift Index base URL. Overrides HARNESSDRIFT_INDEX_URL and the live default.")
    p_wd.add_argument("--week", default=None, help="Optional ISO week bucket override (YYYY-Www).")
    p_wd.add_argument("--no-demo", action="store_true", help="Exclude demo-labeled public trace cells.")
    p_wd.add_argument("--timeout", type=float, default=15.0)
    p_wd.set_defaults(func=_run_world)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
