"""JSON and Markdown report builders for HarnessDrift."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

from .models import ChangePoint, SessionFingerprint


def build_report_dict(
    fingerprints: Sequence[SessionFingerprint],
    change_points: Sequence[ChangePoint],
    load_stats: Dict[str, int],
    edition: str = "lite",
    extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a structured JSON-serializable analysis report."""
    status = "drift_detected" if change_points else "stable"
    report: Dict[str, Any] = {
        "tool": "harnessdrift",
        "edition": edition,
        "status": status,
        "summary": {
            "sessions_analyzed": len(fingerprints),
            "change_points_detected": len(change_points),
            "files_scanned": load_stats.get("files_scanned", 0),
            "malformed_lines_skipped": load_stats.get("malformed_lines_skipped", 0),
            "harnesses": sorted({fp.harness for fp in fingerprints}),
            "unverified_done_claims": int(sum(1 for fp in fingerprints if fp.unverified_done_claim >= 0.5)),
        },
        "change_points": [cp.to_dict() for cp in change_points],
        "fingerprints": [fp.to_dict() for fp in fingerprints],
    }
    if extras:
        report.update(extras)
    return report


def render_json(report: Dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=False)


def render_markdown(report: Dict[str, Any]) -> str:
    """Render a concise, human-readable Markdown report."""
    s = report["summary"]
    lines = [
        f"# HarnessDrift Report ({report.get('edition', 'lite').upper()})",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Sessions analyzed:** {s['sessions_analyzed']} (from {s['files_scanned']} files)",
        f"- **Change points detected:** {s['change_points_detected']}",
        f"- **Harnesses observed:** {', '.join(s['harnesses']) or 'none'}",
        f"- **Unverified 'done' claims:** {s['unverified_done_claims']}",
        "",
    ]

    cps = report.get("change_points") or []
    if not cps:
        lines.append("No statistically significant behavioral change points were detected.")
        lines.append("")
    else:
        lines.append("## Detected Change Points")
        lines.append("")
        for i, cp in enumerate(cps, 1):
            lines.append(
                f"### {i}. Session `{cp['session_id']}` ({cp['timestamp']}) -- `{cp['primary_cause']}` "
                f"(confidence {cp['confidence']:.0%}, p={cp['p_value']:.4f})"
            )
            lines.append("")
            lines.append(cp["summary"])
            lines.append("")
            if cp.get("metric_shifts"):
                lines.append("**Top behavioral shifts:**")
                for ms in cp["metric_shifts"][:5]:
                    lines.append(
                        f"- `{ms['metric']}`: {ms['before_mean']:.3f} -> {ms['after_mean']:.3f} "
                        f"(delta {ms['delta']:+.3f}, d={ms['effect_size']:+.2f}, p={ms['p_value']:.4f})"
                    )
                lines.append("")
            if cp.get("tool_mix_jsd", 0.0) > 0.0:
                lines.append(f"- Tool-mix divergence (JSD): `{cp['tool_mix_jsd']:.4f}`")
                lines.append("")
            if cp.get("candidates"):
                lines.append("**Ranked causes:**")
                for cand in cp["candidates"]:
                    lines.append(
                        f"- `{cand['cause']}` ({cand['confidence']:.0%}): {cand['evidence']}"
                    )
                lines.append("")

    return "\n".join(lines)
