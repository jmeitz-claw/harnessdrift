"""HarnessDrift Lite -- Local-first behavioral drift detection, attribution, and Shared Drift Index client."""
from __future__ import annotations

__version__ = "1.1.0"
__edition__ = "lite"

from .attribution import attribute_all, attribute_change_point
from .detector import detect_change_points, jensen_shannon_divergence
from .drift_index import (
    build_share_payload,
    compare_local_to_world,
    get_or_create_install_id,
    iso_week_bucket,
    query_world_index,
    submit_share_payload,
    validate_share_payload,
)
from .fingerprint import classify_prompt_bucket, fingerprint_session, fingerprint_sessions
from .models import CauseCandidate, ChangePoint, MetricShift, SessionFingerprint, SessionRecord, ToolEvent
from .paired import compare_paired_tasks
from .parsers import detect_format, load_sessions, parse_file
from .report import build_report_dict, render_json, render_markdown

__all__ = [
    "__version__",
    "__edition__",
    "CauseCandidate",
    "ChangePoint",
    "MetricShift",
    "SessionFingerprint",
    "SessionRecord",
    "ToolEvent",
    "attribute_all",
    "attribute_change_point",
    "build_report_dict",
    "build_share_payload",
    "classify_prompt_bucket",
    "compare_local_to_world",
    "compare_paired_tasks",
    "detect_change_points",
    "detect_format",
    "fingerprint_session",
    "fingerprint_sessions",
    "get_or_create_install_id",
    "iso_week_bucket",
    "jensen_shannon_divergence",
    "load_sessions",
    "parse_file",
    "query_world_index",
    "render_json",
    "render_markdown",
    "submit_share_payload",
    "validate_share_payload",
]
