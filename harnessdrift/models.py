"""Normalized data models for HarnessDrift (stdlib-only, Python 3.9+)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ToolEvent:
    """Single normalized tool invocation observed in a session."""

    name: str
    category: str = "other"
    is_error: bool = False
    is_test_run: bool = False
    is_permission_prompt: bool = False
    command: str = ""
    latency_ms: Optional[float] = None


@dataclass
class SessionRecord:
    """Normalized representation of a single coding-agent session."""

    session_id: str
    timestamp: str
    harness: str
    harness_version: Optional[str] = None
    declared_model: Optional[str] = None
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    config_hash: Optional[str] = None
    mcp_servers: Tuple[str, ...] = ()
    skills: Tuple[str, ...] = ()
    # Input task properties (independent of agent behavior, for task-difficulty control)
    task_id: Optional[str] = None
    repo: Optional[str] = None
    prompt_chars: int = 0
    prompt_hash: Optional[str] = None
    # Observed behavioral fields
    steps: int = 0
    tool_events: List[ToolEvent] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latencies_ms: List[float] = field(default_factory=list)
    assistant_texts: List[str] = field(default_factory=list)
    refusal_turns: int = 0
    permission_prompts: int = 0
    source_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionFingerprint:
    """Behavioral fingerprint extracted from a normalized session."""

    session_id: str
    timestamp: str
    harness: str
    steps: int
    tool_calls: int
    edit_read_ratio: float
    error_retry_rate: float
    refusal_rate: float
    permission_prompt_rate: float
    total_tokens: int
    cache_hit_share: float
    mean_latency_ms: float
    test_run_rate: float
    unverified_done_claim: float
    tool_mix: Dict[str, float] = field(default_factory=dict)
    # Carried metadata for attribution
    harness_version: Optional[str] = None
    declared_model: Optional[str] = None
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    config_hash: Optional[str] = None
    mcp_servers: Tuple[str, ...] = ()
    skills: Tuple[str, ...] = ()
    # Carried input task properties for passive task-difficulty control
    task_id: Optional[str] = None
    repo: Optional[str] = None
    prompt_chars: int = 0
    prompt_bucket: str = "unknown"
    prompt_hash: Optional[str] = None

    def numeric_metrics(self) -> Dict[str, float]:
        return {
            "steps": float(self.steps),
            "tool_calls": float(self.tool_calls),
            "edit_read_ratio": float(self.edit_read_ratio),
            "error_retry_rate": float(self.error_retry_rate),
            "refusal_rate": float(self.refusal_rate),
            "permission_prompt_rate": float(self.permission_prompt_rate),
            "total_tokens": float(self.total_tokens),
            "cache_hit_share": float(self.cache_hit_share),
            "mean_latency_ms": float(self.mean_latency_ms),
            "test_run_rate": float(self.test_run_rate),
            "unverified_done_claim": float(self.unverified_done_claim),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "harness": self.harness,
            "harness_version": self.harness_version,
            "declared_model": self.declared_model,
            "response_model": self.response_model,
            "system_fingerprint": self.system_fingerprint,
            "config_hash": self.config_hash,
            "mcp_servers": list(self.mcp_servers),
            "skills": list(self.skills),
            "task_id": self.task_id,
            "repo": self.repo,
            "prompt_chars": self.prompt_chars,
            "prompt_bucket": self.prompt_bucket,
            "prompt_hash": self.prompt_hash,
            "metrics": self.numeric_metrics(),
            "tool_mix": dict(self.tool_mix),
        }


@dataclass
class MetricShift:
    """Measured shift for a single behavioral metric across a change point."""

    metric: str
    before_mean: float
    after_mean: float
    delta: float
    effect_size: float
    p_value: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "before_mean": round(self.before_mean, 4),
            "after_mean": round(self.after_mean, 4),
            "delta": round(self.delta, 4),
            "effect_size": round(self.effect_size, 4),
            "p_value": round(self.p_value, 4),
        }


@dataclass
class CauseCandidate:
    """Ranked candidate cause for a detected behavioral change point."""

    cause: str
    confidence: float
    evidence: str
    before_value: Optional[str] = None
    after_value: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cause": self.cause,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "before_value": self.before_value,
            "after_value": self.after_value,
        }


@dataclass
class ChangePoint:
    """Detected behavioral change point with attributed causes."""

    index: int
    timestamp: str
    session_id: str
    score: float
    p_value: float
    tool_mix_jsd: float
    metric_shifts: List[MetricShift] = field(default_factory=list)
    primary_cause: str = "unattributed"
    confidence: float = 0.0
    confounded: bool = False
    candidates: List[CauseCandidate] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "score": round(self.score, 4),
            "p_value": round(self.p_value, 4),
            "tool_mix_jsd": round(self.tool_mix_jsd, 4),
            "primary_cause": self.primary_cause,
            "confidence": round(self.confidence, 4),
            "confounded": self.confounded,
            "summary": self.summary,
            "metric_shifts": [m.to_dict() for m in self.metric_shifts],
            "candidates": [c.to_dict() for c in self.candidates],
        }
