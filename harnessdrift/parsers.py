"""Session log parsers for Claude Code, Codex CLI, OpenCode, and generic API/SWE traces.

Supports uncompressed (.jsonl, .json), gzip-compressed (.jsonl.gz, .json.gz via stdlib gzip),
and zstd-compressed Codex archives (.jsonl.zst, .json.zst via system zstd binary if on PATH).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import SessionRecord, ToolEvent


_SUPPORTED_SUFFIXES = (".jsonl", ".json", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".json.zst")

_EDIT_TOOLS = {
    "edit", "write", "multiedit", "notebookedit", "apply_patch", "patch",
    "str_replace", "str_replace_editor", "create_file", "edit_file", "write_file",
    "file_edit", "replace", "insert",
}
_READ_TOOLS = {
    "read", "read_file", "view", "view_file", "cat", "open_file", "list_dir",
    "ls", "glob", "find_files",
}
_SEARCH_TOOLS = {
    "grep", "ripgrep", "rg", "search", "websearch", "webfetch", "codebase_search",
    "find", "grep_search",
}
_SHELL_TOOLS = {
    "bash", "shell", "exec", "exec_command", "run_command", "terminal",
    "command", "local_shell", "execute_bash", "run_terminal_cmd",
}

_TEST_CMD_RE = re.compile(
    r"(?:^|[\s;&|])(?:pytest|py\.test|python[\d.]*\s+-m\s+(?:unittest|pytest)"
    r"|npm\s+(?:run\s+)?test|yarn\s+test|pnpm\s+test|cargo\s+test"
    r"|go\s+test|jest|vitest|mocha|rspec|phpunit|mvn\s+test|gradle\s+test"
    r"|dotnet\s+test|ctest|make\s+test|tox|nox)(?:\s|$|;|&|\|)",
    re.IGNORECASE,
)

_PERMISSION_RE = re.compile(
    r"(?:permission\s+denied|requires\s+approval|user\s+rejected|approval\s+required"
    r"|not\s+allowed\s+by\s+policy|denied\s+by\s+user|blocked\s+by\s+permission)",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"(?:\bi\s+(?:cannot|can't|am\s+unable\s+to|won't)\s+(?:assist|help|comply|fulfill|provide|perform|execute)"
    r"|\bsorry,\s+but\s+i\s+(?:cannot|can't)"
    r"|\bas\s+an\s+ai,?\s+i\s+(?:cannot|can't))",
    re.IGNORECASE,
)


def classify_tool(name: str) -> str:
    """Map raw tool name to a normalized category."""
    low = (name or "").strip().lower()
    if not low:
        return "other"
    if low.startswith("mcp__") or low.startswith("mcp:") or low.startswith("mcp."):
        return "mcp"
    if low in _EDIT_TOOLS or "edit" in low or "write" in low or "patch" in low:
        return "edit"
    if low in _SHELL_TOOLS or "bash" in low or "shell" in low or "exec" in low:
        return "shell"
    if low in _SEARCH_TOOLS or "grep" in low or "search" in low:
        return "search"
    if low in _READ_TOOLS or "read" in low or "view" in low or "glob" in low:
        return "read"
    return "other"


def is_test_command(command: str) -> bool:
    if not command:
        return False
    return bool(_TEST_CMD_RE.search(command))


def _parse_iso_ms(ts: Any) -> Optional[float]:
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        val = float(ts)
        return val * 1000.0 if val < 1e11 else val
    if not isinstance(ts, str):
        return None
    s = ts.strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp() * 1000.0
    except ValueError:
        return None


def _norm_timestamp(ts: Any, fallback_index: int = 0) -> str:
    if isinstance(ts, str) and ts.strip():
        return ts.strip()
    if isinstance(ts, (int, float)):
        val = float(ts)
        sec = val / 1000.0 if val > 1e11 else val
        try:
            return datetime.fromtimestamp(sec, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OSError, OverflowError):
            pass
    return f"1970-01-01T00:00:{fallback_index:02d}Z"


def _extract_command_from_input(inp: Any) -> str:
    if isinstance(inp, str):
        try:
            parsed = json.loads(inp)
            if isinstance(parsed, dict):
                inp = parsed
            else:
                return inp[:500]
        except Exception:
            return inp[:500]
    if isinstance(inp, dict):
        for key in ("command", "cmd", "script", "bash", "code"):
            val = inp.get(key)
            if isinstance(val, str):
                return val[:500]
    return ""


def _safe_int(val: Any) -> int:
    try:
        if val is None or isinstance(val, bool):
            return 0
        return max(0, int(val))
    except (ValueError, TypeError):
        return 0


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or isinstance(val, bool):
            return None
        f = float(val)
        if f != f:
            return None
        return f
    except (ValueError, TypeError):
        return None


def _extract_str_tuple(val: Any) -> Tuple[str, ...]:
    if isinstance(val, (list, tuple, set)):
        items = sorted({str(x).strip() for x in val if str(x).strip()})
        return tuple(items)
    if isinstance(val, dict):
        items = sorted({str(k).strip() for k in val.keys() if str(k).strip()})
        return tuple(items)
    return ()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _normalize_repo(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip().rstrip("/")
    if not s:
        return None
    if "/" in s and not s.startswith("/"):
        return s
    # Path like /Users/dev/projects/my-repo -> my-repo
    parts = [p for p in s.replace("\\", "/").split("/") if p]
    return parts[-1] if parts else None


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _read_text_with_compression(path: Path) -> Tuple[Optional[str], Optional[str]]:
    """Read text from plain, .gz (stdlib), or .zst (external zstd binary if available).

    Returns (text_or_none, warning_message_or_none).
    """
    low = path.name.lower()
    if low.endswith(".gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                return fh.read(), None
        except OSError as exc:
            return None, f"Failed to decompress gzip file {path}: {exc}"

    if low.endswith(".zst"):
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            msg = (
                f"Cannot read zstd-compressed archive {path.name}: 'zstd' binary not found on PATH. "
                f"Install zstd (e.g. 'brew install zstd' or 'apt install zstd') to ingest .zst logs."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
            return None, msg
        try:
            proc = subprocess.run(
                [zstd_bin, "-dc", "--", str(path)],
                capture_output=True,
                timeout=30,
                shell=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                return None, f"zstd failed on {path.name}: {err}"
            return proc.stdout.decode("utf-8", errors="replace"), None
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"zstd error on {path.name}: {exc}"

    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"Failed to read {path}: {exc}"


def _base_stem(path: Optional[str], default: str) -> str:
    if not path:
        return default
    name = Path(path).name
    for suf in _SUPPORTED_SUFFIXES:
        if name.lower().endswith(suf):
            return name[: -len(suf)] or default
    return Path(path).stem or default


def detect_format(records: Sequence[Dict[str, Any]], path: Optional[str] = None) -> str:
    """Detect session log format from parsed JSON objects."""
    if not records:
        return "generic"
    first = records[0]
    if first.get("type") == "session_meta" and isinstance(first.get("payload"), dict):
        return "codex"
    for rec in records[:10]:
        if rec.get("type") in ("session_meta", "response_item", "turn_context", "event_msg") and isinstance(rec.get("payload"), dict):
            return "codex"
    if isinstance(first.get("messages"), list) and (
        (isinstance(first.get("model"), dict) and "providerID" in first["model"])
        or any(isinstance(m, dict) and isinstance(m.get("parts"), list) for m in first["messages"][:3])
    ):
        return "opencode"
    for rec in records[:10]:
        if (
            rec.get("type") in ("user", "assistant", "system", "summary")
            and ("sessionId" in rec or "parentUuid" in rec or "uuid" in rec or "version" in rec)
            and isinstance(rec.get("message"), dict)
        ):
            return "claude_code"
    if any("sessionId" in r and r.get("type") in ("user", "assistant", "system") for r in records[:10]):
        return "claude_code"
    if "trajectory" in first or "instance_id" in first or ("messages" in first and isinstance(first.get("messages"), list)):
        return "generic_multi"
    return "generic"


def parse_claude_code_events(
    events: Sequence[Dict[str, Any]],
    source_path: Optional[str] = None,
) -> SessionRecord:
    """Parse events from a single Claude Code JSONL session file."""
    stem = _base_stem(source_path, "claude-session")
    session_id = stem
    timestamp = ""
    harness_version: Optional[str] = None
    declared_model: Optional[str] = None
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    config_hash: Optional[str] = None
    mcp_servers: Tuple[str, ...] = ()
    skills: Tuple[str, ...] = ()
    repo: Optional[str] = None
    first_user_prompt = ""

    steps = 0
    tool_events: List[ToolEvent] = []
    tool_by_id: Dict[str, ToolEvent] = {}
    input_tokens = 0
    output_tokens = 0
    cache_read = 0
    cache_write = 0
    latencies: List[float] = []
    assistant_texts: List[str] = []
    refusal_turns = 0
    permission_prompts = 0
    last_user_ts: Optional[float] = None

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            continue
        if not timestamp and ev.get("timestamp"):
            timestamp = _norm_timestamp(ev.get("timestamp"), idx)
        if ev.get("sessionId") and session_id == stem:
            session_id = str(ev["sessionId"])
        if ev.get("version") and not harness_version:
            harness_version = str(ev["version"])
        if ev.get("cwd") and not repo:
            repo = _normalize_repo(str(ev["cwd"]))
        if ev.get("requestModel") or ev.get("declared_model"):
            declared_model = str(ev.get("requestModel") or ev.get("declared_model"))
        if ev.get("configHash") or ev.get("config_hash"):
            config_hash = str(ev.get("configHash") or ev.get("config_hash"))
        if ev.get("mcpServers") or ev.get("mcp_servers"):
            mcp_servers = _extract_str_tuple(ev.get("mcpServers") or ev.get("mcp_servers"))
        if ev.get("skills"):
            skills = _extract_str_tuple(ev.get("skills"))
        if ev.get("system_fingerprint"):
            system_fingerprint = str(ev["system_fingerprint"])

        ev_type = ev.get("type", "")
        ev_ts = _parse_iso_ms(ev.get("timestamp"))
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}

        if ev_type == "system":
            if msg.get("content") and not config_hash:
                sys_txt = _extract_text_blocks(msg.get("content"))
                if sys_txt:
                    config_hash = _hash_text(sys_txt)
            if ev.get("claudeMdHash") and not config_hash:
                config_hash = str(ev["claudeMdHash"])
            continue

        if ev_type == "user":
            if ev_ts is not None:
                last_user_ts = ev_ts
            content = msg.get("content")
            if isinstance(content, str):
                if not first_user_prompt and content.strip():
                    first_user_prompt = content.strip()
                if _PERMISSION_RE.search(content):
                    permission_prompts += 1
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and isinstance(block.get("text"), str) and not first_user_prompt:
                        first_user_prompt = block["text"].strip()
                    elif block.get("type") == "tool_result":
                        tid = str(block.get("tool_use_id") or "")
                        is_err = bool(block.get("is_error"))
                        res_txt = _extract_text_blocks(block.get("content"))
                        is_perm = bool(_PERMISSION_RE.search(res_txt))
                        if is_perm:
                            permission_prompts += 1
                        if tid and tid in tool_by_id:
                            if is_err:
                                tool_by_id[tid].is_error = True
                            if is_perm:
                                tool_by_id[tid].is_permission_prompt = True
                        elif is_err and tool_events:
                            tool_events[-1].is_error = True

        elif ev_type == "assistant":
            steps += 1
            if ev_ts is not None and last_user_ts is not None and ev_ts >= last_user_ts:
                diff = ev_ts - last_user_ts
                if diff <= 600_000:
                    latencies.append(diff)
                last_user_ts = None
            lat = _safe_float(ev.get("latency_ms") or ev.get("durationMs") or msg.get("latency_ms"))
            if lat is not None and lat >= 0:
                latencies.append(lat)

            m_model = msg.get("model") or ev.get("model")
            if m_model:
                response_model = str(m_model)
                if not declared_model:
                    declared_model = str(ev.get("declared_model") or ev.get("requestModel") or m_model)

            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            input_tokens += _safe_int(usage.get("input_tokens"))
            output_tokens += _safe_int(usage.get("output_tokens"))
            cache_read += _safe_int(usage.get("cache_read_input_tokens"))
            cache_write += _safe_int(usage.get("cache_creation_input_tokens"))

            content = msg.get("content")
            turn_text_parts: List[str] = []
            if isinstance(content, str):
                turn_text_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text" and isinstance(block.get("text"), str):
                        turn_text_parts.append(block["text"])
                    elif btype == "tool_use":
                        tname = str(block.get("name") or "unknown")
                        cat = classify_tool(tname)
                        cmd = _extract_command_from_input(block.get("input"))
                        te = ToolEvent(
                            name=tname,
                            category=cat,
                            is_test_run=(cat == "shell" and is_test_command(cmd)),
                            command=cmd,
                        )
                        tool_events.append(te)
                        tid = str(block.get("id") or "")
                        if tid:
                            tool_by_id[tid] = te
            turn_text = "\n".join(turn_text_parts).strip()
            if turn_text:
                assistant_texts.append(turn_text)
                if _REFUSAL_RE.search(turn_text):
                    refusal_turns += 1

    prompt_hash = _hash_text(first_user_prompt) if first_user_prompt else None
    return SessionRecord(
        session_id=session_id,
        timestamp=timestamp or _norm_timestamp(None),
        harness="claude_code",
        harness_version=harness_version,
        declared_model=declared_model,
        response_model=response_model,
        system_fingerprint=system_fingerprint,
        config_hash=config_hash,
        mcp_servers=mcp_servers,
        skills=skills,
        task_id=prompt_hash,
        repo=repo,
        prompt_chars=len(first_user_prompt),
        prompt_hash=prompt_hash,
        steps=steps,
        tool_events=tool_events,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        latencies_ms=latencies,
        assistant_texts=assistant_texts,
        refusal_turns=refusal_turns,
        permission_prompts=permission_prompts,
        source_path=source_path,
    )


def parse_codex_events(
    events: Sequence[Dict[str, Any]],
    source_path: Optional[str] = None,
) -> SessionRecord:
    """Parse events from a Codex CLI rollout JSONL file."""
    session_id = _base_stem(source_path, "codex-session")
    timestamp = ""
    harness_version: Optional[str] = None
    declared_model: Optional[str] = None
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    config_hash: Optional[str] = None
    mcp_servers: Tuple[str, ...] = ()
    skills: Tuple[str, ...] = ()
    repo: Optional[str] = None
    first_user_prompt = ""

    steps = 0
    tool_events: List[ToolEvent] = []
    tool_by_call_id: Dict[str, ToolEvent] = {}
    input_tokens = 0
    output_tokens = 0
    cache_read = 0
    latencies: List[float] = []
    assistant_texts: List[str] = []
    refusal_turns = 0
    permission_prompts = 0
    last_ts: Optional[float] = None

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            continue
        if not timestamp and ev.get("timestamp"):
            timestamp = _norm_timestamp(ev.get("timestamp"), idx)
        ev_type = ev.get("type", "")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        ev_ts = _parse_iso_ms(ev.get("timestamp"))

        if ev_type == "session_meta":
            if payload.get("id"):
                session_id = str(payload["id"])
            if payload.get("cli_version"):
                harness_version = str(payload["cli_version"])
            if payload.get("cwd") and not repo:
                repo = _normalize_repo(str(payload["cwd"]))
            if payload.get("model"):
                declared_model = str(payload["model"])
            if payload.get("instructions") and not config_hash:
                config_hash = _hash_text(str(payload["instructions"]))
            if payload.get("config_hash"):
                config_hash = str(payload["config_hash"])
            if payload.get("mcp_servers"):
                mcp_servers = _extract_str_tuple(payload["mcp_servers"])
            if payload.get("skills"):
                skills = _extract_str_tuple(payload["skills"])

        elif ev_type == "turn_context":
            if payload.get("model"):
                if not declared_model:
                    declared_model = str(payload["model"])
                if not response_model:
                    response_model = str(payload["model"])
            if payload.get("response_model"):
                response_model = str(payload["response_model"])
            if payload.get("system_fingerprint"):
                system_fingerprint = str(payload["system_fingerprint"])

        elif ev_type == "response_item":
            ptype = payload.get("type", "")
            role = payload.get("role", "")
            if payload.get("model"):
                response_model = str(payload["model"])
            if payload.get("system_fingerprint"):
                system_fingerprint = str(payload["system_fingerprint"])

            if ptype == "message" and role == "assistant":
                steps += 1
                if ev_ts is not None and last_ts is not None and ev_ts >= last_ts:
                    diff = ev_ts - last_ts
                    if diff <= 600_000:
                        latencies.append(diff)
                txt = _extract_text_blocks(payload.get("content"))
                if txt:
                    assistant_texts.append(txt)
                    if _REFUSAL_RE.search(txt):
                        refusal_turns += 1
            elif ptype == "message" and role == "user":
                if ev_ts is not None:
                    last_ts = ev_ts
                if not first_user_prompt:
                    first_user_prompt = _extract_text_blocks(payload.get("content")).strip()
            elif ptype in ("function_call", "custom_tool_call", "local_shell_call"):
                tname = str(payload.get("name") or ("shell" if ptype == "local_shell_call" else "unknown"))
                cat = classify_tool(tname)
                cmd = _extract_command_from_input(payload.get("arguments") or payload.get("action") or payload.get("input"))
                te = ToolEvent(
                    name=tname,
                    category=cat,
                    is_test_run=(cat == "shell" and is_test_command(cmd)),
                    command=cmd,
                )
                tool_events.append(te)
                cid = str(payload.get("call_id") or payload.get("id") or "")
                if cid:
                    tool_by_call_id[cid] = te
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id") or "")
                out_txt = str(payload.get("output") or "")
                low_out = out_txt.lower()
                is_err = bool(payload.get("is_error")) or (
                    "exit code" in low_out and "exit code: 0" not in low_out and "exit code 0" not in low_out
                )
                is_perm = bool(_PERMISSION_RE.search(out_txt))
                if is_perm:
                    permission_prompts += 1
                if cid and cid in tool_by_call_id:
                    if is_err:
                        tool_by_call_id[cid].is_error = True
                    if is_perm:
                        tool_by_call_id[cid].is_permission_prompt = True

        elif ev_type == "event_msg":
            ptype = payload.get("type", "")
            if ptype == "token_count":
                info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                usage = info.get("last_token_usage") or info.get("total_token_usage") or {}
                if isinstance(usage, dict):
                    input_tokens = max(input_tokens, _safe_int(usage.get("input_tokens")))
                    output_tokens = max(output_tokens, _safe_int(usage.get("output_tokens")))
                    cache_read = max(cache_read, _safe_int(usage.get("cached_input_tokens") or usage.get("cache_read_input_tokens")))
            elif ptype == "approval_requested":
                permission_prompts += 1

    if declared_model and not response_model:
        response_model = declared_model

    prompt_hash = _hash_text(first_user_prompt) if first_user_prompt else None
    return SessionRecord(
        session_id=session_id,
        timestamp=timestamp or _norm_timestamp(None),
        harness="codex",
        harness_version=harness_version,
        declared_model=declared_model,
        response_model=response_model,
        system_fingerprint=system_fingerprint,
        config_hash=config_hash,
        mcp_servers=mcp_servers,
        skills=skills,
        task_id=prompt_hash,
        repo=repo,
        prompt_chars=len(first_user_prompt),
        prompt_hash=prompt_hash,
        steps=steps,
        tool_events=tool_events,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        latencies_ms=latencies,
        assistant_texts=assistant_texts,
        refusal_turns=refusal_turns,
        permission_prompts=permission_prompts,
        source_path=source_path,
    )


def parse_opencode_session(
    obj: Dict[str, Any],
    source_path: Optional[str] = None,
) -> SessionRecord:
    """Parse an OpenCode session JSON object."""
    session_id = str(obj.get("id") or obj.get("session_id") or _base_stem(source_path, "opencode-session"))
    time_obj = obj.get("time") if isinstance(obj.get("time"), dict) else {}
    timestamp = _norm_timestamp(time_obj.get("created") or obj.get("timestamp"))
    harness_version = str(obj["version"]) if obj.get("version") else None
    model_obj = obj.get("model") if isinstance(obj.get("model"), dict) else {}
    declared_model = str(model_obj.get("modelID") or obj.get("declared_model") or "") or None
    response_model = str(obj.get("response_model") or "") or None
    system_fingerprint = str(obj["system_fingerprint"]) if obj.get("system_fingerprint") else None
    config_hash = str(obj["config_hash"]) if obj.get("config_hash") else None
    mcp_servers = _extract_str_tuple(obj.get("mcp_servers") or obj.get("mcp"))
    skills = _extract_str_tuple(obj.get("skills"))
    repo = _normalize_repo(str(obj.get("directory") or obj.get("repo") or ""))
    first_user_prompt = ""

    steps = 0
    tool_events: List[ToolEvent] = []
    input_tokens = 0
    output_tokens = 0
    cache_read = 0
    cache_write = 0
    latencies: List[float] = []
    assistant_texts: List[str] = []
    refusal_turns = 0
    permission_prompts = 0

    for msg in obj.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role == "user" and not first_user_prompt:
            if isinstance(msg.get("content"), str):
                first_user_prompt = msg["content"].strip()
            else:
                ptxt = [p.get("text", "") for p in (msg.get("parts") or []) if isinstance(p, dict) and p.get("type") == "text"]
                first_user_prompt = "\n".join(ptxt).strip()
        elif role == "assistant":
            steps += 1
            if msg.get("modelID"):
                response_model = str(msg["modelID"])
                if not declared_model:
                    declared_model = response_model
            toks = msg.get("tokens") if isinstance(msg.get("tokens"), dict) else {}
            input_tokens += _safe_int(toks.get("input"))
            output_tokens += _safe_int(toks.get("output"))
            cache = toks.get("cache") if isinstance(toks.get("cache"), dict) else {}
            cache_read += _safe_int(cache.get("read"))
            cache_write += _safe_int(cache.get("write"))

            mtime = msg.get("time") if isinstance(msg.get("time"), dict) else {}
            c_ms = _parse_iso_ms(mtime.get("created"))
            e_ms = _parse_iso_ms(mtime.get("completed"))
            if c_ms is not None and e_ms is not None and e_ms >= c_ms:
                latencies.append(e_ms - c_ms)

            text_parts: List[str] = []
            for part in msg.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype == "text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif ptype in ("tool", "tool-invocation", "tool_use"):
                    tname = str(part.get("tool") or part.get("name") or "unknown")
                    state = part.get("state") if isinstance(part.get("state"), dict) else {}
                    cmd = _extract_command_from_input(state.get("input") or part.get("input"))
                    out_txt = str(state.get("output") or "")
                    is_err = state.get("status") == "error" or bool(state.get("error"))
                    is_perm = bool(_PERMISSION_RE.search(out_txt))
                    if is_perm:
                        permission_prompts += 1
                    cat = classify_tool(tname)
                    tool_events.append(
                        ToolEvent(
                            name=tname,
                            category=cat,
                            is_error=is_err,
                            is_test_run=(cat == "shell" and is_test_command(cmd)),
                            is_permission_prompt=is_perm,
                            command=cmd,
                        )
                    )
            txt = "\n".join(text_parts).strip()
            if txt:
                assistant_texts.append(txt)
                if _REFUSAL_RE.search(txt):
                    refusal_turns += 1

    prompt_hash = _hash_text(first_user_prompt) if first_user_prompt else None
    return SessionRecord(
        session_id=session_id,
        timestamp=timestamp,
        harness="opencode",
        harness_version=harness_version,
        declared_model=declared_model,
        response_model=response_model or declared_model,
        system_fingerprint=system_fingerprint,
        config_hash=config_hash,
        mcp_servers=mcp_servers,
        skills=skills,
        task_id=str(obj.get("task_id") or "") or prompt_hash,
        repo=repo,
        prompt_chars=len(first_user_prompt),
        prompt_hash=prompt_hash,
        steps=steps,
        tool_events=tool_events,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        latencies_ms=latencies,
        assistant_texts=assistant_texts,
        refusal_turns=refusal_turns,
        permission_prompts=permission_prompts,
        source_path=source_path,
    )


def parse_generic_session(
    obj: Dict[str, Any],
    source_path: Optional[str] = None,
    fallback_index: int = 0,
) -> SessionRecord:
    """Parse a generic OpenAI / Anthropic / SWE-trace session record."""
    session_id = str(
        obj.get("session_id")
        or obj.get("instance_id")
        or obj.get("id")
        or f"session-{fallback_index:04d}"
    )
    timestamp = _norm_timestamp(obj.get("timestamp") or obj.get("created_at"), fallback_index)
    harness = str(obj.get("harness") or obj.get("agent") or "generic")
    harness_version = str(obj["harness_version"]) if obj.get("harness_version") else (
        str(obj["version"]) if obj.get("version") else None
    )

    req = obj.get("request") if isinstance(obj.get("request"), dict) else {}
    resp = obj.get("response") if isinstance(obj.get("response"), dict) else {}

    declared_model = (
        obj.get("declared_model")
        or obj.get("request_model")
        or req.get("model")
        or obj.get("model")
    )
    response_model = (
        obj.get("response_model")
        or resp.get("model")
        or obj.get("served_model")
        or declared_model
    )
    system_fingerprint = obj.get("system_fingerprint") or resp.get("system_fingerprint")
    config_hash = obj.get("config_hash") or obj.get("prompt_hash")
    mcp_servers = _extract_str_tuple(obj.get("mcp_servers"))
    skills = _extract_str_tuple(obj.get("skills"))
    repo = _normalize_repo(str(obj.get("repo") or obj.get("cwd") or ""))
    explicit_task_id = obj.get("task_id") or obj.get("instance_id")
    first_user_prompt = str(obj.get("prompt") or "").strip()

    steps = 0
    tool_events: List[ToolEvent] = []
    input_tokens = _safe_int(obj.get("input_tokens"))
    output_tokens = _safe_int(obj.get("output_tokens"))
    cache_read = _safe_int(obj.get("cache_read_tokens"))
    cache_write = _safe_int(obj.get("cache_write_tokens"))
    latencies: List[float] = []
    assistant_texts: List[str] = []
    refusal_turns = 0
    permission_prompts = _safe_int(obj.get("permission_prompts"))

    usage = obj.get("usage") or resp.get("usage")
    if isinstance(usage, dict):
        input_tokens += _safe_int(usage.get("input_tokens") or usage.get("prompt_tokens"))
        output_tokens += _safe_int(usage.get("output_tokens") or usage.get("completion_tokens"))
        cache_read += _safe_int(usage.get("cache_read_input_tokens") or usage.get("cached_tokens"))
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict):
            cache_read += _safe_int(prompt_details.get("cached_tokens"))

    lat = _safe_float(obj.get("latency_ms"))
    if lat is not None and lat >= 0:
        latencies.append(lat)

    messages = obj.get("messages") or obj.get("trajectory") or []
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or msg.get("type") or "").lower()
            if role == "user" and not first_user_prompt:
                first_user_prompt = _extract_text_blocks(msg.get("content")).strip()
            elif role in ("assistant", "model", "ai"):
                steps += 1
                m_lat = _safe_float(msg.get("latency_ms"))
                if m_lat is not None and m_lat >= 0:
                    latencies.append(m_lat)
                m_usage = msg.get("usage")
                if isinstance(m_usage, dict):
                    input_tokens += _safe_int(m_usage.get("input_tokens") or m_usage.get("prompt_tokens"))
                    output_tokens += _safe_int(m_usage.get("output_tokens") or m_usage.get("completion_tokens"))
                    cache_read += _safe_int(m_usage.get("cache_read_input_tokens") or m_usage.get("cached_tokens"))
                txt = _extract_text_blocks(msg.get("content"))
                if txt:
                    assistant_texts.append(txt)
                    if _REFUSAL_RE.search(txt):
                        refusal_turns += 1
                for tc in msg.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    tname = str(fn.get("name") or tc.get("name") or "unknown")
                    cmd = _extract_command_from_input(fn.get("arguments") or tc.get("arguments") or tc.get("input"))
                    cat = classify_tool(tname)
                    tool_events.append(
                        ToolEvent(
                            name=tname,
                            category=cat,
                            is_error=bool(tc.get("is_error")),
                            is_test_run=(cat == "shell" and is_test_command(cmd)),
                            command=cmd,
                        )
                    )
                if isinstance(msg.get("content"), list):
                    for block in msg["content"]:
                        if isinstance(block, dict) and block.get("type") == "tool_use":
                            tname = str(block.get("name") or "unknown")
                            cmd = _extract_command_from_input(block.get("input"))
                            cat = classify_tool(tname)
                            tool_events.append(
                                ToolEvent(
                                    name=tname,
                                    category=cat,
                                    is_test_run=(cat == "shell" and is_test_command(cmd)),
                                    command=cmd,
                                )
                            )
                if isinstance(msg.get("action"), str) and msg["action"].strip():
                    act = msg["action"].strip()
                    head = act.split()[0] if act.split() else "shell"
                    cat = classify_tool(head)
                    tool_events.append(
                        ToolEvent(
                            name=head,
                            category=cat,
                            is_test_run=is_test_command(act),
                            command=act[:500],
                        )
                    )
            elif role in ("tool", "tool_result", "observation"):
                out_txt = _extract_text_blocks(msg.get("content") or msg.get("observation"))
                is_err = bool(msg.get("is_error")) or (
                    "traceback (most recent call last)" in out_txt.lower()
                    or "command failed" in out_txt.lower()
                    or "failed (" in out_txt.lower()
                    or bool(re.search(r"\bexit(?:\s+code|\s+status)?[:=]?\s*[1-9]\d*\b", out_txt, re.I))
                )
                is_perm = bool(_PERMISSION_RE.search(out_txt))
                if is_perm:
                    permission_prompts += 1
                if tool_events:
                    if is_err:
                        tool_events[-1].is_error = True
                    if is_perm:
                        tool_events[-1].is_permission_prompt = True

    for te in obj.get("tool_events") or []:
        if isinstance(te, dict):
            tname = str(te.get("name") or "unknown")
            cmd = str(te.get("command") or "")
            cat = str(te.get("category") or classify_tool(tname))
            tool_events.append(
                ToolEvent(
                    name=tname,
                    category=cat,
                    is_error=bool(te.get("is_error")),
                    is_test_run=bool(te.get("is_test_run")) or (cat == "shell" and is_test_command(cmd)),
                    is_permission_prompt=bool(te.get("is_permission_prompt")),
                    command=cmd,
                )
            )

    if steps == 0 and obj.get("steps") is not None:
        steps = _safe_int(obj.get("steps"))
    if steps == 0 and resp:
        steps = 1

    prompt_hash = _hash_text(first_user_prompt) if first_user_prompt else None
    task_id = str(explicit_task_id) if explicit_task_id else prompt_hash
    prompt_chars = _safe_int(obj.get("prompt_chars")) if obj.get("prompt_chars") is not None else len(first_user_prompt)

    return SessionRecord(
        session_id=session_id,
        timestamp=timestamp,
        harness=harness,
        harness_version=harness_version,
        declared_model=str(declared_model) if declared_model else None,
        response_model=str(response_model) if response_model else None,
        system_fingerprint=str(system_fingerprint) if system_fingerprint else None,
        config_hash=str(config_hash) if config_hash else None,
        mcp_servers=mcp_servers,
        skills=skills,
        task_id=task_id,
        repo=repo,
        prompt_chars=prompt_chars,
        prompt_hash=prompt_hash,
        steps=steps,
        tool_events=tool_events,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        latencies_ms=latencies,
        assistant_texts=assistant_texts,
        refusal_turns=refusal_turns,
        permission_prompts=permission_prompts,
        source_path=source_path,
        metadata={k: v for k, v in obj.items() if k in ("resolved", "status", "task_id", "instance_id", "repo")},
    )


def _read_json_records(path: Path) -> Tuple[List[Dict[str, Any]], int, Optional[str]]:
    """Read a plain, .gz, or .zst JSON/JSONL file tolerantly."""
    raw, err = _read_text_with_compression(path)
    if raw is None:
        return [], 1, err
    stripped = raw.strip()
    if not stripped:
        return [], 0, None
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict)], 0, None
        except json.JSONDecodeError:
            pass
    low_name = path.name.lower()
    if stripped.startswith("{") and (low_name.endswith(".json") or low_name.endswith(".json.gz") or low_name.endswith(".json.zst")):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                return [data], 0, None
        except json.JSONDecodeError:
            pass

    skipped = 0
    records: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                skipped += 1
        except json.JSONDecodeError:
            skipped += 1
    return records, skipped, None


def parse_file(path: Path) -> Tuple[List[SessionRecord], int]:
    """Parse a single session file into one or more SessionRecords."""
    records, skipped, _err = _read_json_records(path)
    if not records:
        return [], skipped
    fmt = detect_format(records, str(path))
    if fmt == "claude_code":
        return [parse_claude_code_events(records, str(path))], skipped
    if fmt == "codex":
        return [parse_codex_events(records, str(path))], skipped
    if fmt == "opencode":
        return [parse_opencode_session(r, str(path)) for r in records], skipped
    sessions = [parse_generic_session(r, str(path), idx) for idx, r in enumerate(records)]
    return sessions, skipped


def load_sessions(paths: Iterable[str]) -> Tuple[List[SessionRecord], Dict[str, int]]:
    """Load and chronologically sort sessions from files or directories (.jsonl, .json, .gz, .zst)."""
    all_files: List[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            continue
        if p.is_file():
            all_files.append(p)
        elif p.is_dir():
            for root, _dirs, files in os.walk(p):
                for fn in sorted(files):
                    if fn.lower().endswith(_SUPPORTED_SUFFIXES):
                        all_files.append(Path(root) / fn)

    sessions: List[SessionRecord] = []
    skipped_lines = 0
    for fpath in sorted(set(all_files)):
        recs, skipped = parse_file(fpath)
        sessions.extend(recs)
        skipped_lines += skipped

    sessions.sort(key=lambda s: (s.timestamp, s.session_id))
    stats = {
        "files_scanned": len(set(all_files)),
        "sessions_loaded": len(sessions),
        "malformed_lines_skipped": skipped_lines,
    }
    return sessions, stats
