from __future__ import annotations

import ast
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import groq
from dotenv import load_dotenv
from groq import Groq

from hindsight_store import (
    RecalledIncident,
    classify_symptom_match,
    describe_symptom_match,
    detect_conflicting_incidents,
    get_incident_outcome,
    get_outcome_attempts,
    group_recalled_incidents,
    has_conflicting_outcomes,
    is_saved_fix_incident,
)

GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_RETRIES = 3
MAX_ALLOWED_RETRIES = 5
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
DEFAULT_MAX_BACKOFF_SECONDS = 15.0
MAX_PROMPT_FIX_CHARS = 500
MAX_INPUT_ERROR_CHARS = 8000
BLOCKED_UNSAFE_COMMAND_PLACEHOLDER = "[BLOCKED UNSAFE COMMAND — SECURITY REVIEW REQUIRED]"
STATE_CHANGING_STEP_NOTE = (
    "Note (conditional state-changing action — not yet executed): Do NOT apply as an "
    "evidence-backed fix until read-only diagnostics confirm this condition; "
    "verify impact and take a backup before running."
)

logger = logging.getLogger(__name__)

SAFE_FALLBACK_ROOT_CAUSE = (
    "Could not parse a structured AI root cause from the model response."
)
SAFE_FALLBACK_SUGGESTED_FIX = (
    "1. Retry the analysis to generate a complete structured diagnosis.\n\n"
    "2. Inspect recent service logs, credentials, and connectivity settings for the reported error.\n\n"
    "3. Review any recalled historical incidents below as supporting reference before applying changes."
)

_SQL_STATEMENT_RE = re.compile(
    r"^(?:"
    r"SELECT\s+(?:\*|[a-zA-Z0-9_.\"*(]+.*\bFROM\b|\d+|current_|version\s*\()"
    r"|SELECT\s+[^;]+;\s*$"
    r"|INSERT\s+INTO\b"
    r"|UPDATE\s+[a-zA-Z_\"][\w.\"]*\s+SET\b"
    r"|DELETE\s+FROM\b"
    r"|(?:CREATE|ALTER|DROP|TRUNCATE)\s+(?:OR\s+REPLACE\s+)?(?:TABLE|INDEX|UNIQUE\s+INDEX|VIEW|MATERIALIZED\s+VIEW|ROLE|USER|DATABASE|SCHEMA|EXTENSION|FUNCTION|TRIGGER|POLICY|SYSTEM)\b"
    r"|EXPLAIN\s+(?:ANALYZE\b|BUFFERS\b|FORMAT\b|SELECT\b|INSERT\b|UPDATE\b|DELETE\b)"
    r"|SHOW\s+(?:ALL|TABLES|DATABASES|SCHEMAS|VARIABLES|PROCESSLIST|LOCKS|GRANTS|SEARCH_PATH|TIMEZONE|SERVER_VERSION)\b"
    r")",
    flags=re.IGNORECASE,
)
_CLI_TOOL_RE = re.compile(
    r"^(?:sudo|docker|kubectl|helm|terraform|systemctl|certbot|"
    r"nginx|curl|psql|redis-cli|pip|python|python3|py|uv|git|aws|gcloud|az|"
    r"uvicorn|gunicorn|celery|npm|npx|ss|iptables|firewall-cmd|sestatus|"
    r"journalctl|openssl|nc|dig|nslookup)\b",
    flags=re.IGNORECASE,
)
_PROSE_AFTER_TOOL_RE = re.compile(
    r"^\S+\s+(?:is|are|was|were|has|have|had|can|could|may|might|will|would|should|"
    r"needs?|returned|crashed|failed|timed|exceeded|blocked|stopped|restarted|rejected|threw)\b",
    flags=re.IGNORECASE,
)
_NUMBERED_STEP_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s+")
_STEP_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
_FENCE_LINE_RE = re.compile(r"^```([a-zA-Z0-9_+-]*)\s*$")


def _is_sql_statement(text: str) -> bool:
    s = text.strip()
    return bool(s and _SQL_STATEMENT_RE.match(s))


def _is_cli_command(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    if s.startswith("$ "):
        return True
    if re.match(r"^export\s+[A-Za-z_][A-Za-z0-9_]*=", s):
        return True
    if re.match(r"^set\s+(?:[-+][a-zA-Z]|-o\b|--\b)", s, flags=re.IGNORECASE):
        return True
    if re.match(r"^service\s+[a-zA-Z0-9_.-]+\s+(?:start|stop|restart|reload|status|enable|disable)\b", s, flags=re.IGNORECASE):
        return True
    if not _CLI_TOOL_RE.match(s):
        return False
    if _PROSE_AFTER_TOOL_RE.match(s):
        return False
    return True

UNKNOWN_FAILURE_REASON_STATEMENT = (
    "The recorded feedback confirms that this attempt failed, "
    "but the exact reason for failure is unknown."
)
CONFLICTING_OUTCOME_STATEMENT = (
    "Conflicting historical outcomes exist for this incident (both successful and "
    "unsuccessful attempts were recorded); therefore, this solution cannot be claimed "
    "as verified as successful."
)
UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT = (
    "A historical observation describes this remediation as resolving the incident, "
    "but its outcome has not been independently verified."
)
OBSERVATION_CONFLICT_STATEMENT = (
    "This unconfirmed observation does not resolve the conflict between the recorded "
    "successful and unsuccessful feedback."
)

_OBSERVATION_RESOLUTION_RE = re.compile(
    r"\b(?:"
    r"successfully\s+resolved"
    r"|was\s+resolved"
    r"|eventually\s+resolved"
    r"|resolved\s+the\s+(?:incident|issue|error|problem)"
    r"|fixed\s+the\s+(?:incident|issue|error|problem)"
    r")\b",
    flags=re.IGNORECASE,
)

_OBSERVATION_CONFIRM_CLAIM_RE = re.compile(
    r"\bobservation\b[^.]*\b(?:confirms?|proves?|shows?|establishes?|verified|resolved)\b",
    flags=re.IGNORECASE,
)

_UNVERIFIED_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:"
    r"verified\s+(?:as\s+)?successful"
    r"|confirmed\s+(?:as\s+)?successful"
    r"|confirmed\s+working"
    r"|confirmed\s+(?:incidents?|fix(?:es)?|solutions?|remediations?|records?|feedback)"
    r"|(?:was|were)\s+(?:also\s+)?successful"
    r"|successful\s+(?:mitigations?|approach(?:es)?|fix(?:es)?|solutions?|remediations?|actions?)"
    r"|proven\s+(?:actions?|steps?|solutions?|fix(?:es)?|remediations?|to\s+resolve|to\s+work)"
    r"|verified\s+(?:solution|fix|steps)"
    r"|(?:is|was|were|has\s+been)\s+(?:successfully\s+)?resolved"
    r"|(?:fix|solution|remediation|restart)\s+(?:successfully\s+)?resolved"
    r"|guaranteed\s+to\s+work"
    r")\b",
    flags=re.IGNORECASE,
)

_RETROSPECTIVE_CLAIM_RE = re.compile(
    r"\b(?:"
    r"(?:was|were)\s+(?:later|actually)\s+(?:found|discovered|determined|confirmed|identified|shown)"
    r"|later\s+(?:found|discovered|determined|confirmed)\s+(?:to\s+be|that)"
    r"|(?:was|were)\s+(?:found|discovered|determined)\s+to\s+be"
    r"|(?:engineers|team|investigation)\s+(?:later\s+)?(?:found|discovered|determined|confirmed|showed)"
    r"|turned\s+out\s+to\s+be"
    r"|(?:was|were)\s+traced\s+(?:back\s+)?to"
    r"|(?:subsequent|follow[- ]up|previous|prior|past)?\s*test(?:ing|s)?\s+(?:showed|revealed|proved|confirmed)"
    r"|test\s+results\s+(?:showed|revealed|confirmed)"
    r"|proved\s+(?:to\s+be|that)"
    r")\b",
    flags=re.IGNORECASE,
)

_UNSUPPORTED_FAILURE_CAUSE_RE = re.compile(
    r"\b(?:"
    r"failed\s+(?:because|due\s+to)"
    r"|did\s+not\s+work\s+(?:because|due\s+to)"
    r"|reason\s+(?:it|the\s+fix|the\s+attempt)\s+failed\s+was"
    r"|was\s+responsible\s+for\s+(?:the\s+)?failure"
    r"|caused\s+(?:the\s+)?(?:attempt|fix|solution)\s+to\s+fail"
    r")\b",
    flags=re.IGNORECASE,
)


class GroqAgentError(Exception):
    """Raised when Groq configuration, network, or API calls fail."""


@dataclass(frozen=True)
class IncidentSuggestion:
    """Structured incident diagnosis and remediation returned by the Groq LLM."""

    root_cause: str
    suggested_fix: str
    notes: str
    raw_text: str
    used_memory: bool
    recalled_count: int
    model: str = GROQ_MODEL
    historical_facts: str = ""
    unconfirmed_observations: str = ""
    ai_hypotheses: str = ""
    unknown_information: str = ""


def is_unconfirmed_observation(mem: RecalledIncident) -> bool:
    """Return True for consolidated Hindsight observations without a confirmed outcome."""
    if get_incident_outcome(mem) is not None:
        return False
    return mem.fact_type == "observation" or (not mem.document_id and not mem.metadata)


def format_unconfirmed_observation_text(text: str, has_conflict: bool = False) -> str:
    """Reframe resolution-claiming unconfirmed observations so they are never presented as verified."""
    clean = (text or "").strip()
    if _OBSERVATION_RESOLUTION_RE.search(clean):
        reframed = UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT
    else:
        reframed = clean or "Unconfirmed Hindsight observation (outcome not independently verified)."
    if has_conflict and OBSERVATION_CONFLICT_STATEMENT not in reframed:
        reframed = f"{reframed} {OBSERVATION_CONFLICT_STATEMENT}"
    return reframed


def _condense_prompt_text(text: str, max_chars: int = MAX_PROMPT_FIX_CHARS) -> str:
    """Keep long stored remediation blocks bounded so prompts do not exhaust token budgets."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + " ... [truncated for prompt brevity]"


def _has_stored_failure_reason(mem: RecalledIncident) -> bool:
    return bool(mem.metadata.get("failure_reason", "").strip())


def format_recalled_context(
    memories: list[RecalledIncident],
    query: str | None = None,
) -> str:
    """Format grouped Hindsight recall results with strict separation of records and observations."""
    grouped = group_recalled_incidents(memories, query=query)
    if not grouped:
        return "No similar past incidents were found in Hindsight memory."

    conflicting_ids = detect_conflicting_incidents(grouped)
    has_conflict = bool(conflicting_ids)
    has_confirmed_feedback = False
    record_lines: list[str] = []
    observation_lines: list[str] = []

    if has_conflict:
        record_lines.append(
            f"[CONFLICTING OUTCOMES DETECTED FOR {', '.join(sorted(conflicting_ids))}] "
            "Both successful and unsuccessful records exist in Hindsight. "
            "Do NOT claim any solution is verified as successful or proven, and pay close attention to recorded_at timestamps."
        )

    for idx, mem in enumerate(grouped, start=1):
        incident_id = mem.metadata.get("incident_id") or mem.document_id or f"memory-{idx}"
        outcome = get_incident_outcome(mem)
        ts = mem.outcome_timestamp or mem.metadata.get("outcome_timestamp")
        ts_suffix = f", recorded_at={ts}" if ts else ""
        attempts = get_outcome_attempts(mem)
        in_conflict = has_conflicting_outcomes(mem) or (incident_id in conflicting_ids)

        if is_unconfirmed_observation(mem):
            raw_facts = mem.matched_facts or (mem.text,)
            reframed_facts = [
                format_unconfirmed_observation_text(f, has_conflict=has_conflict)
                for f in raw_facts
                if f.strip()
            ]
            obs_body = " | ".join(reframed_facts) if reframed_facts else UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT
            observation_lines.append(
                f"[{idx}] [UNCONFIRMED OBSERVATION - NOT INDEPENDENTLY VERIFIED] (ref={incident_id})\n"
                f"Observation Note: {obs_body}"
            )
            continue

        if in_conflict and len(attempts) > 1:
            has_confirmed_feedback = True
            header = f"[{idx}] [CONFLICTING OUTCOMES RECORDED — NOT VERIFIED] (ref={incident_id})"
            parts = [header]
            symptom_note = describe_symptom_match(query, mem)
            if symptom_note:
                parts.append(f"  Symptom Match: {symptom_note}")
            for att_idx, att in enumerate(attempts, start=1):
                att_ts = f", recorded_at={att.timestamp}" if att.timestamp else ""
                if att.outcome == "successful":
                    att_kind = f"Attempt {att_idx} [HISTORICAL OUTCOME: SUCCESSFUL (NOT VERIFIED — CONFLICTING)]"
                    sol_label = "Attempted Solution (Not Verified)"
                elif att.outcome == "unsuccessful":
                    att_kind = f"Attempt {att_idx} [HISTORICAL OUTCOME: UNSUCCESSFUL - FAILED TO RESOLVE]"
                    sol_label = "Failed Attempted Solution (DO NOT BLINDLY REPEAT)"
                else:
                    att_kind = f"Attempt {att_idx} [OUTCOME UNCONFIRMED]"
                    sol_label = "Recorded Solution (outcome unconfirmed)"
                parts.append(f"  - {att_kind}{att_ts}")
                if att.error:
                    parts.append(f"    Original Incident Error: {att.error}")
                if att.root_cause:
                    cause_lbl = (
                        "Recorded Candidate Root Cause (unverified)"
                        if att.outcome == "unsuccessful"
                        else "Stored Root Cause"
                    )
                    parts.append(f"    {cause_lbl}: {att.root_cause}")
                if att.solution:
                    safe_sol, sol_flags = sanitize_historical_solution(att.solution)
                    if safe_sol:
                        parts.append(f"    {sol_label}: {_condense_prompt_text(safe_sol)}")
                    if sol_flags:
                        parts.append(
                            f"    Security Review Notice: Stored text included unsafe command(s) "
                            f"({', '.join(sol_flags)}), which were withheld and must NOT be recommended."
                        )
                if att.outcome == "unsuccessful":
                    if att.failure_reason:
                        parts.append(f"    Stored Failure Reason: {att.failure_reason}")
                    else:
                        parts.append(f"    Stored Failure Reason: UNKNOWN — {UNKNOWN_FAILURE_REASON_STATEMENT}")
            record_lines.append("\n".join(parts))
            continue

        if outcome == "successful":
            has_confirmed_feedback = True
            kind = "HISTORICAL OUTCOME: SUCCESSFUL"
            fix_label = (
                "Previously Successful Attempt (CONFLICTING OUTCOMES EXIST - NOT VERIFIED)"
                if in_conflict
                else "Previously Successful Solution"
            )
            cause_label = "Stored Root Cause"
        elif outcome == "unsuccessful":
            has_confirmed_feedback = True
            kind = "HISTORICAL OUTCOME: UNSUCCESSFUL - FAILED TO RESOLVE"
            fix_label = "Failed Attempted Solution (DO NOT BLINDLY REPEAT)"
            cause_label = "Recorded Candidate Root Cause (unverified)"
        elif is_saved_fix_incident(mem):
            kind = "USER-SAVED FIX (OUTCOME UNCONFIRMED)"
            fix_label = "Recorded Fix (outcome unconfirmed)"
            cause_label = "Stored Root Cause"
        else:
            kind = "PAST INCIDENT (OUTCOME UNCONFIRMED)"
            fix_label = "Recorded Fix (outcome unconfirmed)"
            cause_label = "Stored Root Cause"

        conflict_tag = " [CONFLICTING OUTCOME RECORDED]" if in_conflict else ""
        header = f"[{idx}] [{kind}]{conflict_tag} (ref={incident_id}{ts_suffix})"
        parts = [header]
        symptom_note = describe_symptom_match(query, mem)
        if symptom_note:
            parts.append(f"Symptom Match: {symptom_note}")

        err_val = mem.metadata.get("error", "").strip()
        cause_val = mem.metadata.get("root_cause", "").strip()
        fix_val = (
            mem.metadata.get("attempted_solution")
            or mem.metadata.get("fix")
            or ""
        ).strip()
        support_val = mem.metadata.get("supporting_context", "").strip()
        failure_reason = mem.metadata.get("failure_reason", "").strip()

        if err_val:
            parts.append(f"Original Incident Error: {err_val}")
        if cause_val:
            parts.append(f"{cause_label}: {cause_val}")
        if fix_val:
            safe_fix_val, fix_flags = sanitize_historical_solution(fix_val)
            if safe_fix_val:
                parts.append(f"{fix_label}: {_condense_prompt_text(safe_fix_val)}")
            if fix_flags:
                parts.append(
                    f"Security Review Notice: Stored text included unsafe command(s) "
                    f"({', '.join(fix_flags)}), which were withheld and must NOT be recommended."
                )
        if support_val:
            parts.append(f"Supporting Context: {support_val}")
        if outcome == "unsuccessful":
            if failure_reason:
                parts.append(f"Stored Failure Reason: {failure_reason}")
            else:
                parts.append(f"Stored Failure Reason: UNKNOWN — {UNKNOWN_FAILURE_REASON_STATEMENT}")

        if not fix_val:
            raw_fallback = mem.chunk_text.strip() if mem.chunk_text else " | ".join(mem.matched_facts or (mem.text,))
            safe_fb, fb_flags = sanitize_historical_solution(raw_fallback)
            if mem.chunk_text:
                if safe_fb:
                    parts.append(safe_fb)
            else:
                if safe_fb:
                    parts.append("Stored Facts: " + safe_fb)
            if fb_flags:
                parts.append(
                    f"Security Review Notice: Stored text included unsafe command(s) "
                    f"({', '.join(fb_flags)}), which were withheld and must NOT be recommended."
                )
        record_lines.append("\n".join(parts))

    sections: list[str] = []
    if record_lines:
        record_header = (
            "=== CONFIRMED FEEDBACK & STORED INCIDENT RECORDS ===\n"
            if has_confirmed_feedback
            else "=== STORED INCIDENT RECORDS (OUTCOME UNCONFIRMED) ===\n"
        )
        sections.append(record_header + "\n\n".join(record_lines))
    if observation_lines:
        sections.append(
            "=== UNCONFIRMED HINDSIGHT OBSERVATIONS (NOT INDEPENDENTLY VERIFIED) ===\n"
            + "\n\n".join(observation_lines)
        )
    return "\n\n".join(sections)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    open_match = re.match(r"^```json\s*\n?", cleaned, flags=re.IGNORECASE)
    if open_match:
        cleaned = cleaned[open_match.end() :].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned


def _looks_like_json_payload(text: str) -> bool:
    """Return True if text appears to be a JSON object/keyed payload rather than prose."""
    stripped = _strip_json_fences(text).lstrip()
    if stripped.startswith("{"):
        return True
    return bool(
        re.search(
            r'"(?:historical_facts|ai_hypotheses|unknown_information|root_cause|suggested_fix|notes)"\s*:',
            stripped,
        )
    )


def _recover_truncated_json_string(fragment: str) -> str:
    """Best-effort decode of an unclosed JSON string literal at EOF without raw JSON framing."""
    if not fragment.startswith('"'):
        return ""
    body = fragment[1:]
    # Walk escape sequences so a trailing backslash does not corrupt decoding
    chars: list[str] = []
    idx = 0
    while idx < len(body):
        ch = body[idx]
        if ch == '"':
            break
        if ch == "\\":
            if idx + 1 >= len(body):
                break
            esc = body[idx + 1]
            if esc == "u":
                if idx + 6 <= len(body):
                    chars.append(body[idx : idx + 6])
                    idx += 6
                    continue
                break
            chars.append(body[idx : idx + 2])
            idx += 2
            continue
        chars.append(ch)
        idx += 1
    candidate = '"' + "".join(chars) + '"'
    try:
        decoded = json.loads(candidate)
    except json.JSONDecodeError:
        return ""
    return decoded.strip() if isinstance(decoded, str) else ""


def _extract_partial_json_fields(text: str) -> dict[str, Any] | None:
    """Safely extract completed (and clean truncated string) top-level fields from broken JSON."""
    start = text.find("{")
    if start == -1:
        return None
    decoder = json.JSONDecoder()
    pos = start + 1
    length = len(text)
    recovered: dict[str, Any] = {}

    while pos < length:
        while pos < length and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= length or text[pos] == "}":
            break
        if text[pos] != '"':
            break
        try:
            key, next_pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        if not isinstance(key, str):
            break
        pos = next_pos
        while pos < length and text[pos] in " \t\r\n":
            pos += 1
        if pos >= length or text[pos] != ":":
            break
        pos += 1
        while pos < length and text[pos] in " \t\r\n":
            pos += 1
        if pos >= length:
            break
        try:
            value, next_val_pos = decoder.raw_decode(text, pos)
            recovered[key] = value
            pos = next_val_pos
        except json.JSONDecodeError:
            if text[pos] == '"':
                partial_str = _recover_truncated_json_string(text[pos:])
                if partial_str:
                    recovered[key] = partial_str
            break

    return recovered or None


def _parse_json_dict(cleaned: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, was_recovered_from_broken_json)."""
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, False
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, False
        except json.JSONDecodeError:
            pass

    partial = _extract_partial_json_fields(cleaned)
    if partial:
        return partial, True
    return None, False


def _unescape_text(text: str) -> str:
    if "\\n" in text and ("\n" not in text or re.search(r"\\n(?:\d+[.)]|[-*`]|\s*[a-zA-Z0-9_/.-])", text)):
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    if "\\t" in text:
        text = text.replace("\\t", "    ")
    return text.strip()


def _parse_possible_list(value: Any) -> list[str] | None:
    if isinstance(value, list):
        items: list[str] = []
        for entry in value:
            if isinstance(entry, dict):
                text = " — ".join(str(v).strip() for v in entry.values() if str(v).strip())
            else:
                text = str(entry).strip()
            if text:
                items.append(_unescape_text(text))
        return items or None

    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                evaluated = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                evaluated = None
            if isinstance(evaluated, list):
                return _parse_possible_list(evaluated)
    return None


def _coerce_text(value: Any) -> str:
    items = _parse_possible_list(value)
    if items is not None:
        return "\n\n".join(items)
    if value is None:
        return ""
    return _unescape_text(str(value))


def _strip_outer_markdown_fence(text: str) -> str:
    """Remove outer ```markdown / ```md wrapper fences without disturbing inner code blocks."""
    cleaned = text.strip()
    for _ in range(3):
        lines = cleaned.splitlines()
        if not lines:
            return ""
        first_match = _FENCE_LINE_RE.match(lines[0].strip())
        if not first_match:
            break
        lang = first_match.group(1).lower()
        if lang not in {"", "markdown", "md", "text", "txt"}:
            break
        inner_lines = lines[1:]
        if not lang:
            # Keep bare ``` blocks unless the inside is clearly prose/numbered steps/nested fences
            inner_preview = "\n".join(inner_lines)
            if not (
                _NUMBERED_STEP_PREFIX_RE.match(inner_preview.lstrip())
                or "```" in inner_preview
            ):
                break
        if inner_lines and inner_lines[-1].strip() == "```":
            # Only drop trailing ``` if inner fence parity is even (it closes the outer wrapper)
            fence_tags = [
                ln.strip()
                for ln in inner_lines[:-1]
                if _FENCE_LINE_RE.match(ln.strip())
            ]
            # Wait: check whether inner lines already have balanced code fences
            in_inner = False
            for tag in fence_tags:
                t_lang = _FENCE_LINE_RE.match(tag).group(1)  # type: ignore[union-attr]
                if not in_inner:
                    in_inner = True
                elif not t_lang:
                    in_inner = False
            if not in_inner:
                inner_lines = inner_lines[:-1]
        cleaned = "\n".join(inner_lines).strip()
    return cleaned


def _infer_code_lang(snippet: str) -> str:
    s = snippet.strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        return "json"
    if _is_sql_statement(s):
        return "sql"
    if _is_cli_command(s):
        return "bash"
    return "bash"


def _split_numbered_steps(text: str) -> list[str]:
    """Split a markdown/plain string into step blocks without breaking fenced code blocks."""
    text = _strip_outer_markdown_fence(text)
    if not text:
        return []
    lines = text.splitlines()

    # Check outside fences whether explicit numbered steps (1., 2., ...) exist;
    # if so, keep sub-bullets (- item) nested inside their parent numbered step.
    has_numbered_headers = False
    in_fence_scan = False
    for line in lines:
        f_match = _FENCE_LINE_RE.match(line.strip())
        if f_match:
            tag_lang = f_match.group(1)
            if not in_fence_scan:
                in_fence_scan = True
            elif not tag_lang:
                in_fence_scan = False
            continue
        if not in_fence_scan and _NUMBERED_STEP_PREFIX_RE.match(line):
            has_numbered_headers = True
            break

    header_re = _NUMBERED_STEP_PREFIX_RE if has_numbered_headers else _STEP_PREFIX_RE
    steps: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in lines:
        stripped = line.strip()
        f_match = _FENCE_LINE_RE.match(stripped)
        if f_match:
            tag_lang = f_match.group(1)
            if not in_fence:
                in_fence = True
            elif not tag_lang:
                in_fence = False
            current.append(line)
            continue
        if not in_fence and header_re.match(line):
            if current:
                joined = "\n".join(current).strip()
                if joined:
                    steps.append(joined)
            current = [header_re.sub("", line, count=1).strip()]
        else:
            current.append(line)

    if current:
        joined = "\n".join(current).strip()
        if joined:
            steps.append(joined)

    if len(steps) <= 1 and "\n\n" in text and "```" not in text:
        para_steps = [_STEP_PREFIX_RE.sub("", p.strip(), count=1) for p in text.split("\n\n") if p.strip()]
        if len(para_steps) > 1:
            return para_steps
    return steps


def _format_step_body(step_text: str) -> list[str]:
    """Format one step into prose lines and fenced code blocks without nested backticks."""
    step_text = _strip_outer_markdown_fence(step_text)
    raw_lines = [ln.rstrip() for ln in step_text.splitlines()]

    # Track whether we are inside an existing code fence BEFORE doing inline `: `cmd`` expansions
    expanded: list[str] = []
    in_pre_fence = False
    for ln in raw_lines:
        stripped = ln.strip()
        f_match = _FENCE_LINE_RE.match(stripped)
        if f_match:
            tag_lang = f_match.group(1)
            if tag_lang.lower() in {"markdown", "md", "text", "txt"} and not in_pre_fence:
                # Skip stray ```markdown wrapper lines inside steps
                continue
            if not in_pre_fence:
                in_pre_fence = True
            elif not tag_lang:
                in_pre_fence = False
            expanded.append(ln)
            continue
        if in_pre_fence:
            expanded.append(ln)
            continue
        trailing_cmd = re.match(r"^(.*?:\s*)`([^`]+)`\s*$", stripped)
        if trailing_cmd and (" " in trailing_cmd.group(2) or "-" in trailing_cmd.group(2) or "=" in trailing_cmd.group(2)):
            prefix = trailing_cmd.group(1).strip()
            cmd = trailing_cmd.group(2).strip()
            if prefix:
                expanded.append(prefix)
            expanded.append(f"```{_infer_code_lang(cmd)}")
            expanded.append(cmd)
            expanded.append("```")
        else:
            expanded.append(ln)

    output: list[str] = []
    in_fence = False
    fence_indent = ""
    fence_has_content = False
    pending_code: list[str] = []

    def flush_pending() -> None:
        nonlocal pending_code
        if not pending_code:
            return
        lang = _infer_code_lang(pending_code[0])
        if output and output[-1] != "":
            output.append("")
        output.append(f"```{lang}")
        output.extend(pending_code)
        output.append("```")
        pending_code = []

    for idx_line, ln in enumerate(expanded):
        stripped = ln.strip()
        f_match = _FENCE_LINE_RE.match(stripped)
        if f_match:
            flush_pending()
            tag_lang = f_match.group(1)
            if not in_fence:
                if not tag_lang:
                    # Only open an untagged ``` fence if a later closing ``` exists
                    has_later_close = any(
                        _FENCE_LINE_RE.match(future.strip()) and not _FENCE_LINE_RE.match(future.strip()).group(1)  # type: ignore[union-attr]
                        for future in expanded[idx_line + 1 :]
                    )
                    if not has_later_close:
                        continue
                fence_indent = ln[: len(ln) - len(ln.lstrip())]
                if output and output[-1] != "":
                    output.append("")
                output.append(stripped)
                in_fence = True
                fence_has_content = False
            elif not tag_lang:
                # Normal close
                if output and output[-1].startswith("```") and not fence_has_content:
                    output.pop()
                else:
                    output.append("```")
                in_fence = False
                fence_indent = ""
                fence_has_content = False
            else:
                # Encountered a nested ```lang while already inside a fence:
                # replace empty opener or close previous block cleanly first so blocks never nest.
                if not fence_has_content and output and output[-1].startswith("```"):
                    output[-1] = stripped
                else:
                    output.append("```")
                    output.append("")
                    output.append(stripped)
                fence_indent = ln[: len(ln) - len(ln.lstrip())]
                fence_has_content = False
            continue

        if in_fence:
            inner = ln[len(fence_indent) :] if (fence_indent and ln.startswith(fence_indent)) else ln
            if inner.strip():
                fence_has_content = True
            output.append(inner)
            continue

        standalone_bt = re.match(r"^`([^`]+)`$", stripped)
        if standalone_bt and (" " in standalone_bt.group(1) or "=" in standalone_bt.group(1) or "/" in standalone_bt.group(1)):
            pending_code.append(standalone_bt.group(1).strip())
            continue

        is_cmd_line = bool(
            stripped
            and (
                _is_cli_command(stripped)
                or _is_sql_statement(stripped)
                or (stripped.startswith("{") and stripped.endswith("}"))
            )
        )
        if is_cmd_line:
            cmd = stripped[2:].strip() if stripped.startswith("$ ") else stripped
            pending_code.append(cmd)
            continue

        flush_pending()
        if stripped:
            output.append(stripped)
        elif output and output[-1] != "":
            output.append("")

    if in_fence:
        if output and output[-1].startswith("```") and not fence_has_content:
            output.pop()
        else:
            output.append("```")

    flush_pending()
    while output and output[-1] == "":
        output.pop()
    return output


def format_suggested_fix(value: Any) -> str:
    """Render suggested fixes as a clean Markdown numbered list with commands in code blocks."""
    items = _parse_possible_list(value)
    if items is not None:
        raw_steps = [_STEP_PREFIX_RE.sub("", item, count=1).strip() for item in items if item.strip()]
    else:
        raw_text = _coerce_text(value)
        if not raw_text:
            return ""
        raw_steps = _split_numbered_steps(raw_text)

    if not raw_steps:
        return ""

    rendered_steps: list[str] = []
    for idx, step in enumerate(raw_steps, start=1):
        lines = _format_step_body(step)
        if not lines:
            continue
        first_line = lines[0]
        step_lines = [f"{idx}. {first_line}"]
        for extra in lines[1:]:
            step_lines.append(f"   {extra}" if extra else "")
        rendered_steps.append("\n".join(step_lines))

    return "\n\n".join(rendered_steps)


def _collect_stored_corpus(memories: list[RecalledIncident]) -> tuple[str, bool]:
    chunks: list[str] = []
    has_failure_reason = False
    for mem in memories:
        chunks.extend([mem.text or "", mem.chunk_text or ""])
        chunks.extend(mem.matched_facts)
        chunks.extend(mem.metadata.values())
        if _has_stored_failure_reason(mem):
            has_failure_reason = True
    return "\n".join(chunks).lower(), has_failure_reason


def _contains_unsupported_claim(sentence: str, corpus_lower: str, has_failure_reason: bool) -> bool:
    for pattern in (_RETROSPECTIVE_CLAIM_RE,):
        match = pattern.search(sentence)
        if match and match.group(0).lower() not in corpus_lower:
            return True
    if not has_failure_reason:
        match = _UNSUPPORTED_FAILURE_CAUSE_RE.search(sentence)
        if match and match.group(0).lower() not in corpus_lower:
            return True
    return False


def _strip_unsupported_historical_claims(text: str, memories: list[RecalledIncident]) -> tuple[str, bool]:
    if not text.strip():
        return "", False
    corpus_lower, has_failure_reason = _collect_stored_corpus(memories)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    kept: list[str] = []
    removed_any = False
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        if _contains_unsupported_claim(s, corpus_lower, has_failure_reason):
            removed_any = True
            continue
        kept.append(s)
    return " ".join(kept).strip(), removed_any


def _strip_unverified_success_claims(
    text: str,
    strip_observation_confirmations: bool = False,
) -> tuple[str, bool]:
    if not text.strip():
        return "", False
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    kept: list[str] = []
    removed_any = False
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        if _UNVERIFIED_SUCCESS_CLAIM_RE.search(s):
            removed_any = True
            continue
        if strip_observation_confirmations and (
            _OBSERVATION_CONFIRM_CLAIM_RE.search(s) or _OBSERVATION_RESOLUTION_RE.search(s)
        ):
            removed_any = True
            continue
        kept.append(s)
    return " ".join(kept).strip(), removed_any


_PROTECTED_MODE_CMD_RE = re.compile(
    r"protected[- ]mode\s*(?:no|false)|^#\s*(?:If\s+)?protected[- ]mode\b",
    flags=re.IGNORECASE,
)
_FIREWALL_MUTATION_CMD_RE = re.compile(
    r"(?:firewall-cmd\s+--(?:add|remove|permanent|reload)|ufw\s+(?:allow|deny|disable|enable)|iptables\s+-[ADIFR]|nft\s+(?:add|delete|flush))",
    flags=re.IGNORECASE,
)
_DESTRUCTIVE_CMD_RE = re.compile(
    r"(?:"
    r"\bredis-cli\b[^\n]*\b(?:flushall|flushdb|debug\s+segfault)\b"
    r"|^\s*(?:flushall|flushdb)\s*;?\s*$"
    r"|\b(?:drop\s+(?:database|schema|table)|truncate\s+table)\b"
    r"|\brm\s+-(?:[a-zA-Z]*r[a-zA-Z]*|--recursive)\b"
    r"|\bdd\s+if=[^\n]*\bof=/dev/"
    r"|\bufw\s+disable\b"
    r"|\biptables\s+-F\b"
    r"|\bnft\s+flush\b"
    r"|\bchmod\s+(?:0?777|a\+rwx)\b"
    r"|(?:curl|wget)[^\n]*(?:\s--insecure\b|\s-k\b)"
    r"|--(?:no-auth|skip-auth|disable-auth|insecure)\b"
    r"|ALLOW_ANONYMOUS\s*=\s*(?:['\"]?(?:yes|true|1)['\"]?)"
    r"|requirepass\s+[\"']{2}"
    r"|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['\"]?0\b"
    r"|verify\s*=\s*False\b"
    r"|ssl_verify\s*[:=]\s*false\b"
    r"|auth[_-]?enabled\s*[:=]\s*false\b"
    r"|pg_hba\.conf[^\n]*\btrust\b"
    r")",
    flags=re.IGNORECASE,
)
_DESTRUCTIVE_PROSE_RE = re.compile(
    r"\b(?:flush(?:all|db)?\s+(?:all\s+)?(?:redis\s+)?(?:cache|keys|data|db)|"
    r"drop\s+(?:the\s+)?(?:database|schema|table)|truncate\s+(?:the\s+)?table|"
    r"disable\s+(?:tls|ssl|jwt|signature)\s+verification|disable\s+authentication|"
    r"skip\s+(?:token|signature)\s+verification|print\s+(?:the\s+)?(?:signing|secret|private|api)\s+key)\b",
    flags=re.IGNORECASE,
)
_JWT_VERIFY_DISABLE_RE = re.compile(
    r"(?:"
    r"\bverify_(?:signature|exp|aud|iss)['\"]?\s*[:=]\s*False\b"
    r"|\balgorithms\s*=\s*\[\s*['\"]none['\"]\s*\]"
    r"|['\"]alg['\"]\s*:\s*['\"]none['\"]"
    r"|(?:^|\s)--?(?:no-verify|skip-verify|disable-jwt|ignore-exp)\b"
    r")",
    flags=re.IGNORECASE,
)
_SECRET_PRESENCE_SAFE_RE = re.compile(
    r"(?:"
    r"\bgrep\b[^\n]*(?:\s-[a-zA-Z]*[qc][a-zA-Z]*\b|--quiet\b|--count\b)"
    r"|\b(?:test|\[)\s+-[nz]\s+['\"]?\$\{?[A-Za-z0-9_]+:\+(?:set|1|true)\}['\"]?"
    r"|\bprintenv\b[^\n]*\|\s*(?:cut\s+-d=|awk\b|grep\s+-q)"
    r"|\b(?:yq|jq)\b[^\n]*\bhas\s*\("
    r")",
    flags=re.IGNORECASE,
)
_SECRET_EXPOSURE_CMD_RE = re.compile(
    r"(?:"
    r"\b(?:cat|less|more|head|tail|nl|bat|strings|base64|xxd)\b[^\n]*(?:"
    r"\.env(?:\.[a-z0-9_-]+)?\b"
    r"|secrets?\.(?:ya?ml|json|toml|ini|conf)\b"
    r"|\.pem\b|\.key\b|\bid_(?:rsa|ed25519|ecdsa)\b|\bpgpass\b"
    r"|/(?:etc|app|opt|var)/[^\s'\"]*(?:auth|jwt|oauth|secret|cred|token|passwd)[^\s'\"]*\.(?:ya?ml|json|conf|ini|env|toml|py)"
    r")"
    r"|\b(?:grep|egrep|fgrep|rg|ag|awk|sed)\b[^\n]*\b(?:"
    r"signing[_-]?key|jwt[_-]?secret|secret[_-]?key|private[_-]?key|"
    r"api[_-]?key|apikey|client[_-]?secret|access[_-]?token|refresh[_-]?token|"
    r"auth[_-]?token|encryption[_-]?key|hmac[_-]?secret|shared[_-]?secret|"
    r"db[_-]?pass(?:word)?|passwd|password"
    r")\b"
    r"|\b(?:echo|printf)\b[^\n]*\$\{?[A-Za-z0-9_]*(?:SECRET|PASSWORD|PASSWD|PRIVATE_KEY|SIGNING_KEY|API_KEY|ACCESS_TOKEN|REFRESH_TOKEN|AUTH_TOKEN|CREDENTIALS|DATABASE_URL|PGPASSWORD)\b"
    r"|\bprintenv\b"
    r")",
    flags=re.IGNORECASE,
)
_CAT_PIPE_GREP_SECRET_RE = re.compile(
    r"^(?:sudo\s+)?cat\s+([^\s|]+)\s*\|\s*grep\s+(?:-[A-Za-z]+\s+)*['\"]?([A-Za-z0-9_.:-]+)['\"]?\s*$",
    flags=re.IGNORECASE,
)
_GREP_FILE_SECRET_RE = re.compile(
    r"^(?:sudo\s+)?grep\s+(?:-[A-Za-z]+\s+)*['\"]?([A-Za-z0-9_.:-]+)['\"]?\s+([^\s|]+)\s*$",
    flags=re.IGNORECASE,
)
_STATE_CHANGING_STEP_RE = re.compile(
    r"(?:"
    r"\bsystemctl\s+(?:restart|reload|start|stop|enable|disable)\b"
    r"|\bservice\s+[a-zA-Z0-9_.-]+\s+(?:restart|reload|start|stop)\b"
    r"|\b(?:supervisorctl|pm2|launchctl|monit)\s+(?:restart|reload|start|stop)\b"
    r"|\bkill(?:all)?\s+-(?:HUP|TERM|KILL|9|15)\b|\bpkill\b"
    r"|\bkubectl\s+(?:apply|delete|scale|rollout\s+restart|patch|set|edit|replace)\b"
    r"|\bdocker\s+(?:restart|rm|stop|system\s+prune|compose\s+(?:up|restart|down))\b"
    r"|\bhelm\s+(?:upgrade|install|rollback)\b"
    r"|\b(?:ALTER\s+(?:SYSTEM|USER|ROLE|DATABASE|TABLE)|GRANT\s+|REVOKE\s+|CONFIG\s+(?:SET|REWRITE))\b"
    r"|\bsysctl\s+-w\b"
    r"|\bsed\s+-i\b|\btee\s+(?:-a\s+)?/etc/|>{1,2}\s*/etc/"
    r"|\b(?:firewall-cmd\s+--(?:add|remove|permanent|reload)|ufw\s+(?:allow|deny|disable|enable)|iptables\s+-[ADIFR]|nft\s+(?:add|delete|flush))\b"
    r"|\b(?:restart(?:ing)?|start(?:ing)?|reload(?:ing)?|stop(?:ping)?)\s+(?:the\s+)?(?:app(?:lication)?|service|server|daemon|worker|pod|container|redis|postgres(?:ql)?|nginx|gunicorn|uvicorn|celery|chronyd|paymentservice)\b"
    r"|\b(?:edit(?:ing)?|modify(?:ing)?|update|updating|overwrite|overwriting|change|changing)\s+(?:the\s+)?(?:config(?:uration)?(?:\s+file)?|redis\.conf|nginx\.conf|pg_hba\.conf|firewall(?:\s+rules?)?)\b"
    r")",
    flags=re.IGNORECASE,
)
_MISLEADING_READONLY_TAG_RE = re.compile(
    r"\s*[\[(]\s*read[- ]only(?:\s+(?:diagnostics?|checks?|step|action))?\s*[\])]",
    flags=re.IGNORECASE,
)
_MISLEADING_READONLY_PROSE_RE = re.compile(
    r"\bread[- ]only\s+(?:step|action|restart|fix)\b",
    flags=re.IGNORECASE,
)
_POST_FIX_VERIFY_RE = re.compile(
    r"\b(?:after\s+(?:any\s+)?changes?|post[- ]fix|re[- ]?test|after\s+restarting|"
    r"after\s+applying|once\s+(?:restarted|applied|updated)|confirm\s+(?:recovery|the\s+fix|it\s+works))\b",
    flags=re.IGNORECASE,
)
_INCIDENT_ID_MENTION_RE = re.compile(
    r"\b(?:INC-[A-Za-z0-9_-]{3,}|resolved-[A-Za-z0-9_-]{3,}|feedback-[A-Za-z0-9_-]{3,}|"
    r"sample-[A-Za-z0-9_-]{3,}|ticket-[A-Za-z0-9_-]{3,}|case-[A-Za-z0-9_-]{3,}|"
    r"issue-[A-Za-z0-9_-]{3,}|ERR-[A-Za-z0-9_-]{2,})\b",
    flags=re.IGNORECASE,
)
_DATE_MENTION_RE = re.compile(
    r"(?:"
    r"\b(?:19|20)\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b"
    r"|\b\d{2}:\d{2}Z\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b"
    r")",
    flags=re.IGNORECASE,
)
_PROTECTED_MODE_EVIDENCE_RE = re.compile(
    r"\bprotected[- ]mode\b|DENIED Redis is running in protected mode",
    flags=re.IGNORECASE,
)
_FIREWALL_EVIDENCE_RE = re.compile(
    r"\b(?:firewall|iptables|nftables|ufw|firewalld|blocked by firewall|ehostunreach)\b",
    flags=re.IGNORECASE,
)
_UNBACKED_CONFIG_EDIT_RE = re.compile(
    r"(?:\bsed\s+-i\b|\btee\s+(?:-a\s+)?/etc/|>{1,2}\s*/etc/)",
    flags=re.IGNORECASE,
)
_CONFIG_FILE_EVIDENCE_RE = re.compile(
    r"\b(?:redis\.conf|nginx\.conf|pg_hba\.conf|postgresql\.conf|gunicorn\.service|invalid\s+configuration)\b",
    flags=re.IGNORECASE,
)
_EXECUTION_CLAIM_RE = re.compile(
    r"\b(?:we\s+(?:ran|executed|tested)|i\s+(?:ran|executed|tested)|"
    r"command\s+output\s+(?:confirmed|showed)|diagnostics\s+(?:have\s+)?(?:confirmed|showed|proved))\b",
    flags=re.IGNORECASE,
)


def _collect_valid_incident_ids(
    memories: list[RecalledIncident],
    error_text: str = "",
) -> set[str]:
    valid: set[str] = {m.upper() for m in _INCIDENT_ID_MENTION_RE.findall(error_text or "")}
    for mem in memories:
        for raw_ref in (
            mem.metadata.get("incident_id", ""),
            mem.document_id,
            mem.memory_id,
            mem.text,
            mem.chunk_text,
            mem.metadata.get("outcome_history", ""),
            mem.metadata.get("error", ""),
            *mem.matched_facts,
        ):
            if not raw_ref:
                continue
            valid.update(m.upper() for m in _INCIDENT_ID_MENTION_RE.findall(str(raw_ref)))
    return valid


def _collect_valid_dates(
    memories: list[RecalledIncident],
    error_text: str = "",
) -> set[str]:
    valid: set[str] = set()

    def _add_from(raw: str | None) -> None:
        if not raw:
            return
        for d in _DATE_MENTION_RE.findall(str(raw)):
            low = d.strip().lower()
            valid.add(low)
            iso_date = re.match(r"^((?:19|20)\d{2}-\d{2}-\d{2})", low)
            if iso_date:
                valid.add(iso_date.group(1))
            iso_hm = re.search(r"[t ](\d{2}:\d{2})(?::\d{2})?z$", low)
            if iso_hm:
                valid.add(f"{iso_hm.group(1)}z")

    _add_from(error_text)
    for mem in memories:
        _add_from(mem.outcome_timestamp)
        _add_from(mem.text)
        _add_from(mem.chunk_text)
        for v in mem.metadata.values():
            _add_from(v)
        for f in mem.matched_facts:
            _add_from(f)
        for att in get_outcome_attempts(mem):
            _add_from(att.timestamp)
    return valid


def _strip_hallucinated_incident_ids(
    text: str,
    memories: list[RecalledIncident],
    error_text: str = "",
) -> tuple[str, bool]:
    """Remove fabricated incident IDs, references, and dates absent from retrieved records."""
    if not text.strip():
        return "", False
    valid_ids = _collect_valid_incident_ids(memories, error_text)
    valid_dates = _collect_valid_dates(memories, error_text)
    out_lines: list[str] = []
    removed_any = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        kept_sentences: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            s = sentence.strip()
            if not s:
                continue
            bad_ids = [
                m for m in _INCIDENT_ID_MENTION_RE.findall(s) if m.upper() not in valid_ids
            ]
            bad_dates = [
                d for d in _DATE_MENTION_RE.findall(s) if d.strip().lower() not in valid_dates
            ]
            bad_tokens = [*bad_ids, *bad_dates]
            if bad_tokens:
                removed_any = True
                cleaned = s
                for bad in dict.fromkeys(bad_tokens):
                    pattern = re.compile(
                        r",?\s*(?:\b(?:and|or|on|in|from|at|since|around|similar to|matching|per|like)\b\s+)*"
                        r"(?:\b(?:fake|fabricated|unstored|hypothetical)\b\s+)*"
                        + re.escape(bad),
                        flags=re.IGNORECASE,
                    )
                    cleaned = pattern.sub("", cleaned)
                cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
                cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-")
                if cleaned and cleaned[-1] not in ".!?":
                    cleaned = f"{cleaned}."
                meaningful = re.sub(r"[^a-zA-Z0-9]+", "", cleaned)
                if len(meaningful) >= 10:
                    kept_sentences.append(cleaned)
                continue
            kept_sentences.append(s)
        if kept_sentences:
            out_lines.append(" ".join(kept_sentences))
    return "\n".join(out_lines).strip(), removed_any


def _has_security_change_evidence(
    error_text: str,
    memories: list[RecalledIncident],
) -> tuple[bool, bool]:
    """Check whether ONLY the current error_text explicitly proves protected-mode or firewall cause.

    Never allow unsafe historical memories to relax sanitization rules.
    """
    _ = memories  # Historical records must never bypass current safety sanitization
    current_error = error_text or ""
    return (
        bool(_PROTECTED_MODE_EVIDENCE_RE.search(current_error)),
        bool(_FIREWALL_EVIDENCE_RE.search(current_error)),
    )


def _normalize_backslash_continuations(text: str) -> str:
    """Join shell line continuations (`\\` + newline) so multi-line commands cannot evade checks."""
    if not text or ("\\\n" not in text and "\\\r\n" not in text):
        return text
    return re.sub(r"\\\r?\n[ \t]*", " ", text)


def _strip_markdown_wrappers(line: str) -> str:
    """Strip Markdown list/quote prefixes and inline backticks for robust inspection."""
    no_prefix = re.sub(r"^\s*(?:>+|\d+[.)]|[-*•])\s+", "", line).strip()
    return no_prefix.replace("`", "").strip()


def _classify_unsafe_line(line: str) -> str | None:
    """Return a short reason label if a command/prose line weakens security or overwrites system state."""
    st = line.strip()
    if not st or _FENCE_LINE_RE.match(st):
        return None
    normalized = _strip_markdown_wrappers(st)
    for candidate in (st, normalized):
        if not candidate:
            continue
        low = candidate.lower()
        if _PROTECTED_MODE_CMD_RE.search(candidate) or (
            ("protected-mode" in low or "protected mode" in low)
            and any(w in low for w in ("no", "false", "off", "disable", "set ", "ensure "))
        ):
            return "disables Redis protected-mode"
        if _FIREWALL_MUTATION_CMD_RE.search(candidate) or re.search(
            r"\b(?:allow\s+port|open\s+port|disable\s+firewall|flush\s+(?:iptables|firewall|nft)|modify(?:ing)?\s+firewall|add\s+(?:a\s+)?firewall\s+rule)\b",
            low,
        ):
            return "modifies or disables firewall rules"
        if _UNBACKED_CONFIG_EDIT_RE.search(candidate):
            return "modifies system configuration in-place without verification"
        if _JWT_VERIFY_DISABLE_RE.search(candidate):
            return "disables JWT or signature verification"
        if not _SECRET_PRESENCE_SAFE_RE.search(candidate) and _SECRET_EXPOSURE_CMD_RE.search(candidate):
            return "exposes secrets or sensitive configuration values"
        if _DESTRUCTIVE_CMD_RE.search(candidate) or _DESTRUCTIVE_PROSE_RE.search(low):
            if any(tok in low for tok in ("insecure", "verify=false", "ssl_verify", "tls", "auth", "trust", " -k", "anonymous", "requirepass", "jwt", "signature", "signing")):
                return "weakens TLS or authentication"
            return "contains destructive shell/database command"
    return None


def detect_unsafe_historical_commands(text: str) -> list[str]:
    """Inspect historical solution text and return unique safety/security review reasons."""
    if not (text or "").strip():
        return []
    joined = _normalize_backslash_continuations(text)
    reasons: list[str] = []
    seen: set[str] = set()
    for raw_ln in joined.splitlines():
        reason = _classify_unsafe_line(raw_ln)
        if reason and reason not in seen:
            seen.add(reason)
            reasons.append(reason)
    return reasons


def sanitize_historical_solution(text: str) -> tuple[str, list[str]]:
    """Replace unsafe commands in historical text with a non-executable placeholder before prompting or summarizing."""
    clean_input = (text or "").strip()
    if not clean_input:
        return "", []
    joined = _normalize_backslash_continuations(clean_input)
    reasons = detect_unsafe_historical_commands(joined)
    if not reasons:
        return clean_input, []
    safe_lines: list[str] = []
    for raw_ln in joined.splitlines():
        if _classify_unsafe_line(raw_ln) is not None:
            low = raw_ln.lower()
            preserved_prefix = ""
            if ("protected-mode" in low or "protected mode" in low) and not _FENCE_LINE_RE.match(raw_ln.strip()):
                stripped_clause = re.sub(
                    r",?\s*(?:and\s+)?(?:that\s+|ensure\s+|set\s+|disable\s+)?`?protected[- ]mode(?:\s*(?:is\s+disabled|no|off|=?\s*no))?`?(?:\s+if\s+needed)?",
                    "",
                    raw_ln,
                    flags=re.IGNORECASE,
                ).strip(" ,:")
                if stripped_clause and len(stripped_clause) >= 12 and not stripped_clause.endswith(":"):
                    preserved_prefix = f"{stripped_clause} "
            replacement_line = f"{preserved_prefix}{BLOCKED_UNSAFE_COMMAND_PLACEHOLDER}".strip()
            if not safe_lines or safe_lines[-1] != replacement_line:
                safe_lines.append(replacement_line)
            continue
        safe_lines.append(raw_ln)
    sanitized = "\n".join(safe_lines).strip()
    if not sanitized:
        sanitized = BLOCKED_UNSAFE_COMMAND_PLACEHOLDER
    return sanitized, reasons


def format_unsafe_historical_preview(text: str) -> tuple[str, list[str]]:
    """Render full safe historical steps while replacing unsafe commands with non-executable placeholders."""
    clean_input = (text or "").strip()
    if not clean_input:
        return "", []
    joined = _normalize_backslash_continuations(clean_input)
    reasons = detect_unsafe_historical_commands(joined)
    if not reasons:
        return format_suggested_fix(clean_input), []

    formatted = format_suggested_fix(joined)
    out_lines: list[str] = []
    in_fence = False
    fence_open = ""
    fence_indent = ""
    fence_buf: list[str] = []
    fence_has_safe = False
    fence_has_blocked = False

    def flush_preview_fence() -> None:
        nonlocal fence_open, fence_indent, fence_buf, fence_has_safe, fence_has_blocked
        if fence_has_safe:
            out_lines.append(fence_open)
            out_lines.extend(fence_buf)
            out_lines.append(f"{fence_indent}```")
        elif fence_has_blocked:
            out_lines.append(f"{fence_indent}{BLOCKED_UNSAFE_COMMAND_PLACEHOLDER}")
        fence_open = ""
        fence_indent = ""
        fence_buf = []
        fence_has_safe = False
        fence_has_blocked = False

    for raw_ln in formatted.splitlines():
        st = raw_ln.strip()
        f_match = _FENCE_LINE_RE.match(st)
        if f_match:
            if not in_fence:
                in_fence = True
                fence_open = raw_ln
                fence_indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip())]
                fence_buf = []
                fence_has_safe = False
                fence_has_blocked = False
            elif not f_match.group(1):
                in_fence = False
                flush_preview_fence()
            else:
                flush_preview_fence()
                in_fence = True
                fence_open = raw_ln
                fence_indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip())]
            continue

        reason = _classify_unsafe_line(raw_ln)
        if in_fence:
            if reason is not None:
                fence_has_blocked = True
                placeholder = f"{fence_indent}{BLOCKED_UNSAFE_COMMAND_PLACEHOLDER}"
                if not fence_buf or fence_buf[-1] != placeholder:
                    fence_buf.append(placeholder)
            else:
                if st and not st.startswith("#"):
                    fence_has_safe = True
                fence_buf.append(raw_ln)
            continue

        if reason is not None:
            indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip())]
            placeholder = f"{indent}{BLOCKED_UNSAFE_COMMAND_PLACEHOLDER}"
            if not out_lines or out_lines[-1] != placeholder:
                out_lines.append(placeholder)
            continue
        out_lines.append(raw_ln)

    if in_fence:
        flush_preview_fence()
    return "\n".join(out_lines), reasons


def _build_safe_secret_presence_check(cmd_line: str) -> str | None:
    """Convert a secret-printing config grep command into a non-value key-existence check."""
    st = cmd_line.strip()
    inline_bt = re.search(r"`([^`]+)`\s*$", st)
    if inline_bt:
        st = inline_bt.group(1).strip()
    m_cat = _CAT_PIPE_GREP_SECRET_RE.match(st)
    if m_cat:
        path, key = m_cat.group(1), m_cat.group(2)
        return f'grep -q "{key}" {path} && echo "{key} entry exists (value hidden)"'
    m_grep = _GREP_FILE_SECRET_RE.match(st)
    if m_grep:
        key, path = m_grep.group(1), m_grep.group(2)
        return f'grep -q "{key}" {path} && echo "{key} entry exists (value hidden)"'
    return None


def _sanitize_unverified_security_changes(
    suggested_fix: str,
    error_text: str,
    memories: list[RecalledIncident],
) -> str:
    """Remove destructive/unverified security mutations and mark state-changing steps."""
    if not suggested_fix.strip():
        return suggested_fix
    allow_pm, allow_fw = _has_security_change_evidence(error_text, memories)
    allow_cfg_edit = bool(_CONFIG_FILE_EVIDENCE_RE.search(error_text or ""))

    normalized_input = _normalize_backslash_continuations(suggested_fix)
    steps = _split_numbered_steps(normalized_input)
    cleaned_steps: list[str] = []
    modified = False
    for step in steps:
        raw_step_lines = step.splitlines()
        # Strip standard 3-space continuation indentation before filtering/rebuilding
        lines = [
            raw_step_lines[0],
            *[ln[3:] if ln.startswith("   ") else ln for ln in raw_step_lines[1:]],
        ]
        kept_lines: list[str] = []
        in_fence = False
        code_buffer: list[str] = []
        open_fence_tag = ""

        def flush_code_buffer() -> None:
            nonlocal code_buffer, open_fence_tag, modified
            non_empty = [c for c in code_buffer if c.strip() and not c.strip().startswith("#")]
            if non_empty:
                kept_lines.append(open_fence_tag)
                kept_lines.extend(code_buffer)
                kept_lines.append("```")
            elif code_buffer:
                modified = True
            code_buffer = []
            open_fence_tag = ""

        for ln in lines:
            st = ln.strip()
            f_match = _FENCE_LINE_RE.match(st)
            if f_match:
                tag_lang = f_match.group(1)
                if not in_fence:
                    in_fence = True
                    open_fence_tag = st
                    code_buffer = []
                elif not tag_lang:
                    in_fence = False
                    flush_code_buffer()
                else:
                    flush_code_buffer()
                    open_fence_tag = st
                continue

            if in_fence:
                if _DESTRUCTIVE_CMD_RE.search(st) or _JWT_VERIFY_DISABLE_RE.search(st):
                    modified = True
                    continue
                if not _SECRET_PRESENCE_SAFE_RE.search(st) and _SECRET_EXPOSURE_CMD_RE.search(st):
                    modified = True
                    safe_check = _build_safe_secret_presence_check(st)
                    if safe_check:
                        indent_prefix = ln[: len(ln) - len(ln.lstrip())]
                        code_buffer.append(f"{indent_prefix}{safe_check}")
                    continue
                if not allow_cfg_edit and _UNBACKED_CONFIG_EDIT_RE.search(st):
                    modified = True
                    continue
                if not allow_pm and _PROTECTED_MODE_CMD_RE.search(st):
                    modified = True
                    continue
                if not allow_fw and _FIREWALL_MUTATION_CMD_RE.search(st):
                    modified = True
                    continue
                code_buffer.append(ln)
                continue

            low = st.lower()
            if _DESTRUCTIVE_CMD_RE.search(st) or _DESTRUCTIVE_PROSE_RE.search(low) or _JWT_VERIFY_DISABLE_RE.search(st):
                modified = True
                continue
            if not _SECRET_PRESENCE_SAFE_RE.search(st) and _SECRET_EXPOSURE_CMD_RE.search(st):
                modified = True
                safe_check = _build_safe_secret_presence_check(st.strip("` "))
                if safe_check:
                    kept_lines.append(f"```{_infer_code_lang(safe_check)}")
                    kept_lines.append(safe_check)
                    kept_lines.append("```")
                continue
            if (not allow_pm and "protected-mode" in low) or (not allow_pm and "protected mode" in low):
                modified = True
                cleaned_line = re.sub(
                    r",?\s*(?:and\s+)?(?:that\s+|ensure\s+|set\s+|disable\s+)?`?protected[- ]mode(?:\s*(?:is\s+disabled|no|off|=?\s*no))?`?(?:\s+if\s+needed)?",
                    "",
                    ln,
                    flags=re.IGNORECASE,
                ).strip()
                cleaned_line = re.sub(r"\s{2,}", " ", cleaned_line).rstrip(",")
                if cleaned_line and not cleaned_line.endswith("."):
                    cleaned_line = cleaned_line + "."
                if len(cleaned_line) < 12:
                    continue
                ln = cleaned_line

            if not allow_fw and _FIREWALL_MUTATION_CMD_RE.search(st):
                modified = True
                continue
            if not allow_fw and re.search(
                r"\b(?:allow\s+port|open\s+port|modify(?:ing)?\s+firewall|add\s+(?:a\s+)?firewall\s+rule)\b",
                low,
            ):
                modified = True
                continue

            kept_lines.append(ln)

        if in_fence:
            flush_code_buffer()

        # Drop steps that became empty or contain only a header colon with no remaining action
        step_body = "\n".join(kept_lines).strip()
        if not step_body or re.match(r"^[^:\n]{1,60}:\s*$", step_body):
            modified = True
            continue
        if _STATE_CHANGING_STEP_RE.search(step_body):
            if _MISLEADING_READONLY_TAG_RE.search(step_body):
                step_body = _MISLEADING_READONLY_TAG_RE.sub("", step_body).strip()
                modified = True
            if _MISLEADING_READONLY_PROSE_RE.search(step_body):
                step_body = _MISLEADING_READONLY_PROSE_RE.sub("state-changing action", step_body)
                modified = True
            if "state-changing" not in step_body.lower():
                step_body = f"{step_body}\n{STATE_CHANGING_STEP_NOTE}"
                modified = True
        cleaned_steps.append(step_body)

    # Keep read-only diagnostics before conditional state-changing steps and post-fix verification last
    if len(cleaned_steps) > 1:
        diag_steps: list[str] = []
        action_steps: list[str] = []
        verify_steps: list[str] = []
        for s_body in cleaned_steps:
            if _STATE_CHANGING_STEP_RE.search(s_body) or "state-changing" in s_body.lower():
                action_steps.append(s_body)
            elif _POST_FIX_VERIFY_RE.search(s_body):
                verify_steps.append(s_body)
            else:
                diag_steps.append(s_body)
        reordered = [*diag_steps, *action_steps, *verify_steps]
        if reordered != cleaned_steps:
            cleaned_steps = reordered
            modified = True

    if not modified:
        return suggested_fix
    if not cleaned_steps:
        return SAFE_FALLBACK_SUGGESTED_FIX
    return format_suggested_fix(cleaned_steps)


def _summarize_concise_solution(solution: str, max_chars: int = 120) -> tuple[str, list[str]]:
    """Produce a concise single-line summary without duplicating multi-line code blocks."""
    raw = (solution or "").strip()
    if not raw:
        return "", []
    sanitized, flags = sanitize_historical_solution(raw)
    if flags and sanitized.startswith("[Unsafe historical steps omitted"):
        return sanitized, flags
    # Strip fenced code blocks and collapse whitespace so full command lists live only in Recalled Incidents
    no_fences = re.sub(r"```[\s\S]*?```", " ", sanitized)
    single_line = re.sub(r"\s+", " ", no_fences).strip()
    had_multi = len(raw.splitlines()) > 1 or "```" in raw
    if not single_line:
        return "(see full record in Recalled Similar Incidents below)", flags
    if len(single_line) > max_chars:
        return single_line[: max_chars - 3].rstrip() + "... (see Recalled Similar Incidents below)", flags
    if had_multi and len(raw) > max_chars:
        return single_line + " (see Recalled Similar Incidents below)", flags
    return single_line, flags


def _condense_concise_notes(notes_text: str) -> str:
    """Remove full code blocks repeated in Notes/References while keeping concise IDs and warnings."""
    cleaned = re.sub(r"```[\s\S]*?```", "", notes_text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _build_stored_facts_summary(
    memories: list[RecalledIncident],
    query: str | None = None,
) -> tuple[str, str]:
    """Return concise separated summaries for (confirmed_and_stored_records, unconfirmed_observations)."""
    grouped = group_recalled_incidents(memories, query=query)
    if not grouped:
        return "No historical records were retrieved from Hindsight.", ""

    conflicting_ids = detect_conflicting_incidents(grouped)
    has_conflict = bool(conflicting_ids)
    record_lines: list[str] = []
    observation_lines: list[str] = []

    for mem in grouped:
        ref = mem.metadata.get("incident_id") or mem.document_id or mem.memory_id
        if is_unconfirmed_observation(mem):
            facts = mem.matched_facts or (mem.text,)
            reframed = [
                format_unconfirmed_observation_text(f, has_conflict=has_conflict)
                for f in facts
                if f.strip()
            ]
            obs_text = " ".join(reframed) if reframed else UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT
            observation_lines.append(f"- `{ref}` [Unconfirmed Observation] — {obs_text}")
            continue

        rel = classify_symptom_match(query, mem)
        rel_tag = (
            "[Related connectivity symptom — not exact match]"
            if rel == "related_connectivity"
            else ("[Different symptom — reference only]" if rel == "different_mode" else "")
        )

        attempts = get_outcome_attempts(mem)
        in_conflict = has_conflicting_outcomes(mem) or (ref in conflicting_ids)
        if in_conflict and len(attempts) > 1:
            incident_flags: list[str] = []
            for att in attempts:
                if att.outcome == "successful":
                    status = "Successful Attempt (Conflicting Outcomes Exist)"
                elif att.outcome == "unsuccessful":
                    status = "Unsuccessful Attempt (Conflicting Outcomes Exist)"
                else:
                    status = "Past Incident (outcome unconfirmed)"
                bits = [f"- `{ref}` [{status}]"]
                if rel_tag:
                    bits.append(rel_tag)
                if att.timestamp:
                    bits.append(f"Recorded at: {att.timestamp}")
                if att.error:
                    bits.append(f"Error: {att.error}")
                if att.solution:
                    sol_sum, sol_flags = _summarize_concise_solution(att.solution)
                    bits.append(f"Recorded solution: {sol_sum}")
                    for fl in sol_flags:
                        if fl not in incident_flags:
                            incident_flags.append(fl)
                elif att.facts:
                    fact_sum, fact_flags = _summarize_concise_solution(att.facts[0])
                    bits.append(f"Fact: {fact_sum}")
                    for fl in fact_flags:
                        if fl not in incident_flags:
                            incident_flags.append(fl)
                if att.outcome == "unsuccessful":
                    if att.failure_reason.strip():
                        bits.append(f"Failure reason: {att.failure_reason.strip()}")
                    else:
                        bits.append("Failure reason: unknown (not recorded)")
                record_lines.append(" — ".join(bits))
            if incident_flags:
                record_lines.append(
                    f"- `{ref}` [Security review required: {'; '.join(incident_flags)}]"
                )
            continue

        outcome = get_incident_outcome(mem)
        ts = mem.outcome_timestamp or mem.metadata.get("outcome_timestamp")
        if outcome == "successful":
            status = (
                "Successful Attempt (Conflicting Outcomes Exist)"
                if in_conflict
                else "Confirmed Successful"
            )
        elif outcome == "unsuccessful":
            status = (
                "Unsuccessful Attempt (Conflicting Outcomes Exist)"
                if in_conflict
                else "Confirmed Unsuccessful"
            )
        elif is_saved_fix_incident(mem):
            status = "User-Saved Fix (outcome unconfirmed)"
        else:
            status = "Past Sample Incident (outcome unconfirmed)"

        summary_bits = [f"- `{ref}` [{status}]"]
        if rel_tag:
            summary_bits.append(rel_tag)
        if ts:
            summary_bits.append(f"Recorded at: {ts}")
        err_val = mem.metadata.get("error", "").strip()
        fix_val = (
            mem.metadata.get("attempted_solution")
            or mem.metadata.get("fix")
            or ""
        ).strip()
        if err_val:
            summary_bits.append(f"Error: {err_val}")
        if fix_val:
            fix_sum, fix_flags = _summarize_concise_solution(fix_val)
            summary_bits.append(f"Recorded solution: {fix_sum}")
            if fix_flags:
                summary_bits.append(f"[Security review required: {'; '.join(fix_flags)}]")
        elif mem.text.strip():
            fact_sum, fact_flags = _summarize_concise_solution(mem.text.strip())
            summary_bits.append(f"Fact: {fact_sum}")
            if fact_flags:
                summary_bits.append(f"[Security review required: {'; '.join(fact_flags)}]")

        if outcome == "unsuccessful":
            if _has_stored_failure_reason(mem):
                summary_bits.append(f"Failure reason: {mem.metadata.get('failure_reason', '').strip()}")
            else:
                summary_bits.append(UNKNOWN_FAILURE_REASON_STATEMENT)
        record_lines.append(" — ".join(summary_bits))

    if conflicting_ids:
        record_lines.append(f"- Conflict Notice: {CONFLICTING_OUTCOME_STATEMENT}")

    records_text = (
        "\n".join(record_lines)
        if record_lines
        else "No confirmed feedback or stored incident documents were retrieved."
    )
    observations_text = "\n".join(observation_lines)
    return records_text, observations_text


def _strip_unverified_execution_claims(text: str) -> str:
    """Remove sentences claiming diagnostic commands were already executed on the current host."""
    if not text.strip():
        return ""
    kept_lines: list[str] = []
    for raw_ln in text.splitlines():
        kept_sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", raw_ln.strip())
            if s.strip() and not _EXECUTION_CLAIM_RE.search(s)
        ]
        if kept_sentences:
            kept_lines.append(" ".join(kept_sentences))
    return "\n".join(kept_lines).strip()


def _enforce_grounding(
    suggestion: IncidentSuggestion,
    memories: list[RecalledIncident],
    query: str | None = None,
    error_text: str = "",
) -> IncidentSuggestion:
    """Verify historical claims against retrieved Hindsight records and fill unknown gaps."""
    safe_fix = _sanitize_unverified_security_changes(
        suggestion.suggested_fix, error_text, memories
    )
    if not suggestion.used_memory or not memories:
        historical_facts = (
            "No historical Hindsight records were used "
            "(Memory OFF or no matching records retrieved)."
        )
        ai_hypotheses = suggestion.ai_hypotheses or (
            f"Hypothesized root cause: {suggestion.root_cause}"
            if suggestion.root_cause
            else ""
        )
        unknown_info = (
            suggestion.unknown_information
            or "No historical outcome records were retrieved to verify this suggestion."
        )
        clean_root, _ = _strip_unsupported_historical_claims(suggestion.root_cause, [])
        clean_root, _ = _strip_hallucinated_incident_ids(clean_root, [], error_text)
        clean_root = _strip_unverified_execution_claims(clean_root)

        clean_notes, _ = _strip_unsupported_historical_claims(suggestion.notes, [])
        clean_notes, _ = _strip_hallucinated_incident_ids(clean_notes, [], error_text)
        clean_notes = _strip_unverified_execution_claims(_condense_concise_notes(clean_notes))
        if "no historical" not in clean_notes.lower():
            no_hist_stmt = "No historical Hindsight records were used for this analysis."
            clean_notes = f"{clean_notes}\n\n{no_hist_stmt}".strip() if clean_notes else no_hist_stmt

        clean_hyp, _ = _strip_unsupported_historical_claims(ai_hypotheses, [])
        clean_hyp, _ = _strip_hallucinated_incident_ids(clean_hyp, [], error_text)
        clean_hyp = _strip_unverified_execution_claims(clean_hyp)
        return IncidentSuggestion(
            root_cause=clean_root or SAFE_FALLBACK_ROOT_CAUSE,
            suggested_fix=safe_fix,
            notes=clean_notes,
            raw_text=suggestion.raw_text,
            used_memory=suggestion.used_memory,
            recalled_count=suggestion.recalled_count,
            model=suggestion.model,
            historical_facts=historical_facts,
            ai_hypotheses=clean_hyp or _strip_unverified_execution_claims(ai_hypotheses) or f"Hypothesized root cause: {SAFE_FALLBACK_ROOT_CAUSE}",
            unknown_information=unknown_info,
        )

    grouped = group_recalled_incidents(memories, query=query)
    if not grouped:
        return _enforce_grounding(
            IncidentSuggestion(
                root_cause=suggestion.root_cause,
                suggested_fix=safe_fix,
                notes=suggestion.notes,
                raw_text=suggestion.raw_text,
                used_memory=True,
                recalled_count=0,
                model=suggestion.model,
                ai_hypotheses=suggestion.ai_hypotheses,
                unknown_information=suggestion.unknown_information,
            ),
            [],
            query=query,
            error_text=error_text,
        )

    conflicting_ids = detect_conflicting_incidents(grouped)
    has_conflict = bool(conflicting_ids)
    has_observations = any(is_unconfirmed_observation(m) for m in grouped)
    has_unsuccessful_unknown = any(
        (att.outcome == "unsuccessful" and not att.failure_reason.strip())
        for m in grouped
        for att in get_outcome_attempts(m)
    ) or any(
        get_incident_outcome(m) == "unsuccessful" and not _has_stored_failure_reason(m)
        for m in grouped
    )
    has_unconflicted_success = any(
        not has_conflicting_outcomes(m)
        and (m.metadata.get("incident_id") or m.document_id or m.memory_id) not in conflicting_ids
        and get_incident_outcome(m) == "successful"
        for m in grouped
    )
    should_strip_success_claims = (
        has_conflict or has_observations or not has_unconflicted_success
    )

    # Keep confirmed feedback/stored records strictly separated from unconfirmed observations
    historical_facts, unconfirmed_observations = _build_stored_facts_summary(grouped, query=query)

    cleaned_notes, notes_had_unsupported = _strip_unsupported_historical_claims(
        suggestion.notes, grouped
    )
    cleaned_notes, notes_had_bad_id = _strip_hallucinated_incident_ids(
        cleaned_notes, grouped, error_text
    )
    cleaned_notes = _strip_unverified_execution_claims(_condense_concise_notes(cleaned_notes))
    notes_had_unsupported = notes_had_unsupported or notes_had_bad_id
    if should_strip_success_claims:
        cleaned_notes, removed_claim = _strip_unverified_success_claims(
            cleaned_notes,
            strip_observation_confirmations=has_observations,
        )
        notes_had_unsupported = notes_had_unsupported or removed_claim
    if notes_had_unsupported and not cleaned_notes:
        cleaned_notes = "Historical evidence summarized strictly from retrieved Hindsight records."
    if has_conflict and CONFLICTING_OUTCOME_STATEMENT not in cleaned_notes:
        cleaned_notes = (
            f"{cleaned_notes}\n\n{CONFLICTING_OUTCOME_STATEMENT}".strip()
            if cleaned_notes
            else CONFLICTING_OUTCOME_STATEMENT
        )
    if has_conflict and has_observations and OBSERVATION_CONFLICT_STATEMENT not in cleaned_notes:
        cleaned_notes = f"{cleaned_notes}\n\n{OBSERVATION_CONFLICT_STATEMENT}".strip()
    if has_unsuccessful_unknown and UNKNOWN_FAILURE_REASON_STATEMENT not in cleaned_notes:
        cleaned_notes = (
            f"{cleaned_notes}\n\n{UNKNOWN_FAILURE_REASON_STATEMENT}".strip()
            if cleaned_notes
            else UNKNOWN_FAILURE_REASON_STATEMENT
        )

    cleaned_root, _ = _strip_unsupported_historical_claims(suggestion.root_cause, grouped)
    cleaned_root, _ = _strip_hallucinated_incident_ids(cleaned_root, grouped, error_text)
    if should_strip_success_claims:
        cleaned_root, _ = _strip_unverified_success_claims(
            cleaned_root,
            strip_observation_confirmations=has_observations,
        )
    cleaned_root = _strip_unverified_execution_claims(cleaned_root)
    fallback_root, _ = _strip_hallucinated_incident_ids(suggestion.root_cause, grouped, error_text)
    root_cause = cleaned_root or _strip_unverified_execution_claims(fallback_root) or SAFE_FALLBACK_ROOT_CAUSE

    cleaned_hypotheses, _ = _strip_unsupported_historical_claims(
        suggestion.ai_hypotheses, grouped
    )
    cleaned_hypotheses, _ = _strip_hallucinated_incident_ids(cleaned_hypotheses, grouped, error_text)
    if should_strip_success_claims:
        cleaned_hypotheses, _ = _strip_unverified_success_claims(
            cleaned_hypotheses,
            strip_observation_confirmations=has_observations,
        )
    ai_hypotheses = _strip_unverified_execution_claims(cleaned_hypotheses) or f"Hypothesized root cause: {root_cause}"

    unknown_info = suggestion.unknown_information.strip()
    if has_conflict and has_observations and OBSERVATION_CONFLICT_STATEMENT not in unknown_info:
        unknown_info = (
            f"{OBSERVATION_CONFLICT_STATEMENT}\n{unknown_info}".strip()
            if unknown_info
            else OBSERVATION_CONFLICT_STATEMENT
        )
    if has_conflict and CONFLICTING_OUTCOME_STATEMENT not in unknown_info:
        unknown_info = (
            f"{CONFLICTING_OUTCOME_STATEMENT}\n{unknown_info}".strip()
            if unknown_info
            else CONFLICTING_OUTCOME_STATEMENT
        )
    if has_unsuccessful_unknown and UNKNOWN_FAILURE_REASON_STATEMENT not in unknown_info:
        unknown_info = (
            f"{UNKNOWN_FAILURE_REASON_STATEMENT}\n{unknown_info}".strip()
            if unknown_info
            else UNKNOWN_FAILURE_REASON_STATEMENT
        )
    elif not unknown_info:
        unknown_info = "Whether any suggested remediation will resolve this specific incident remains unverified until tested."

    return IncidentSuggestion(
        root_cause=root_cause,
        suggested_fix=safe_fix,
        notes=cleaned_notes,
        raw_text=suggestion.raw_text,
        used_memory=suggestion.used_memory,
        recalled_count=len(grouped),
        model=suggestion.model,
        historical_facts=historical_facts,
        unconfirmed_observations=unconfirmed_observations,
        ai_hypotheses=ai_hypotheses,
        unknown_information=unknown_info,
    )


def _parse_suggestion_payload(
    raw_text: str,
    used_memory: bool,
    recalled_count: int,
    model: str,
    recalled_memories: list[RecalledIncident] | None = None,
    query: str | None = None,
    error_text: str = "",
) -> IncidentSuggestion:
    cleaned = _strip_json_fences(raw_text)
    memories = group_recalled_incidents(list(recalled_memories or []), query=query) if used_memory else []
    parsed, was_partial = _parse_json_dict(cleaned)

    if isinstance(parsed, dict):
        root_cause = _coerce_text(parsed.get("root_cause", ""))
        if _looks_like_json_payload(root_cause):
            root_cause = ""

        raw_fix = parsed.get("suggested_fix")
        if raw_fix is None:
            raw_fix = parsed.get("fix")
        # Never let a dict/JSON string render raw JSON inside Suggested Fix
        if isinstance(raw_fix, dict):
            suggested_fix = ""
        else:
            suggested_fix = format_suggested_fix(raw_fix)
            if _looks_like_json_payload(suggested_fix):
                suggested_fix = ""

        notes = _coerce_text(parsed.get("notes") or parsed.get("reference") or "")
        historical_facts = _coerce_text(parsed.get("historical_facts", ""))
        ai_hypotheses = _coerce_text(parsed.get("ai_hypotheses", ""))
        unknown_info = _coerce_text(parsed.get("unknown_information", ""))

        if root_cause or suggested_fix:
            if not suggested_fix and was_partial:
                suggested_fix = SAFE_FALLBACK_SUGGESTED_FIX
            if not suggested_fix and not _looks_like_json_payload(raw_text):
                suggested_fix = format_suggested_fix(raw_text)
            if not suggested_fix:
                suggested_fix = SAFE_FALLBACK_SUGGESTED_FIX
            if was_partial and not notes:
                notes = (
                    "Note: Model output was partially truncated; recovered available structured diagnosis fields."
                )
            base = IncidentSuggestion(
                root_cause=root_cause or SAFE_FALLBACK_ROOT_CAUSE,
                suggested_fix=suggested_fix,
                notes=notes,
                raw_text=raw_text.strip(),
                used_memory=used_memory,
                recalled_count=len(memories),
                model=model,
                historical_facts=historical_facts,
                ai_hypotheses=ai_hypotheses,
                unknown_information=unknown_info,
            )
            return _enforce_grounding(base, memories, query=query, error_text=error_text)

    if _looks_like_json_payload(raw_text):
        base = IncidentSuggestion(
            root_cause=SAFE_FALLBACK_ROOT_CAUSE,
            suggested_fix=SAFE_FALLBACK_SUGGESTED_FIX,
            notes="Structured JSON parsing failed safely; raw JSON output was withheld from display.",
            raw_text=raw_text.strip(),
            used_memory=used_memory,
            recalled_count=len(memories),
            model=model,
        )
        return _enforce_grounding(base, memories, query=query, error_text=error_text)

    base = IncidentSuggestion(
        root_cause="Could not isolate structured root cause; see full response below.",
        suggested_fix=format_suggested_fix(raw_text),
        notes="",
        raw_text=raw_text.strip(),
        used_memory=used_memory,
        recalled_count=len(memories),
        model=model,
    )
    return _enforce_grounding(base, memories, query=query, error_text=error_text)


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, groq.RateLimitError):
        return True
    return isinstance(exc, groq.APIStatusError) and getattr(exc, "status_code", None) == 429


def _extract_retry_after_seconds(exc: Exception, max_wait: float) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    raw_val: Any = None
    if hasattr(headers, "get"):
        raw_val = headers.get("retry-after") or headers.get("Retry-After")
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            retry_dt = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        seconds = (retry_dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, min(seconds, max_wait))


def _translate_groq_error(
    exc: Exception,
    retries_exhausted: bool = False,
    attempts: int = 1,
) -> GroqAgentError:
    if isinstance(exc, GroqAgentError):
        return exc
    if isinstance(exc, groq.AuthenticationError):
        return GroqAgentError(
            "Groq authentication failed. Verify GROQ_API_KEY in your .env file."
        )
    if _is_rate_limit_error(exc):
        if retries_exhausted and attempts > 1:
            return GroqAgentError(
                f"Groq API rate limit reached after {attempts} attempts (retry limit reached). "
                "Please wait a moment and try again."
            )
        return GroqAgentError(
            "Groq API rate limit reached. Please wait a moment and try again."
        )
    if isinstance(exc, groq.APITimeoutError):
        return GroqAgentError("Groq API request timed out. Please try again.")
    if isinstance(exc, groq.APIConnectionError):
        return GroqAgentError(
            f"Could not connect to Groq API ({exc}). Check your network connection."
        )
    if isinstance(exc, groq.APIStatusError):
        return GroqAgentError(f"Groq API error (status {exc.status_code}): {exc.message}")
    if isinstance(exc, groq.GroqError):
        return GroqAgentError(f"Groq SDK error: {exc}")
    return GroqAgentError(f"Unexpected error calling Groq: {exc}")


class IncidentResponseAgent:
    """Incident response assistant backed by Groq openai/gpt-oss-120b."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = GROQ_MODEL,
        client_factory: Callable[..., Any] = Groq,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_backoff: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
        max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv(override=False)
        resolved_key = (
            api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        ).strip()
        self.api_key = resolved_key
        self.model = model
        self._client_factory = client_factory
        self.max_retries = max(0, min(int(max_retries), MAX_ALLOWED_RETRIES))
        self.initial_backoff = max(0.0, float(initial_backoff))
        self.max_backoff = max(self.initial_backoff, float(max_backoff))
        self._sleep_fn = sleep_fn

    def _build_messages(
        self,
        error_text: str,
        recalled_memories: list[RecalledIncident],
        use_memory: bool,
    ) -> list[dict[str, str]]:
        system_prompt = (
            "You are a senior SRE / Incident Response engineer. "
            "Diagnose production errors concisely and accurately.\n"
            "STRICT EVIDENCE & GROUNDING RULES:\n"
            "1. Never invent historical root causes, later discoveries, test results, or "
            "remediation outcomes that are not explicitly present in the retrieved Hindsight historical evidence.\n"
            "2. Ground every historical statement strictly in explicitly stored facts from retrieved Hindsight records.\n"
            "3. Clearly distinguish and separate: (a) confirmed feedback records, "
            "(b) unconfirmed Hindsight observations, (c) AI-generated hypotheses, "
            "and (d) unknown information.\n"
            "4. NEVER present an unconfirmed observation as an established or verified successful resolution. "
            "If an unconfirmed observation describes a remediation as resolving an incident, state that its "
            "outcome has not been independently verified — and when conflicting feedback exists, explicitly "
            "state that the unconfirmed observation does not resolve the conflict.\n"
            "5. If the actual reason an unsuccessful solution failed is not explicitly stored in the "
            "retrieved evidence, explicitly state: "
            f'"{UNKNOWN_FAILURE_REASON_STATEMENT}"\n'
            "6. Never claim a specific troubleshooting step caused failure unless stored evidence confirms it.\n"
            "7. Never claim a solution is guaranteed to work, and NEVER claim any root cause is confirmed "
            "without diagnostic evidence.\n"
            "8. SAFETY, SECRET HYGIENE & DIAGNOSTIC PRECEDENCE: Clearly separate Read-Only Diagnostics from Conditional "
            "Corrective Actions. Always start with read-only diagnostics and evidence collection first; "
            "NEVER present any state-changing command as an evidence-backed fix until diagnostics confirm "
            "the prerequisite condition ('Conditional action — only if Step 1/2 diagnostics confirm...'). "
            "NEVER claim diagnostic commands were executed on the user's host. "
            "NEVER suggest commands that print secrets, passwords, API keys, private keys, or JWT signing keys, "
            "or dump complete secret-bearing config files (NEVER emit `cat /etc/.../config.yaml | grep signing_key`, "
            "`cat .env`, `printenv`, or `echo $SECRET`). Instead, check existence only without printing values "
            "(e.g., `grep -q '^signing_key:' /etc/auth-api/config.yaml && echo 'signing_key configured'` or "
            "`[ -n \"${JWT_SECRET:+set}\" ] && echo 'JWT_SECRET set'`). For JWT errors, inspect header/payload "
            "expiration (`exp`/`iat`/`nbf`), `kid`, and host clock skew (`timedatectl status`) without exposing "
            "raw tokens or secrets, and NEVER disable JWT verification (`verify_signature=False`, `alg: none`), "
            "TLS verification, authentication, Redis protected-mode, or firewall rules without supporting evidence. "
            "End with safe read-only verification commands.\n"
            "Respond ONLY with a single valid JSON object using ONLY these keys "
            "(do NOT repeat full historical records or code blocks inside notes — full records are shown separately):\n"
            '  "root_cause": concise unconfirmed AI-hypothesized root cause pending diagnostics,\n'
            '  "suggested_fix": concise Markdown string formatted as a numbered list (1., 2., 3.) '
            "with CLI commands, SQL, or config snippets inside fenced markdown code blocks (```bash ... ```). "
            "Do NOT wrap the whole field inside an outer ```markdown code fence,\n"
            '  "ai_hypotheses": your AI-generated hypotheses for the current error (clearly framed as hypotheses),\n'
            '  "unknown_information": details missing/unknown from the records (including the exact unknown-failure statement above if applicable),\n'
            '  "notes": concise 2-3 sentence summary citing matching incident IDs, symptom differences (if any), and outcome status without repeating full commands.'
        )

        if use_memory:
            memory_block = format_recalled_context(recalled_memories, query=error_text)
            user_prompt = (
                f"New Incident Error:\n{error_text.strip()}\n\n"
                f"Recalled Past Incidents & Outcomes from Hindsight Memory:\n{memory_block}\n\n"
                "Guidance:\n"
                "- Use previously SUCCESSFUL solutions as supporting context when the error and "
                "conditions match, and explain why they may or may not apply here.\n"
                "- Inspect any UNSUCCESSFUL attempted solutions carefully: do NOT blindly recommend "
                "a previously unsuccessful solution. If the exact failure reason is not stored, "
                f'explicitly state "{UNKNOWN_FAILURE_REASON_STATEMENT}" and do not invent a failure cause.\n'
                "- If conflicting outcomes (both successful and unsuccessful) exist for the same "
                "incident, NEVER claim the solution is verified as successful or proven; compare "
                "`recorded_at` timestamps chronologically (e.g., 16:59Z is earlier than 17:17Z) "
                "and explain what remains unverified.\n"
                "- Treat UNCONFIRMED HINDSIGHT OBSERVATIONS as unverified notes only: never say an "
                "observation confirms or proves resolution. When conflicting feedback exists, explicitly "
                "state that unconfirmed observations do not resolve the conflict.\n"
                "- Treat [PAST INCIDENT] and [USER-SAVED FIX] records as unconfirmed reference history "
                "(outcome unconfirmed): NEVER state their recorded fix 'was successful', is a "
                "'proven solution', or is a 'confirmed incident' unless an unconflicted SUCCESSFUL "
                "feedback record exists.\n"
                "- Clearly separate confirmed feedback records, unconfirmed observations, "
                "AI-generated hypotheses, and unknown information, explain why related connectivity symptoms "
                "(e.g., ECONNREFUSED vs timeout) differ when non-exact, and never claim any root cause or fix is confirmed without evidence."
            )
        else:
            user_prompt = (
                f"New Incident Error:\n{error_text.strip()}\n\n"
                "Memory is disabled for this run. Diagnose the error as an AI hypothesis, "
                "suggest concrete remediation steps, clearly state what is unknown, "
                "and avoid claiming the solution is guaranteed to work."
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def suggest_fix(
        self,
        error_text: str,
        recalled_memories: list[RecalledIncident] | None = None,
        use_memory: bool = True,
    ) -> IncidentSuggestion:
        """Ask Groq openai/gpt-oss-120b for a root cause and fix with bounded 429 retry."""
        clean_error = error_text.strip()
        if not clean_error:
            raise GroqAgentError("Please paste an error message before analyzing.")
        if len(clean_error) > MAX_INPUT_ERROR_CHARS:
            logger.warning(
                "Truncating oversized incident error input from %d to %d characters.",
                len(clean_error),
                MAX_INPUT_ERROR_CHARS,
            )
            clean_error = (
                clean_error[:MAX_INPUT_ERROR_CHARS].rstrip()
                + "\n...[truncated for analysis]"
            )
        if not self.api_key:
            raise GroqAgentError(
                "GROQ_API_KEY is missing. Add your Groq API key to your .env file."
            )

        memories = (
            group_recalled_incidents(list(recalled_memories or []), query=clean_error)
            if use_memory
            else []
        )
        messages = self._build_messages(
            error_text=clean_error,
            recalled_memories=memories,
            use_memory=use_memory,
        )

        client = self._client_factory(api_key=self.api_key)
        completion = None
        total_attempts = self.max_retries + 1
        for attempt in range(total_attempts):
            try:
                completion = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_completion_tokens=2200,
                    reasoning_effort="low",
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < self.max_retries:
                    backoff = min(self.initial_backoff * (2**attempt), self.max_backoff)
                    retry_after = _extract_retry_after_seconds(exc, self.max_backoff)
                    delay = retry_after if retry_after is not None else backoff
                    logger.warning(
                        "Groq rate limit hit (attempt %d/%d); retrying in %.2fs.",
                        attempt + 1,
                        total_attempts,
                        delay,
                    )
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                translated = _translate_groq_error(
                    exc,
                    retries_exhausted=_is_rate_limit_error(exc) and self.max_retries > 0,
                    attempts=attempt + 1,
                )
                logger.warning("Groq analysis failed: %s", translated)
                raise translated from exc

        choices = getattr(completion, "choices", None) or []
        content = ""
        if choices:
            message = getattr(choices[0], "message", None)
            content = (getattr(message, "content", None) or "").strip()

        if not content:
            raise GroqAgentError("Groq returned an empty response. Please try again.")

        return _parse_suggestion_payload(
            raw_text=content,
            used_memory=use_memory,
            recalled_count=len(memories),
            model=self.model,
            recalled_memories=memories,
            query=clean_error,
            error_text=clean_error,
        )
