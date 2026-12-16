from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

import groq
from dotenv import load_dotenv
from groq import Groq

from hindsight_store import RecalledIncident, group_recalled_incidents, is_saved_fix_incident

GROQ_MODEL = "openai/gpt-oss-120b"

_CLI_PREFIX_RE = re.compile(
    r"^(?:\$\s+|(?:sudo|docker|kubectl|helm|terraform|systemctl|service|certbot|"
    r"nginx|curl|psql|redis-cli|pip|python|py|uv|git|aws|gcloud|az|uvicorn|"
    r"gunicorn|celery|npm|npx|export|set)\b)",
    flags=re.IGNORECASE,
)
_SQL_PREFIX_RE = re.compile(
    r"^(?:SELECT|ALTER|CREATE|UPDATE|DELETE|INSERT|EXPLAIN|SHOW)\b",
    flags=re.IGNORECASE,
)
_STEP_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")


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


def format_recalled_context(memories: list[RecalledIncident]) -> str:
    """Format grouped Hindsight recall results into clean, non-repetitive prompt context."""
    grouped = group_recalled_incidents(memories)
    if not grouped:
        return "No similar past incidents were found in Hindsight memory."

    lines: list[str] = []
    for idx, mem in enumerate(grouped, start=1):
        incident_id = mem.metadata.get("incident_id") or mem.document_id or f"memory-{idx}"
        kind = "SAVED FIX" if is_saved_fix_incident(mem) else "PAST INCIDENT"
        header = f"[{idx}] [{kind}] (ref={incident_id})"

        parts = [header]
        if mem.metadata.get("error"):
            parts.append(f"Error: {mem.metadata['error']}")
        if mem.metadata.get("root_cause"):
            parts.append(f"Root Cause: {mem.metadata['root_cause']}")
        if mem.metadata.get("fix"):
            parts.append(f"Fix: {mem.metadata['fix']}")
        if not mem.metadata.get("fix"):
            if mem.chunk_text:
                parts.append(mem.chunk_text.strip())
            else:
                facts = mem.matched_facts or (mem.text,)
                parts.append("Facts: " + " | ".join(facts))
        lines.append("\n".join(parts))
    return "\n\n".join(lines)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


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


def _infer_code_lang(snippet: str) -> str:
    s = snippet.strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        return "json"
    if _SQL_PREFIX_RE.match(s):
        return "sql"
    if _CLI_PREFIX_RE.match(s):
        return "bash"
    return "bash"


def _split_numbered_steps(text: str) -> list[str]:
    """Split a markdown/plain string into step blocks without breaking fenced code blocks."""
    lines = text.splitlines()
    steps: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue
        if not in_fence and _STEP_PREFIX_RE.match(line):
            if current:
                joined = "\n".join(current).strip()
                if joined:
                    steps.append(joined)
            current = [_STEP_PREFIX_RE.sub("", line, count=1).strip()]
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
    """Format one step into prose lines and fenced code blocks for commands."""
    raw_lines = [ln.rstrip() for ln in step_text.splitlines()]
    # Expand trailing ": `command`" into prose line + standalone command line
    expanded: list[str] = []
    for ln in raw_lines:
        trailing_cmd = re.match(r"^(.*?:\s*)`([^`]+)`\s*$", ln.strip())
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

    for ln in expanded:
        stripped = ln.strip()
        if stripped.startswith("```"):
            flush_pending()
            if not in_fence:
                fence_indent = ln[: len(ln) - len(ln.lstrip())]
                if output and output[-1] != "":
                    output.append("")
            else:
                fence_indent = ""
            output.append(stripped)
            in_fence = not in_fence
            continue

        if in_fence:
            if fence_indent and ln.startswith(fence_indent):
                output.append(ln[len(fence_indent) :])
            else:
                output.append(ln)
            continue

        standalone_bt = re.match(r"^`([^`]+)`$", stripped)
        if standalone_bt and (" " in standalone_bt.group(1) or "=" in standalone_bt.group(1) or "/" in standalone_bt.group(1)):
            pending_code.append(standalone_bt.group(1).strip())
            continue

        is_cmd_line = bool(
            stripped
            and (
                _CLI_PREFIX_RE.match(stripped)
                or _SQL_PREFIX_RE.match(stripped)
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


def _parse_suggestion_payload(
    raw_text: str,
    used_memory: bool,
    recalled_count: int,
    model: str,
) -> IncidentSuggestion:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            root_cause = _coerce_text(parsed.get("root_cause", ""))
            raw_fix = parsed.get("suggested_fix")
            if raw_fix is None:
                raw_fix = parsed.get("fix")
            suggested_fix = format_suggested_fix(raw_fix)
            notes = _coerce_text(parsed.get("notes") or parsed.get("reference") or "")
            if root_cause or suggested_fix:
                return IncidentSuggestion(
                    root_cause=root_cause or "See suggested fix details.",
                    suggested_fix=suggested_fix or format_suggested_fix(raw_text),
                    notes=notes,
                    raw_text=raw_text.strip(),
                    used_memory=used_memory,
                    recalled_count=recalled_count,
                    model=model,
                )
    except json.JSONDecodeError:
        pass

    return IncidentSuggestion(
        root_cause="Could not isolate structured root cause; see full response below.",
        suggested_fix=format_suggested_fix(raw_text),
        notes="",
        raw_text=raw_text.strip(),
        used_memory=used_memory,
        recalled_count=recalled_count,
        model=model,
    )


def _translate_groq_error(exc: Exception) -> GroqAgentError:
    if isinstance(exc, GroqAgentError):
        return exc
    if isinstance(exc, groq.AuthenticationError):
        return GroqAgentError(
            "Groq authentication failed. Verify GROQ_API_KEY in your .env file."
        )
    if isinstance(exc, groq.RateLimitError):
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
    ) -> None:
        load_dotenv(override=False)
        resolved_key = (
            api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        ).strip()
        self.api_key = resolved_key
        self.model = model
        self._client_factory = client_factory

    def _build_messages(
        self,
        error_text: str,
        recalled_memories: list[RecalledIncident],
        use_memory: bool,
    ) -> list[dict[str, str]]:
        system_prompt = (
            "You are a senior SRE / Incident Response engineer. "
            "Diagnose production errors concisely and accurately.\n"
            "Respond ONLY with a valid JSON object using exactly these keys:\n"
            '  "root_cause": concise string explaining the likely root cause,\n'
            '  "suggested_fix": Markdown string formatted as a numbered list (1., 2., 3.) '
            "with CLI commands, SQL, or config snippets inside fenced markdown code blocks "
            "(```bash ... ```),\n"
            '  "notes": brief string citing matching past incident IDs if used, or caveats.'
        )

        if use_memory:
            memory_block = format_recalled_context(recalled_memories)
            user_prompt = (
                f"New Incident Error:\n{error_text.strip()}\n\n"
                f"Recalled Past Incidents from Hindsight Memory:\n{memory_block}\n\n"
                "Use relevant past incidents to guide your diagnosis and remediation, "
                "noting which incident IDs matched when applicable."
            )
        else:
            user_prompt = (
                f"New Incident Error:\n{error_text.strip()}\n\n"
                "Memory is disabled for this run. Diagnose the error and suggest a concrete fix."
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
        """Ask Groq openai/gpt-oss-120b for a root cause and fix."""
        clean_error = error_text.strip()
        if not clean_error:
            raise GroqAgentError("Please paste an error message before analyzing.")
        if not self.api_key:
            raise GroqAgentError(
                "GROQ_API_KEY is missing. Add your Groq API key to your .env file."
            )

        memories = list(recalled_memories or []) if use_memory else []
        messages = self._build_messages(
            error_text=clean_error,
            recalled_memories=memories,
            use_memory=use_memory,
        )

        try:
            client = self._client_factory(api_key=self.api_key)
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_completion_tokens=1500,
                reasoning_effort="low",
            )
        except Exception as exc:
            raise _translate_groq_error(exc) from exc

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
        )
