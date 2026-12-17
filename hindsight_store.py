from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import aiohttp
from dotenv import load_dotenv
import functools
from concurrent.futures import ThreadPoolExecutor

from hindsight_client import Hindsight
from hindsight_client_api import exceptions as hindsight_exceptions

logger = logging.getLogger(__name__)

DEFAULT_HINDSIGHT_BASE_URL = "https://api.hindsight.vectorize.io"
DEFAULT_HINDSIGHT_BANK_ID = "incident-response-bank"
RETAIN_MISSION = (
    "Extract and preserve technical incident details: exact error signatures, "
    "status codes, affected services or libraries, root causes, concrete "
    "remediation steps or commands, and whether an attempted solution was "
    "successful or unsuccessful."
)
VALID_OUTCOMES = frozenset({"successful", "unsuccessful"})

# Calibrated from Hindsight Cloud recall distributions:
# rank-normalized final_score can reach 1.0 even for unrelated queries,
# so relevance filtering uses semantic, keyword (BM25), and reranker scores.
MIN_SEMANTIC_SCORE = 0.72
COMBINED_SEMANTIC_FLOOR = 0.62
COMBINED_KEYWORD_FLOOR = 2.8
STRONG_KEYWORD_FLOOR = 8.0
STRONG_KEYWORD_SEMANTIC_FLOOR = 0.50
MIN_RERANKER_SCORE = 0.50
MIN_RERANKER_SEMANTIC_FLOOR = 0.50


class HindsightStoreError(Exception):
    """Raised when Hindsight configuration, network, or API calls fail."""


class DuplicateFeedbackError(HindsightStoreError):
    """Raised when identical resolution feedback has already been submitted."""


@dataclass(frozen=True)
class IncidentRecord:
    """Structured incident record loaded from JSON or saved by the user."""

    id: str
    error: str
    root_cause: str
    fix: str


@dataclass(frozen=True)
class OutcomeAttempt:
    """One recorded resolution attempt (feedback, fix, or historical record) inside an incident."""

    document_id: str | None = None
    outcome: str | None = None
    timestamp: str | None = None
    error: str = ""
    root_cause: str = ""
    solution: str = ""
    failure_reason: str = ""
    supporting_context: str = ""
    facts: tuple[str, ...] = ()
    is_saved_fix: bool = False


@dataclass(frozen=True)
class RecalledIncident:
    """A relevant past incident (or grouped set of facts) recalled from Hindsight."""

    memory_id: str
    text: str
    fact_type: str
    context: str | None = None
    document_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    chunk_text: str | None = None
    matched_facts: tuple[str, ...] = ()
    is_saved_fix: bool = False
    outcome: str | None = None
    outcome_timestamp: str | None = None
    semantic_score: float | None = None
    keyword_score: float | None = None
    final_score: float | None = None
    reranker_score: float | None = None
    outcome_history: tuple[OutcomeAttempt, ...] = ()


@dataclass(frozen=True)
class FeedbackRecord:
    """Result returned when resolution feedback is saved to Hindsight."""

    document_id: str
    incident_id: str
    outcome: str
    timestamp: str


def generate_incident_id(error_text: str) -> str:
    """Create a deterministic, readable incident ID from an error message."""
    digest = hashlib.sha256(error_text.strip().encode("utf-8")).hexdigest()[:8].upper()
    return f"INC-{digest}"


def get_incident_outcome(item: RecalledIncident) -> str | None:
    """Extract normalized resolution outcome ('successful' | 'unsuccessful' | None).

    Returns None when conflicting outcomes exist so conflicting incidents are never
    treated as verified successful or unambiguously unsuccessful.
    """
    if has_conflicting_outcomes(item):
        return None
    raw = (item.outcome or item.metadata.get("outcome") or "").strip().lower()
    if raw in VALID_OUTCOMES:
        return raw
    ctx = (item.context or "").strip().lower()
    if ctx == "resolution_feedback_successful":
        return "successful"
    if ctx == "resolution_feedback_unsuccessful":
        return "unsuccessful"
    return None


def get_outcome_attempts(item: RecalledIncident) -> tuple[OutcomeAttempt, ...]:
    """Return all recorded outcome attempts preserved on a recalled incident."""
    if item.outcome_history:
        return item.outcome_history
    outcome = (item.outcome or item.metadata.get("outcome") or "").strip().lower()
    if outcome not in VALID_OUTCOMES:
        ctx = (item.context or "").strip().lower()
        if ctx == "resolution_feedback_successful":
            outcome = "successful"
        elif ctx == "resolution_feedback_unsuccessful":
            outcome = "unsuccessful"
        else:
            outcome = ""
    if outcome not in VALID_OUTCOMES:
        return ()
    return (
        OutcomeAttempt(
            document_id=item.document_id,
            outcome=outcome,
            timestamp=item.outcome_timestamp or item.metadata.get("outcome_timestamp"),
            error=item.metadata.get("error", "").strip(),
            root_cause=item.metadata.get("root_cause", "").strip(),
            solution=(
                item.metadata.get("attempted_solution")
                or item.metadata.get("fix")
                or ""
            ).strip(),
            failure_reason=item.metadata.get("failure_reason", "").strip(),
            supporting_context=item.metadata.get("supporting_context", "").strip(),
            facts=item.matched_facts or ((item.text,) if item.text else ()),
            is_saved_fix=False,
        ),
    )


def has_conflicting_outcomes(item: RecalledIncident) -> bool:
    """Return True if an incident carries both successful and unsuccessful attempts."""
    if (item.outcome or "").strip().lower() == "conflicting":
        return True
    outcomes = {a.outcome for a in item.outcome_history if a.outcome in VALID_OUTCOMES}
    return len(outcomes) > 1


def is_saved_fix_incident(item: RecalledIncident) -> bool:
    """Return True if a recalled memory came from a user-saved resolved fix."""
    if has_conflicting_outcomes(item) or get_incident_outcome(item) is not None:
        return False
    if item.is_saved_fix:
        return True
    if (item.context or "").strip() == "resolved_incident":
        return True
    if item.metadata.get("source") == "user_resolved":
        return True
    doc_id = (item.document_id or "").strip()
    inc_id = item.metadata.get("incident_id", "").strip()
    return doc_id.startswith("resolved-") or inc_id.startswith("resolved-")


def _incident_group_key(item: RecalledIncident) -> str:
    # Deduplicate by incident_id first so conflicting attempts on the same
    # incident never appear twice as separate incident cards, while preserving
    # each attempt in outcome_history.
    inc_id = item.metadata.get("incident_id", "").strip()
    if inc_id:
        return f"inc:{inc_id}"
    doc_id = (item.document_id or "").strip()
    if doc_id:
        return f"doc:{doc_id}"
    chunk = (item.chunk_text or "").strip()
    if chunk:
        return f"chunk:{hashlib.sha256(chunk.encode('utf-8')).hexdigest()[:12]}"
    return f"mem:{item.memory_id}"


_MENTIONED_INCIDENT_RE = re.compile(r"\b(INC-[A-Z0-9-]+)\b")


def is_redundant_observation(
    item: RecalledIncident,
    covered_incident_ids: set[str],
) -> bool:
    """Return True if a bare observation duplicates an incident already backed by a full document."""
    if item.fact_type != "observation" or item.document_id or item.metadata:
        return False
    mentioned = set(_MENTIONED_INCIDENT_RE.findall(item.text or ""))
    return bool(mentioned and mentioned.intersection(covered_incident_ids))


def detect_conflicting_incidents(items: list[RecalledIncident]) -> set[str]:
    """Return incident IDs with conflicting (both successful and unsuccessful) outcomes."""
    outcomes_by_inc: dict[str, set[str]] = {}
    outcomes_by_err_fix: dict[tuple[str, str], set[str]] = {}
    conflicting: set[str] = set()

    for item in items:
        inc_id = item.metadata.get("incident_id", "").strip()
        if has_conflicting_outcomes(item) and inc_id:
            conflicting.add(inc_id)

        attempts = get_outcome_attempts(item)
        if attempts:
            for att in attempts:
                if att.outcome not in VALID_OUTCOMES:
                    continue
                if inc_id:
                    outcomes_by_inc.setdefault(inc_id, set()).add(att.outcome)
                err = (att.error or item.metadata.get("error", "")).strip().lower()
                sol = att.solution.strip().lower()
                if err and sol:
                    outcomes_by_err_fix.setdefault((err, sol), set()).add(att.outcome)
            continue

        outcome = get_incident_outcome(item)
        if outcome not in VALID_OUTCOMES:
            continue
        if inc_id:
            outcomes_by_inc.setdefault(inc_id, set()).add(outcome)
        err = item.metadata.get("error", "").strip().lower()
        sol = (
            item.metadata.get("attempted_solution")
            or item.metadata.get("fix")
            or ""
        ).strip().lower()
        if err and sol:
            outcomes_by_err_fix.setdefault((err, sol), set()).add(outcome)

    for inc_id, outs in outcomes_by_inc.items():
        if len(outs) > 1:
            conflicting.add(inc_id)

    conflicting_pairs = {
        pair for pair, outs in outcomes_by_err_fix.items() if len(outs) > 1
    }
    for item in items:
        err = item.metadata.get("error", "").strip().lower()
        sol = (
            item.metadata.get("attempted_solution")
            or item.metadata.get("fix")
            or ""
        ).strip().lower()
        inc_id = item.metadata.get("incident_id", "").strip()
        if err and sol and (err, sol) in conflicting_pairs and inc_id:
            conflicting.add(inc_id)
    return conflicting


_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_GENERIC_QUERY_TERMS = frozenset(
    {
        "an",
        "and",
        "app",
        "application",
        "are",
        "at",
        "be",
        "been",
        "before",
        "by",
        "check",
        "client",
        "connect",
        "connecting",
        "connection",
        "could",
        "data",
        "due",
        "during",
        "error",
        "errors",
        "failed",
        "failing",
        "failure",
        "failures",
        "for",
        "from",
        "host",
        "in",
        "incident",
        "incidents",
        "into",
        "is",
        "issue",
        "issues",
        "local",
        "node",
        "not",
        "occurred",
        "of",
        "on",
        "or",
        "out",
        "problem",
        "request",
        "requests",
        "response",
        "server",
        "service",
        "status",
        "still",
        "system",
        "that",
        "the",
        "this",
        "timed",
        "timeout",
        "timeouts",
        "to",
        "unable",
        "user",
        "users",
        "using",
        "was",
        "were",
        "when",
        "while",
        "with",
    }
)

_FAILURE_MODE_TAXONOMY: dict[str, frozenset[str]] = {
    "connectivity_refused": frozenset({"econnrefused", "refused"}),
    "connectivity_timeout": frozenset({"timeout", "timeouts", "timed", "deadline", "handshake", "unreachable", "socket", "reset"}),
    "auth": frozenset({"401", "403", "unauthorized", "forbidden", "authentication", "password", "token", "jwt", "oauth", "pg_hba", "accessdenied", "immature", "signature", "webhook"}),
    "cors_policy": frozenset({"cors", "preflight"}),
    "dns": frozenset({"dns", "coredns", "gaierror", "resolution", "nxdomain", "ndots"}),
    "ssl_tls": frozenset({"ssl", "tls", "certificate", "cert", "x509", "acme", "certbot"}),
    "pool_exhaustion": frozenset({"queuepool", "overflow", "pgbouncer", "pool"}),
    "memory_oom": frozenset({"oom", "outofmemory", "outofmemoryerror", "maxmemory", "heap", "memory", "noeviction", "eviction", "oomkilled", "137"}),
    "disk_space": frozenset({"space", "disk", "volume", "overlay2", "capacity"}),
    "http_proxy_502": frozenset({"502", "gateway", "nginx", "gunicorn", "upstream"}),
    "event_loop_async": frozenset({"uvicorn", "healthz", "coroutine", "awaited", "loop"}),
    "broker_heartbeat": frozenset({"rabbitmq", "kombu", "heartbeat", "heartbeats", "amqp"}),
}

_CONNECTIVITY_MODES = frozenset({"connectivity_refused", "connectivity_timeout"})

_TECH_STACK_TAXONOMY: dict[str, frozenset[str]] = {
    "redis": frozenset({"redis", "6379", "maxmemory", "allkeys", "volatile", "noeviction"}),
    "postgresql": frozenset({"postgres", "postgresql", "psql", "sqlalchemy", "queuepool", "pgbouncer", "pg_hba", "5432", "pg_stat_activity"}),
    "nginx": frozenset({"nginx", "gunicorn"}),
    "uvicorn": frozenset({"uvicorn", "fastapi", "starlette", "asgi"}),
    "rabbitmq": frozenset({"rabbitmq", "amqp", "kombu", "pika", "5672"}),
    "kubernetes": frozenset({"kubernetes", "k8s", "kubectl", "coredns", "kube", "crashloopbackoff", "oomkilled", "pod", "pods"}),
    "jvm": frozenset({"java", "jvm", "outofmemoryerror", "xmx"}),
    "celery": frozenset({"celery"}),
    "payment_service": frozenset({"paymentservice", "payment", "payments", "checkout", "px77", "stripe"}),
    "docker": frozenset({"docker", "overlay2", "dockerfile"}),
}

_NAMED_SERVICE_RE = re.compile(
    r"\b[A-Z][a-z0-9]+(?:Service|Gateway|Broker|Controller|Manager|Dashboard|Portal|Engine)\b"
)


def _extract_tech_stacks(text: str) -> set[str]:
    words = _extract_mode_tokens(text)
    stacks: set[str] = set()
    for stack, keywords in _TECH_STACK_TAXONOMY.items():
        if words & keywords:
            stacks.add(stack)
    for svc in _NAMED_SERVICE_RE.findall(text or ""):
        stacks.add(f"svc:{svc.lower()}")
    return stacks


def _has_disjoint_tech_stack(query: str, item: RecalledIncident) -> bool:
    """Return True when query and candidate explicitly reference mutually exclusive tech stacks."""
    q_stacks = _extract_tech_stacks(query)
    if not q_stacks:
        return False
    doc_sig = " ".join(
        [
            item.metadata.get("error", ""),
            item.metadata.get("root_cause", ""),
            item.metadata.get("fix", ""),
            item.metadata.get("attempted_solution", ""),
            item.text or "",
            item.chunk_text or "",
            " ".join(item.matched_facts),
            " ".join(item.entities),
        ]
    )
    d_stacks = _extract_tech_stacks(doc_sig)
    if not d_stacks:
        return False
    return not bool(q_stacks & d_stacks)


def _extract_mode_tokens(text: str) -> set[str]:
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text or "")
    raw_tokens = set(_TOKEN_RE.findall(expanded.lower()))
    # Include snake_case tokens too (e.g. pg_hba, max_memory)
    for tok in re.findall(r"[a-z0-9_]{2,}", (text or "").lower()):
        raw_tokens.add(tok)
    return raw_tokens


def _extract_failure_modes(text: str) -> set[str]:
    words = _extract_mode_tokens(text)
    modes: set[str] = set()
    for mode, keywords in _FAILURE_MODE_TAXONOMY.items():
        if words & keywords:
            modes.add(mode)
    return modes


def _has_disjoint_failure_mode(query: str, item: RecalledIncident) -> bool:
    """Return True when query and low/mid-score candidate belong to clearly disjoint failure modes."""
    q_modes = _extract_failure_modes(query)
    if not q_modes:
        return False
    doc_sig = " ".join(
        [
            item.metadata.get("error", ""),
            item.metadata.get("root_cause", ""),
            item.text or "",
        ]
    )
    d_modes = _extract_failure_modes(doc_sig)
    if not d_modes:
        return False
    if q_modes & d_modes:
        return False
    # Connection refused and connection timeout are compatible connectivity sub-modes
    if (q_modes & _CONNECTIVITY_MODES) and (d_modes & _CONNECTIVITY_MODES):
        return False
    return True


def classify_symptom_match(
    query: str | None,
    item: RecalledIncident,
) -> str:
    """Classify symptom alignment between query and recalled incident: exact, related_connectivity, different_mode, or general."""
    if not query:
        return "general"
    q_modes = _extract_failure_modes(query)
    if not q_modes:
        return "general"

    doc_err_and_text = " ".join(
        [
            item.metadata.get("error", ""),
            item.metadata.get("root_cause", ""),
            item.text or "",
        ]
    )
    d_modes = _extract_failure_modes(doc_err_and_text)
    if not d_modes:
        return "general"
    if q_modes & d_modes:
        return "exact"
    if (q_modes & _CONNECTIVITY_MODES) and (d_modes & _CONNECTIVITY_MODES):
        return "related_connectivity"
    return "different_mode"


def describe_symptom_match(
    query: str | None,
    item: RecalledIncident,
) -> str:
    """Explain clearly why a non-exact historical match is still relevant or differs in symptom."""
    rel = classify_symptom_match(query, item)
    if rel == "related_connectivity":
        q_modes = _extract_failure_modes(query or "")
        doc_err_and_text = " ".join(
            [
                item.metadata.get("error", ""),
                item.metadata.get("root_cause", ""),
                item.text or "",
            ]
        )
        d_modes = _extract_failure_modes(doc_err_and_text)
        if "connectivity_timeout" in q_modes and "connectivity_refused" in d_modes:
            return (
                "Related connectivity symptom (not an exact match): historical record is for connection refused "
                "(ECONNREFUSED), whereas the current error is a connection timeout (packets timing out, "
                "network latency/drop, or hung daemon rather than an active port rejection)."
            )
        if "connectivity_refused" in q_modes and "connectivity_timeout" in d_modes:
            return (
                "Related connectivity symptom (not an exact match): historical record is for a connection timeout, "
                "whereas the current error is connection refused (ECONNREFUSED — target port actively rejected the socket)."
            )
        return "Related connectivity symptom (not an exact match)."
    if rel == "different_mode":
        return "Same service domain, different failure symptom (not an exact match): lower relevance reference only."
    return ""


def _mode_alignment_adjustment(query: str | None, item: RecalledIncident) -> float:
    """Adjust ranking score: boost exact symptoms and penalize related/different symptoms."""
    rel = classify_symptom_match(query, item)
    if rel == "exact":
        return 0.08
    if rel == "related_connectivity":
        # Treat connection refused vs timeout as related connectivity, but penalize vs exact match
        return -0.03
    if rel == "different_mode":
        return -0.12
    return 0.0


def _extract_specific_tokens(text: str) -> set[str]:
    """Extract normalized non-generic technical tokens for query-overlap verification."""
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text or "")
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall(expanded.lower()):
        if raw in _GENERIC_QUERY_TERMS:
            continue
        tokens.add(raw)
        if len(raw) >= 5 and raw.endswith("s") and not raw.endswith("ss"):
            singular = raw[:-1]
            if singular not in _GENERIC_QUERY_TERMS:
                tokens.add(singular)
    return tokens


def _count_specific_query_overlap(query: str, item: RecalledIncident) -> int:
    """Count specific technical token overlaps between a query and a recalled memory."""
    q_tokens = _extract_specific_tokens(query)
    if not q_tokens:
        return 1
    doc_parts = [
        item.text,
        item.chunk_text or "",
        item.metadata.get("error", ""),
        item.metadata.get("root_cause", ""),
        item.metadata.get("fix", ""),
        item.metadata.get("attempted_solution", ""),
        " ".join(item.entities),
        " ".join(item.matched_facts),
    ]
    d_tokens = _extract_specific_tokens(" ".join(doc_parts))
    return len(q_tokens.intersection(d_tokens))


def _passes_relevance_thresholds(
    semantic_score: float | None,
    keyword_score: float | None,
    reranker_score: float | None = None,
    final_score: float | None = None,
    *,
    query: str | None = None,
    item: RecalledIncident | None = None,
) -> bool:
    """Return True when real retrieval scores (and query alignment) indicate relevance."""
    overlap: int | None = None
    if query and item is not None:
        if _has_disjoint_tech_stack(query, item) and (
            reranker_score is None or reranker_score < 0.85
        ):
            return False
        q_stacks = _extract_tech_stacks(query)
        d_stacks = _extract_tech_stacks(
            " ".join(
                [
                    item.metadata.get("error", ""),
                    item.metadata.get("root_cause", ""),
                    item.metadata.get("fix", ""),
                    item.metadata.get("attempted_solution", ""),
                    item.text or "",
                    " ".join(item.entities),
                ]
            )
        )
        if not (q_stacks & d_stacks) and _has_disjoint_failure_mode(query, item) and (
            reranker_score is None or reranker_score < 0.85
        ):
            return False
        overlap = _count_specific_query_overlap(query, item)

    if item is not None and not (
        (item.text or "").strip()
        or item.metadata
        or (item.chunk_text or "").strip()
        or any(f.strip() for f in item.matched_facts)
    ):
        return False

    if semantic_score is None and keyword_score is None and reranker_score is None:
        # Graph/filler hits from Hindsight Cloud carry a final_score without semantic or
        # keyword scores (e.g. RabbitMQ INC-012 on Redis timeout) and must not bypass filtering.
        if final_score is not None:
            return False
        return True
    if reranker_score is not None and reranker_score >= MIN_RERANKER_SCORE:
        if semantic_score is None or semantic_score >= MIN_RERANKER_SEMANTIC_FLOOR:
            if overlap is not None and reranker_score < 0.76:
                return overlap >= 1
            return True
    if semantic_score is not None and semantic_score >= MIN_SEMANTIC_SCORE:
        if overlap is not None and semantic_score < 0.76:
            return overlap >= 1
        return True

    if (
        semantic_score is not None
        and semantic_score >= COMBINED_SEMANTIC_FLOOR
        and (keyword_score or 0.0) >= COMBINED_KEYWORD_FLOOR
    ):
        if overlap is None:
            return True
        if semantic_score < 0.68 and query and item is not None and _has_disjoint_failure_mode(query, item):
            return False
        required_overlap = 1 if semantic_score >= 0.68 else 2
        return overlap >= required_overlap

    if (keyword_score or 0.0) >= STRONG_KEYWORD_FLOOR:
        if semantic_score is None or semantic_score >= STRONG_KEYWORD_SEMANTIC_FLOOR:
            if overlap is None:
                return True
            return overlap >= 1
    return False


def is_relevant_recalled_memory(
    item: RecalledIncident,
    query: str | None = None,
) -> bool:
    """Apply consistent relevance filtering to all recalled memories, including confirmed feedback."""
    return _passes_relevance_thresholds(
        item.semantic_score,
        item.keyword_score,
        item.reranker_score,
        item.final_score,
        query=query,
        item=item,
    )


def _bucket_relevance_score(
    bucket: dict[str, Any],
    merged: RecalledIncident,
    query: str | None = None,
) -> tuple[bool, float]:
    """Compute a sortable composite relevance score with failure-mode alignment."""
    sem = bucket["semantic"]
    kw = bucket["keyword"]
    rerank = bucket["reranker"]
    final = bucket["final"]
    align = _mode_alignment_adjustment(query, merged)
    if rerank is not None or sem is not None or kw is not None:
        base = rerank if rerank is not None else (sem or 0.0)
        kw_bonus = 0.015 * min(kw or 0.0, 25.0)
        return True, round(base + kw_bonus + align, 3)
    if final is not None:
        return True, round(final + align, 3)
    return False, 0.0


def _merge_attempt_into_bucket(
    bucket: dict[str, Any],
    item: RecalledIncident,
) -> None:
    """Preserve every distinct document/outcome attempt inside an incident bucket."""
    attempts_map: dict[str, OutcomeAttempt] = bucket["attempts"]

    # First preserve any attempts already present on an already-grouped RecalledIncident
    if item.outcome_history:
        for att in item.outcome_history:
            key = (
                f"doc:{att.document_id}"
                if att.document_id
                else f"out:{att.outcome or 'none'}:{att.timestamp or ''}"
            )
            if key not in attempts_map:
                attempts_map[key] = att
        return

    raw_outcome = (item.outcome or item.metadata.get("outcome") or "").strip().lower()
    if raw_outcome not in VALID_OUTCOMES:
        ctx = (item.context or "").strip().lower()
        if ctx == "resolution_feedback_successful":
            raw_outcome = "successful"
        elif ctx == "resolution_feedback_unsuccessful":
            raw_outcome = "unsuccessful"
        else:
            raw_outcome = ""

    doc_id = (item.document_id or "").strip() or None
    ts = item.outcome_timestamp or item.metadata.get("outcome_timestamp")
    if raw_outcome in VALID_OUTCOMES:
        att_key = (
            f"doc:{doc_id}:{raw_outcome}"
            if doc_id
            else f"out:{raw_outcome}:{ts or item.memory_id}"
        )
    elif item.metadata or item.document_id:
        att_key = f"doc:{doc_id or item.memory_id}"
    else:
        return

    fact_list = tuple(
        f.strip() for f in (item.matched_facts or (item.text,)) if f and f.strip()
    )
    existing = attempts_map.get(att_key)
    if existing is None:
        attempts_map[att_key] = OutcomeAttempt(
            document_id=doc_id,
            outcome=raw_outcome or None,
            timestamp=ts,
            error=item.metadata.get("error", "").strip(),
            root_cause=item.metadata.get("root_cause", "").strip(),
            solution=(
                item.metadata.get("attempted_solution")
                or item.metadata.get("fix")
                or ""
            ).strip(),
            failure_reason=item.metadata.get("failure_reason", "").strip(),
            supporting_context=item.metadata.get("supporting_context", "").strip(),
            facts=fact_list,
            is_saved_fix=is_saved_fix_incident(item),
        )
    else:
        merged_facts = tuple(dict.fromkeys([*existing.facts, *fact_list]))
        attempts_map[att_key] = OutcomeAttempt(
            document_id=existing.document_id or doc_id,
            outcome=existing.outcome or (raw_outcome or None),
            timestamp=existing.timestamp or ts,
            error=existing.error or item.metadata.get("error", "").strip(),
            root_cause=existing.root_cause or item.metadata.get("root_cause", "").strip(),
            solution=existing.solution
            or (
                item.metadata.get("attempted_solution")
                or item.metadata.get("fix")
                or ""
            ).strip(),
            failure_reason=existing.failure_reason
            or item.metadata.get("failure_reason", "").strip(),
            supporting_context=existing.supporting_context
            or item.metadata.get("supporting_context", "").strip(),
            facts=merged_facts,
            is_saved_fix=existing.is_saved_fix or is_saved_fix_incident(item),
        )


def group_recalled_incidents(
    items: list[RecalledIncident],
    query: str | None = None,
) -> list[RecalledIncident]:
    """Deduplicate Hindsight recall facts by incident_id while preserving conflicting outcomes and relevance order."""
    if not items:
        return []

    covered_incident_ids = {
        item.metadata.get("incident_id", "").strip()
        for item in items
        if item.document_id and item.metadata.get("incident_id", "").strip()
    }

    buckets: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(items):
        if is_redundant_observation(item, covered_incident_ids):
            continue
        key = _incident_group_key(item)
        saved_flag = is_saved_fix_incident(item)
        outcome = get_incident_outcome(item)
        outcome_ts = item.outcome_timestamp or item.metadata.get("outcome_timestamp")
        if key not in buckets:
            buckets[key] = {
                "best_rank": rank,
                "first": item,
                "facts": [],
                "fact_seen": set(),
                "entities": [],
                "entity_seen": set(),
                "metadata": dict(item.metadata),
                "chunk_text": item.chunk_text,
                "context": item.context,
                "document_id": item.document_id,
                "is_saved_fix": saved_flag,
                "outcomes": set(),
                "outcome_timestamp": outcome_ts,
                "semantic": item.semantic_score,
                "keyword": item.keyword_score,
                "final": item.final_score,
                "reranker": item.reranker_score,
                "attempts": {},
            }
        bucket = buckets[key]
        bucket["is_saved_fix"] = bucket["is_saved_fix"] or saved_flag
        _merge_attempt_into_bucket(bucket, item)
        for att in bucket["attempts"].values():
            if att.outcome in VALID_OUTCOMES:
                bucket["outcomes"].add(att.outcome)
        if outcome in VALID_OUTCOMES:
            bucket["outcomes"].add(outcome)
        if not bucket["outcome_timestamp"] and outcome_ts:
            bucket["outcome_timestamp"] = outcome_ts
        if saved_flag and item.context == "resolved_incident":
            bucket["context"] = "resolved_incident"
        if not bucket["document_id"] and item.document_id:
            bucket["document_id"] = item.document_id
        if not bucket["chunk_text"] and item.chunk_text:
            bucket["chunk_text"] = item.chunk_text
        for k, v in item.metadata.items():
            if v and k not in bucket["metadata"]:
                bucket["metadata"][k] = v

        fact_text = item.text.strip()
        if fact_text and fact_text not in bucket["fact_seen"]:
            bucket["fact_seen"].add(fact_text)
            bucket["facts"].append(fact_text)

        for ent in item.entities:
            ent_str = str(ent).strip()
            if ent_str and ent_str not in bucket["entity_seen"]:
                bucket["entity_seen"].add(ent_str)
                bucket["entities"].append(ent_str)

        if item.semantic_score is not None:
            cur = bucket["semantic"]
            bucket["semantic"] = item.semantic_score if cur is None else max(cur, item.semantic_score)
        if item.keyword_score is not None:
            cur = bucket["keyword"]
            bucket["keyword"] = item.keyword_score if cur is None else max(cur, item.keyword_score)
        if item.final_score is not None:
            cur = bucket["final"]
            bucket["final"] = item.final_score if cur is None else max(cur, item.final_score)
        if item.reranker_score is not None:
            cur = bucket["reranker"]
            bucket["reranker"] = item.reranker_score if cur is None else max(cur, item.reranker_score)

    grouped_entries: list[tuple[tuple[int, float, int, int], RecalledIncident]] = []
    for bucket in buckets.values():
        first: RecalledIncident = bucket["first"]
        facts = tuple(bucket["facts"]) if bucket["facts"] else (first.text,)
        outcomes: set[str] = bucket["outcomes"]
        if len(outcomes) > 1:
            outcome_val: str | None = "conflicting"
        elif len(outcomes) == 1:
            outcome_val = next(iter(outcomes))
        else:
            outcome_val = None

        saved_val = bucket["is_saved_fix"] and outcome_val is None
        attempts_tuple = tuple(bucket["attempts"].values())
        merged = RecalledIncident(
            memory_id=first.memory_id,
            text=facts[0],
            fact_type=first.fact_type,
            context=bucket["context"],
            document_id=bucket["document_id"],
            metadata=bucket["metadata"],
            entities=bucket["entities"],
            chunk_text=bucket["chunk_text"],
            matched_facts=facts,
            is_saved_fix=saved_val,
            outcome=outcome_val,
            outcome_timestamp=bucket["outcome_timestamp"],
            semantic_score=bucket["semantic"],
            keyword_score=bucket["keyword"],
            final_score=bucket["final"],
            reranker_score=bucket["reranker"],
            outcome_history=attempts_tuple,
        )
        if not is_relevant_recalled_memory(merged, query=query):
            continue

        if outcome_val == "successful" or saved_val:
            tie_priority = 0
        elif outcome_val in ("unsuccessful", "conflicting"):
            tie_priority = 1
        else:
            tie_priority = 2

        has_score, rel_score = _bucket_relevance_score(bucket, merged, query=query)
        sort_key = (
            0 if has_score else 1,
            -rel_score,
            tie_priority,
            bucket["best_rank"],
        )
        grouped_entries.append((sort_key, merged))

    grouped_entries.sort(key=lambda entry: entry[0])
    return [entry[1] for entry in grouped_entries]


def format_feedback_content(
    incident_id: str,
    error: str,
    root_cause: str,
    attempted_solution: str,
    outcome: str,
    supporting_context: str,
    timestamp: str,
) -> str:
    """Format resolution outcome feedback so Hindsight clearly distinguishes outcomes."""
    outcome_desc = (
        "SUCCESSFUL (verified to have resolved the incident)"
        if outcome == "successful"
        else "UNSUCCESSFUL (failed to resolve the incident; do not blindly repeat)"
    )
    lines = [
        f"Incident ID: {incident_id.strip()}",
        f"Resolution Outcome: {outcome_desc}",
        f"Recorded At: {timestamp}",
        f"Original Incident Error: {error.strip()}",
        f"Candidate / Reported Root Cause: {root_cause.strip()}",
        f"Attempted Solution: {attempted_solution.strip()}",
    ]
    if supporting_context.strip():
        lines.append(f"Supporting Context: {supporting_context.strip()}")
    return "\n".join(lines)


def format_incident_content(
    error: str,
    root_cause: str,
    fix: str,
    incident_id: str | None = None,
) -> str:
    """Format an incident record as structured text for Hindsight fact extraction."""
    lines: list[str] = []
    if incident_id:
        lines.append(f"Incident ID: {incident_id.strip()}")
    lines.extend(
        [
            f"Error: {error.strip()}",
            f"Root Cause: {root_cause.strip()}",
            f"Fix: {fix.strip()}",
        ]
    )
    return "\n".join(lines)


def load_incidents_file(json_path: str | Path) -> list[IncidentRecord]:
    """Read and validate sample incidents from a JSON file."""
    path = Path(json_path)
    if not path.exists():
        raise HindsightStoreError(f"Sample incidents file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HindsightStoreError(f"Failed to read valid JSON from {path}: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise HindsightStoreError("Sample incidents JSON must be a non-empty list.")

    records: list[IncidentRecord] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise HindsightStoreError(f"Incident entry at index {idx} must be an object.")
        error = str(item.get("error", "")).strip()
        root_cause = str(item.get("root_cause", "")).strip()
        fix = str(item.get("fix", "")).strip()
        incident_id = str(item.get("id") or f"INC-{idx + 1:03d}").strip()
        if not error or not root_cause or not fix:
            raise HindsightStoreError(
                f"Incident '{incident_id}' is missing required fields (error, root_cause, fix)."
            )
        records.append(
            IncidentRecord(
                id=incident_id,
                error=error,
                root_cause=root_cause,
                fix=fix,
            )
        )
    return records


def _safe_float(value: Any) -> float | None:
    """Coerce an optional score to a finite float or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _is_cloud_url(base_url: str) -> bool:
    lowered = base_url.lower()
    return "hindsight.vectorize.io" in lowered or "api.hindsight.ai" in lowered


def _translate_hindsight_error(action: str, exc: Exception) -> HindsightStoreError:
    """Convert Hindsight SDK and transport exceptions into user-friendly errors."""
    if isinstance(exc, HindsightStoreError):
        return exc
    logger.warning("Hindsight failure while %s: %s", action, type(exc).__name__)
    if isinstance(
        exc,
        (hindsight_exceptions.UnauthorizedException, hindsight_exceptions.ForbiddenException),
    ):
        return HindsightStoreError(
            f"Hindsight authentication failed while {action}. "
            "Verify HINDSIGHT_API_KEY in your .env file."
        )
    if isinstance(exc, hindsight_exceptions.BadRequestException):
        return HindsightStoreError(f"Invalid request sent to Hindsight while {action}: {exc}")
    if isinstance(exc, hindsight_exceptions.NotFoundException):
        return HindsightStoreError(f"Hindsight resource not found while {action}: {exc}")
    if isinstance(exc, hindsight_exceptions.ServiceException):
        return HindsightStoreError(
            f"Hindsight service returned a server error while {action}. Please try again."
        )
    if isinstance(exc, hindsight_exceptions.ApiException):
        return HindsightStoreError(f"Hindsight API error while {action}: {exc}")
    if isinstance(exc, (aiohttp.ClientError, TimeoutError, ConnectionError, OSError)):
        return HindsightStoreError(
            f"Could not reach Hindsight while {action} ({type(exc).__name__}: {exc})."
        )
    return HindsightStoreError(f"Unexpected Hindsight error while {action}: {exc}")


def _run_outside_event_loop(method):
    """Run a Hindsight call in a fresh thread that has no running event loop."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(method, *args, **kwargs).result()

    return wrapper


class IncidentMemoryStore:
    """Thin wrapper over Hindsight Cloud/Server for incident memory operations."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        bank_id: str | None = None,
        timeout: float = 60.0,
        client_factory: Callable[..., Any] = Hindsight,
    ) -> None:
        load_dotenv(override=False)
        resolved_base_url = (
            base_url
            if base_url is not None
            else os.getenv("HINDSIGHT_BASE_URL", "")
        ).strip() or DEFAULT_HINDSIGHT_BASE_URL
        resolved_api_key = (
            api_key
            if api_key is not None
            else os.getenv("HINDSIGHT_API_KEY", "")
        ).strip() or None
        resolved_bank_id = (
            bank_id
            if bank_id is not None
            else os.getenv("HINDSIGHT_BANK_ID", "")
        ).strip() or DEFAULT_HINDSIGHT_BANK_ID

        self.base_url = resolved_base_url.rstrip("/")
        self.api_key = resolved_api_key
        self.bank_id = resolved_bank_id
        self.timeout = timeout
        self._client_factory = client_factory
        self._submitted_feedback_keys: set[str] = set()

    def _validate_credentials(self) -> None:
        if _is_cloud_url(self.base_url) and not self.api_key:
            raise HindsightStoreError(
                "HINDSIGHT_API_KEY is missing. Add your Hindsight Cloud API key to .env "
                "or set HINDSIGHT_BASE_URL to a local Hindsight server."
            )

    def _open_client(self) -> Any:
        self._validate_credentials()
        return self._client_factory(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    @_run_outside_event_loop
    def ensure_bank(self) -> None:
        """Create or update the incident memory bank profile in Hindsight."""
        try:
            with self._open_client() as client:
                client.create_bank(
                    bank_id=self.bank_id,
                    name="Incident Response Memory",
                    retain_mission=RETAIN_MISSION,
                )
        except Exception as exc:
            raise _translate_hindsight_error("initializing memory bank", exc) from exc

    @_run_outside_event_loop
    def load_incidents_from_json(
        self,
        json_path: str | Path,
        batch_size: int = 10,
    ) -> int:
        """Load incidents from JSON and retain them into Hindsight in batches."""
        records = load_incidents_file(json_path)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        try:
            with self._open_client() as client:
                client.create_bank(
                    bank_id=self.bank_id,
                    name="Incident Response Memory",
                    retain_mission=RETAIN_MISSION,
                )
                for start in range(0, len(records), batch_size):
                    chunk = records[start : start + batch_size]
                    items = [
                        {
                            "content": format_incident_content(
                                error=rec.error,
                                root_cause=rec.root_cause,
                                fix=rec.fix,
                                incident_id=rec.id,
                            ),
                            "context": "past_incident",
                            "document_id": f"sample-{rec.id}",
                            "metadata": {
                                "incident_id": rec.id,
                                "error": rec.error,
                                "root_cause": rec.root_cause,
                                "fix": rec.fix,
                                "source": "sample_incidents",
                            },
                        }
                        for rec in chunk
                    ]
                    client.retain_batch(
                        bank_id=self.bank_id,
                        items=items,
                        retain_async=False,
                    )
            return len(records)
        except Exception as exc:
            raise _translate_hindsight_error("loading sample incidents", exc) from exc

    @_run_outside_event_loop
    def recall_similar_incidents(
        self,
        error_text: str,
        budget: str = "mid",
        max_tokens: int = 2048,
        limit: int = 8,
    ) -> tuple[list[RecalledIncident], str | None]:
        """Query Hindsight for past incidents similar to the pasted error."""
        query = error_text.strip()
        if not query:
            raise HindsightStoreError("Please paste an error message before querying Hindsight.")

        try:
            with self._open_client() as client:
                response = client.recall(
                    bank_id=self.bank_id,
                    query=query,
                    budget=budget,
                    max_tokens=max_tokens,
                    include_chunks=True,
                )
        except hindsight_exceptions.NotFoundException:
            return (
                [],
                f"Memory bank '{self.bank_id}' has no retained incidents yet. "
                "Load sample incidents or save a fix first.",
            )
        except Exception as exc:
            raise _translate_hindsight_error("recalling similar incidents", exc) from exc

        raw_chunks = getattr(response, "chunks", None)
        chunks = raw_chunks if isinstance(raw_chunks, dict) else {}
        raw_results = getattr(response, "results", None)
        if raw_results is None or not isinstance(raw_results, (list, tuple)):
            raw_results = []
        recalled: list[RecalledIncident] = []
        for item in raw_results:
            if item is None:
                continue
            chunk_id = getattr(item, "chunk_id", None)
            chunk_obj = chunks.get(chunk_id) if (chunk_id and isinstance(chunk_id, str)) else None
            chunk_text = getattr(chunk_obj, "text", None) if chunk_obj else None

            raw_metadata = getattr(item, "metadata", None)
            metadata = (
                {str(k): str(v) for k, v in raw_metadata.items() if v is not None}
                if isinstance(raw_metadata, dict)
                else {}
            )

            raw_entities = getattr(item, "entities", None)
            entities = (
                [str(e) for e in raw_entities if e is not None]
                if isinstance(raw_entities, (list, tuple))
                else []
            )

            scores = getattr(item, "scores", None)
            semantic_score = _safe_float(getattr(scores, "semantic", None)) if scores else None
            keyword_score = _safe_float(getattr(scores, "keyword", None)) if scores else None
            final_score = _safe_float(getattr(scores, "final", None)) if scores else None
            reranker_score = _safe_float(getattr(scores, "reranker", None)) if scores else None

            raw_outcome = metadata.get("outcome", "").strip().lower()
            ctx_val = getattr(item, "context", None)
            if raw_outcome not in VALID_OUTCOMES:
                if ctx_val == "resolution_feedback_successful":
                    raw_outcome = "successful"
                elif ctx_val == "resolution_feedback_unsuccessful":
                    raw_outcome = "unsuccessful"
                else:
                    raw_outcome = ""

            raw_outcome_ts = (
                metadata.get("outcome_timestamp")
                or (getattr(item, "occurred_start", None) if raw_outcome else None)
            )
            outcome_ts_str = str(raw_outcome_ts) if raw_outcome_ts else None
            text_str = str(getattr(item, "text", "") or "")
            if not text_str.strip() and not metadata and not (chunk_text or "").strip():
                continue

            recalled.append(
                RecalledIncident(
                    memory_id=str(getattr(item, "id", "")),
                    text=text_str,
                    fact_type=str(getattr(item, "type", "world")),
                    context=ctx_val,
                    document_id=getattr(item, "document_id", None),
                    metadata=metadata,
                    entities=entities,
                    chunk_text=chunk_text,
                    outcome=raw_outcome or None,
                    outcome_timestamp=outcome_ts_str,
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                    final_score=final_score,
                    reranker_score=reranker_score,
                )
            )
        grouped = group_recalled_incidents(recalled, query=query)
        return grouped[:limit] if limit > 0 else grouped, None

    @_run_outside_event_loop
    def save_resolved_incident(
        self,
        error: str,
        root_cause: str,
        fix: str,
    ) -> str:
        """Store a newly resolved incident into Hindsight so future runs can recall it."""
        clean_error = error.strip()
        clean_root_cause = root_cause.strip()
        clean_fix = fix.strip()
        if not clean_error or not clean_root_cause or not clean_fix:
            raise HindsightStoreError(
                "Error, root cause, and fix are all required to save a resolved incident."
            )

        digest = hashlib.sha256(
            f"{clean_error}\n{clean_root_cause}\n{clean_fix}".encode("utf-8")
        ).hexdigest()[:12]
        document_id = f"resolved-{digest}"

        try:
            with self._open_client() as client:
                client.retain(
                    bank_id=self.bank_id,
                    content=format_incident_content(
                        error=clean_error,
                        root_cause=clean_root_cause,
                        fix=clean_fix,
                        incident_id=document_id,
                    ),
                    context="resolved_incident",
                    document_id=document_id,
                    metadata={
                        "incident_id": document_id,
                        "error": clean_error,
                        "root_cause": clean_root_cause,
                        "fix": clean_fix,
                        "source": "user_resolved",
                    },
                    retain_async=False,
                )
            return document_id
        except Exception as exc:
            raise _translate_hindsight_error("saving resolved incident", exc) from exc

    @_run_outside_event_loop
    def save_resolution_feedback(
        self,
        incident_id: str,
        error: str,
        root_cause: str,
        suggested_fix: str,
        outcome: str,
        supporting_context: str = "",
        timestamp: str | None = None,
    ) -> FeedbackRecord:
        """Retain resolution feedback (successful or unsuccessful) for an incident in Hindsight."""
        clean_id = incident_id.strip()
        clean_error = error.strip()
        clean_root_cause = root_cause.strip()
        clean_fix = suggested_fix.strip()
        clean_outcome = outcome.strip().lower()
        clean_context = supporting_context.strip()

        if not clean_id:
            raise HindsightStoreError("Cannot save feedback: incident ID is missing.")
        if not clean_error or not clean_root_cause or not clean_fix:
            raise HindsightStoreError(
                "Error, root cause, and suggested solution are required to save resolution feedback."
            )
        if clean_outcome not in VALID_OUTCOMES:
            raise HindsightStoreError(
                f"Invalid resolution outcome '{outcome}'. Expected 'successful' or 'unsuccessful'."
            )

        submission_key = hashlib.sha256(
            f"{clean_id}\n{clean_error}\n{clean_fix}".encode("utf-8")
        ).hexdigest()
        if submission_key in self._submitted_feedback_keys:
            raise DuplicateFeedbackError(
                "Resolution feedback for this incident and suggested solution has already been submitted."
            )

        resolved_timestamp = (
            timestamp.strip()
            if timestamp and timestamp.strip()
            else datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )
        doc_digest = hashlib.sha256(
            f"{clean_id}\n{clean_error}\n{clean_fix}\n{clean_outcome}".encode("utf-8")
        ).hexdigest()[:12]
        document_id = f"feedback-{clean_outcome}-{doc_digest}"
        context_label = (
            "resolution_feedback_successful"
            if clean_outcome == "successful"
            else "resolution_feedback_unsuccessful"
        )

        content = format_feedback_content(
            incident_id=clean_id,
            error=clean_error,
            root_cause=clean_root_cause,
            attempted_solution=clean_fix,
            outcome=clean_outcome,
            supporting_context=clean_context,
            timestamp=resolved_timestamp,
        )

        try:
            with self._open_client() as client:
                client.retain(
                    bank_id=self.bank_id,
                    content=content,
                    timestamp=resolved_timestamp,
                    context=context_label,
                    document_id=document_id,
                    metadata={
                        "incident_id": clean_id,
                        "error": clean_error,
                        "root_cause": clean_root_cause,
                        "fix": clean_fix,
                        "attempted_solution": clean_fix,
                        "outcome": clean_outcome,
                        "outcome_timestamp": resolved_timestamp,
                        "supporting_context": clean_context,
                        "source": "resolution_feedback",
                    },
                    retain_async=False,
                )
        except Exception as exc:
            raise _translate_hindsight_error("saving resolution feedback", exc) from exc

        self._submitted_feedback_keys.add(submission_key)
        return FeedbackRecord(
            document_id=document_id,
            incident_id=clean_id,
            outcome=clean_outcome,
            timestamp=resolved_timestamp,
        )
