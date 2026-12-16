from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import aiohttp
from dotenv import load_dotenv
from hindsight_client import Hindsight
from hindsight_client_api import exceptions as hindsight_exceptions

DEFAULT_HINDSIGHT_BASE_URL = "https://api.hindsight.vectorize.io"
DEFAULT_HINDSIGHT_BANK_ID = "incident-response-bank"
RETAIN_MISSION = (
    "Extract and preserve technical incident details: exact error signatures, "
    "status codes, affected services or libraries, root causes, and concrete "
    "remediation steps or commands."
)


class HindsightStoreError(Exception):
    """Raised when Hindsight configuration, network, or API calls fail."""


@dataclass(frozen=True)
class IncidentRecord:
    """Structured incident record loaded from JSON or saved by the user."""

    id: str
    error: str
    root_cause: str
    fix: str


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
    semantic_score: float | None = None
    keyword_score: float | None = None
    final_score: float | None = None


def is_saved_fix_incident(item: RecalledIncident) -> bool:
    """Return True if a recalled memory came from a user-saved resolved fix."""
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


def _is_relevant_saved_fix(
    semantic_score: float | None,
    keyword_score: float | None,
    final_score: float | None,
) -> bool:
    if semantic_score is None and keyword_score is None and final_score is None:
        return True
    if (keyword_score or 0.0) > 0:
        return True
    if (semantic_score or 0.0) >= 0.62:
        return True
    return (final_score or 0.0) >= 0.90


def group_recalled_incidents(items: list[RecalledIncident]) -> list[RecalledIncident]:
    """Deduplicate Hindsight recall facts by incident and prioritize relevant saved fixes."""
    if not items:
        return []

    buckets: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(items):
        key = _incident_group_key(item)
        saved_flag = is_saved_fix_incident(item)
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
                "semantic": item.semantic_score,
                "keyword": item.keyword_score,
                "final": item.final_score,
            }
        bucket = buckets[key]
        bucket["is_saved_fix"] = bucket["is_saved_fix"] or saved_flag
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

    grouped_entries: list[tuple[int, int, RecalledIncident]] = []
    for bucket in buckets.values():
        first: RecalledIncident = bucket["first"]
        facts = tuple(bucket["facts"]) if bucket["facts"] else (first.text,)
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
            is_saved_fix=bucket["is_saved_fix"],
            semantic_score=bucket["semantic"],
            keyword_score=bucket["keyword"],
            final_score=bucket["final"],
        )
        priority = (
            0
            if bucket["is_saved_fix"]
            and _is_relevant_saved_fix(
                bucket["semantic"], bucket["keyword"], bucket["final"]
            )
            else 1
        )
        grouped_entries.append((priority, bucket["best_rank"], merged))

    grouped_entries.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in grouped_entries]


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


def _is_cloud_url(base_url: str) -> bool:
    lowered = base_url.lower()
    return "hindsight.vectorize.io" in lowered or "api.hindsight.ai" in lowered


def _translate_hindsight_error(action: str, exc: Exception) -> HindsightStoreError:
    """Convert Hindsight SDK and transport exceptions into user-friendly errors."""
    if isinstance(exc, HindsightStoreError):
        return exc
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

        chunks = getattr(response, "chunks", None) or {}
        recalled: list[RecalledIncident] = []
        for item in getattr(response, "results", None) or []:
            chunk_id = getattr(item, "chunk_id", None)
            chunk_obj = chunks.get(chunk_id) if chunk_id else None
            chunk_text = getattr(chunk_obj, "text", None) if chunk_obj else None

            raw_metadata = getattr(item, "metadata", None) or {}
            metadata = {str(k): str(v) for k, v in raw_metadata.items() if v is not None}

            raw_entities = getattr(item, "entities", None) or []
            entities = [str(e) for e in raw_entities]

            scores = getattr(item, "scores", None)
            semantic_score = getattr(scores, "semantic", None) if scores else None
            keyword_score = getattr(scores, "keyword", None) if scores else None
            final_score = getattr(scores, "final", None) if scores else None

            recalled.append(
                RecalledIncident(
                    memory_id=str(getattr(item, "id", "")),
                    text=str(getattr(item, "text", "")),
                    fact_type=str(getattr(item, "type", "world")),
                    context=getattr(item, "context", None),
                    document_id=getattr(item, "document_id", None),
                    metadata=metadata,
                    entities=entities,
                    chunk_text=chunk_text,
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                    final_score=final_score,
                )
            )
        grouped = group_recalled_incidents(recalled)
        return grouped[:limit] if limit > 0 else grouped, None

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
