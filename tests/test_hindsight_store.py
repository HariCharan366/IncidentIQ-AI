from types import SimpleNamespace

import aiohttp
import pytest
from hindsight_client_api import exceptions as hindsight_exceptions

from hindsight_store import (
    DEFAULT_HINDSIGHT_BANK_ID,
    DEFAULT_HINDSIGHT_BASE_URL,
    DuplicateFeedbackError,
    HindsightStoreError,
    IncidentMemoryStore,
    RecalledIncident,
    classify_symptom_match,
    describe_symptom_match,
    detect_conflicting_incidents,
    get_incident_outcome,
    get_outcome_attempts,
    group_recalled_incidents,
    has_conflicting_outcomes,
    is_relevant_recalled_memory,
)


class FakeHindsightClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.created_banks = []
        self.batch_calls = []
        self.retain_calls = []
        self.recall_calls = []
        self.closed = False
        self.next_recall_response = SimpleNamespace(results=[], chunks={})
        self.raise_on_recall = None
        self.raise_on_retain = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed = True

    def create_bank(self, **kwargs):
        self.created_banks.append(kwargs)
        return SimpleNamespace(bank_id=kwargs["bank_id"])

    def retain_batch(self, **kwargs):
        self.batch_calls.append(kwargs)
        return SimpleNamespace(success=True, items_count=len(kwargs["items"]))

    def retain(self, **kwargs):
        if self.raise_on_retain:
            raise self.raise_on_retain
        self.retain_calls.append(kwargs)
        return SimpleNamespace(success=True, items_count=1)

    def recall(self, **kwargs):
        if self.raise_on_recall:
            raise self.raise_on_recall
        self.recall_calls.append(kwargs)
        return self.next_recall_response


def test_defaults_when_env_blank(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_BASE_URL", "")
    monkeypatch.setenv("HINDSIGHT_API_KEY", "hs_test_key")
    monkeypatch.delenv("HINDSIGHT_BANK_ID", raising=False)

    store = IncidentMemoryStore()
    assert store.base_url == DEFAULT_HINDSIGHT_BASE_URL
    assert store.api_key == "hs_test_key"
    assert store.bank_id == DEFAULT_HINDSIGHT_BANK_ID


def test_missing_cloud_api_key_raises_clear_error(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_KEY", "")
    monkeypatch.setenv("HINDSIGHT_BASE_URL", "")

    store = IncidentMemoryStore(api_key="", base_url="")
    with pytest.raises(HindsightStoreError, match="HINDSIGHT_API_KEY is missing"):
        store.recall_similar_incidents("Connection timed out")


def test_local_server_allows_empty_api_key():
    fake = FakeHindsightClient()
    store = IncidentMemoryStore(
        api_key="",
        base_url="http://localhost:8888/",
        client_factory=lambda **kw: fake,
    )
    results, note = store.recall_similar_incidents("OOMKilled")
    assert results == []
    assert note is None
    assert fake.closed is True
    assert store.base_url == "http://localhost:8888"


def test_load_incidents_from_json_batches_with_idempotent_document_ids(tmp_path):
    sample_file = tmp_path / "incidents.json"
    sample_file.write_text(
        '[{"id":"INC-1","error":"E1","root_cause":"R1","fix":"F1"},'
        '{"id":"INC-2","error":"E2","root_cause":"R2","fix":"F2"},'
        '{"id":"INC-3","error":"E3","root_cause":"R3","fix":"F3"}]',
        encoding="utf-8",
    )
    fake = FakeHindsightClient()
    store = IncidentMemoryStore(
        api_key="hs_key",
        client_factory=lambda **kw: fake,
    )

    count = store.load_incidents_from_json(sample_file, batch_size=2)
    assert count == 3
    assert len(fake.created_banks) == 1
    assert len(fake.batch_calls) == 2
    assert len(fake.batch_calls[0]["items"]) == 2
    assert len(fake.batch_calls[1]["items"]) == 1
    first_item = fake.batch_calls[0]["items"][0]
    assert first_item["document_id"] == "sample-INC-1"
    assert first_item["context"] == "past_incident"
    assert first_item["metadata"]["fix"] == "F1"


def test_recall_parses_results_and_chunks():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="mem-1",
                text="Redis maxmemory OOM occurs when keys lack TTL.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTLs and allkeys-lru"},
                entities=["Redis"],
                chunk_id="chunk-1",
            )
        ],
        chunks={
            "chunk-1": SimpleNamespace(
                id="chunk-1",
                text="Incident ID: INC-002\nError: OOM\nRoot Cause: ...\nFix: Add TTLs",
            )
        },
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("redis OOM command not allowed")

    assert note is None
    assert len(recalled) == 1
    assert recalled[0].memory_id == "mem-1"
    assert recalled[0].metadata["incident_id"] == "INC-002"
    assert "Fix: Add TTLs" in (recalled[0].chunk_text or "")
    assert fake.recall_calls[0]["include_chunks"] is True


def test_recall_limits_returned_results():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(id=f"mem-{i}", text=f"Fact {i}", type="world")
            for i in range(12)
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("error", limit=5)

    assert note is None
    assert len(recalled) == 5
    assert [r.memory_id for r in recalled] == ["mem-0", "mem-1", "mem-2", "mem-3", "mem-4"]


def test_recall_groups_duplicate_incident_facts_and_prioritizes_saved_fixes():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m1",
                text="INC-002 occurred due to Redis memory limit.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTL"},
                scores=SimpleNamespace(semantic=0.89, keyword=12.0, final=1.0),
            ),
            SimpleNamespace(
                id="m2",
                text="Root cause of INC-002 was noeviction policy.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTL"},
                scores=SimpleNamespace(semantic=0.75, keyword=6.0, final=0.98),
            ),
            SimpleNamespace(
                id="m3",
                text="Saved fix resolved Redis OOM with SETEX.",
                type="world",
                context="resolved_incident",
                document_id="resolved-abc123",
                metadata={"incident_id": "resolved-abc123", "source": "user_resolved", "fix": "Use SETEX"},
                scores=SimpleNamespace(semantic=0.85, keyword=10.0, final=0.96),
            ),
            SimpleNamespace(
                id="m4",
                text="Remediation for resolved-abc123 used allkeys-lru.",
                type="world",
                context="resolved_incident",
                document_id="resolved-abc123",
                metadata={"incident_id": "resolved-abc123", "source": "user_resolved", "fix": "Use SETEX"},
                scores=SimpleNamespace(semantic=0.70, keyword=4.0, final=0.94),
            ),
            SimpleNamespace(
                id="m5",
                text="Unrelated saved fix for Terraform lock.",
                type="world",
                context="resolved_incident",
                document_id="resolved-tf999",
                metadata={"incident_id": "resolved-tf999", "source": "user_resolved", "fix": "terraform force-unlock"},
                scores=SimpleNamespace(semantic=0.35, keyword=None, final=0.70),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("Redis OOM")

    assert note is None
    # Relevance takes precedence over saved-fix priority (sample-INC-002 0.89/12.0 > resolved-abc123 0.85/10.0),
    # and unrelated low-relevance resolved-tf999 (semantic=0.35, keyword=None) is filtered out.
    assert len(recalled) == 2
    assert [r.document_id for r in recalled] == [
        "sample-INC-002",
        "resolved-abc123",
    ]
    assert recalled[1].is_saved_fix is True
    assert len(recalled[0].matched_facts) == 2
    assert len(recalled[1].matched_facts) == 2
    # Idempotency check
    assert [r.document_id for r in group_recalled_incidents(recalled)] == [
        "sample-INC-002",
        "resolved-abc123",
    ]

    # When relevance scores tie, saved fixes still sort first as a tiebreaker
    tied = group_recalled_incidents(
        [
            RecalledIncident(
                memory_id="s-tie",
                text="Past sample equal score",
                fact_type="world",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTL"},
                semantic_score=0.85,
                keyword_score=10.0,
            ),
            RecalledIncident(
                memory_id="r-tie",
                text="Saved fix equal score",
                fact_type="world",
                context="resolved_incident",
                document_id="resolved-tie",
                metadata={"incident_id": "resolved-tie", "source": "user_resolved", "fix": "Use SETEX"},
                semantic_score=0.85,
                keyword_score=10.0,
            ),
        ],
        query="Redis OOM",
    )
    assert [r.document_id for r in tied] == ["resolved-tie", "sample-INC-002"]


def test_recall_handles_uninitialized_bank_404_gracefully():
    fake = FakeHindsightClient()
    fake.raise_on_recall = hindsight_exceptions.NotFoundException(status=404, reason="Not Found")
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)

    recalled, note = store.recall_similar_incidents("some error")
    assert recalled == []
    assert note is not None and "no retained incidents yet" in note


def test_recall_translates_unauthorized_and_network_errors():
    fake = FakeHindsightClient()
    fake.raise_on_recall = hindsight_exceptions.UnauthorizedException(status=401, reason="Unauthorized")
    store = IncidentMemoryStore(api_key="hs_bad", client_factory=lambda **kw: fake)
    with pytest.raises(HindsightStoreError, match="authentication failed"):
        store.recall_similar_incidents("some error")

    fake2 = FakeHindsightClient()
    fake2.raise_on_recall = aiohttp.ClientConnectionError("dns failure")
    store2 = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake2)
    with pytest.raises(HindsightStoreError, match="Could not reach Hindsight"):
        store2.recall_similar_incidents("some error")


def test_save_resolved_incident_retains_with_deterministic_id():
    fake = FakeHindsightClient()
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)

    doc_id = store.save_resolved_incident("Err X", "Cause Y", "Fix Z")
    assert doc_id.startswith("resolved-")
    assert len(fake.retain_calls) == 1
    call = fake.retain_calls[0]
    assert call["context"] == "resolved_incident"
    assert call["document_id"] == doc_id
    assert call["metadata"]["fix"] == "Fix Z"
    assert "Fix: Fix Z" in call["content"]


def test_save_resolution_feedback_successful_and_unsuccessful_storage():
    fake = FakeHindsightClient()
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)

    ok_rec = store.save_resolution_feedback(
        incident_id="INC-1001",
        error="Redis OOM command not allowed",
        root_cause="Keys lacked TTL and policy was noeviction",
        suggested_fix="1. Run `redis-cli CONFIG SET maxmemory-policy allkeys-lru`",
        outcome="successful",
        supporting_context="mode=Memory ON; recalled_refs=INC-002",
        timestamp="2026-12-16T16:30:00Z",
    )
    assert ok_rec.document_id.startswith("feedback-successful-")
    assert ok_rec.outcome == "successful"
    assert ok_rec.timestamp == "2026-12-16T16:30:00Z"

    fail_rec = store.save_resolution_feedback(
        incident_id="INC-1001",
        error="Redis OOM command not allowed",
        root_cause="Keys lacked TTL and policy was noeviction",
        suggested_fix="1. Increase maxmemory by 100MB only",
        outcome="unsuccessful",
        supporting_context="mode=Memory OFF",
        timestamp="2026-12-16T16:31:00Z",
    )
    assert fail_rec.document_id.startswith("feedback-unsuccessful-")
    assert fail_rec.outcome == "unsuccessful"
    assert ok_rec.document_id != fail_rec.document_id

    assert len(fake.retain_calls) == 2
    call_ok, call_fail = fake.retain_calls
    assert call_ok["context"] == "resolution_feedback_successful"
    assert call_ok["timestamp"] == "2026-12-16T16:30:00Z"
    assert "Resolution Outcome: SUCCESSFUL" in call_ok["content"]
    assert "Original Incident Error: Redis OOM command not allowed" in call_ok["content"]
    assert "Attempted Solution:" in call_ok["content"]
    assert "Supporting Context: mode=Memory ON; recalled_refs=INC-002" in call_ok["content"]
    assert call_ok["metadata"]["outcome"] == "successful"
    assert call_ok["metadata"]["outcome_timestamp"] == "2026-12-16T16:30:00Z"

    assert call_fail["context"] == "resolution_feedback_unsuccessful"
    assert "Resolution Outcome: UNSUCCESSFUL" in call_fail["content"]
    assert call_fail["metadata"]["outcome"] == "unsuccessful"


def test_save_resolution_feedback_duplicate_protection_and_validation():
    fake = FakeHindsightClient()
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)

    store.save_resolution_feedback(
        incident_id="INC-2001",
        error="CrashLoopBackOff",
        root_cause="Missing env var",
        suggested_fix="1. Set DATABASE_URL secret",
        outcome="successful",
    )
    with pytest.raises(DuplicateFeedbackError, match="already been submitted"):
        store.save_resolution_feedback(
            incident_id="INC-2001",
            error="CrashLoopBackOff",
            root_cause="Missing env var",
            suggested_fix="1. Set DATABASE_URL secret",
            outcome="successful",
        )
    # Duplicate did not trigger a second retain call
    assert len(fake.retain_calls) == 1

    with pytest.raises(HindsightStoreError, match="incident ID is missing"):
        store.save_resolution_feedback("", "err", "cause", "fix", "successful")

    with pytest.raises(HindsightStoreError, match="Invalid resolution outcome"):
        store.save_resolution_feedback("INC-1", "err", "cause", "fix", "maybe")


def test_save_resolution_feedback_allows_retry_after_api_failure():
    fake = FakeHindsightClient()
    fake.raise_on_retain = aiohttp.ClientConnectionError("network down")
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)

    with pytest.raises(HindsightStoreError, match="Could not reach Hindsight"):
        store.save_resolution_feedback("INC-3", "err", "cause", "fix", "unsuccessful")

    # After error clears, retrying the same feedback succeeds
    fake.raise_on_retain = None
    rec = store.save_resolution_feedback("INC-3", "err", "cause", "fix", "unsuccessful")
    assert rec.outcome == "unsuccessful"
    assert len(fake.retain_calls) == 1


def test_recall_preserves_distinct_outcomes_and_backward_compatibility():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-old",
                text="Legacy sample incident INC-002.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTL"},
                scores=SimpleNamespace(semantic=0.80, keyword=5.0, final=0.95),
            ),
            SimpleNamespace(
                id="m-fail",
                text="Unsuccessful attempt on INC-1001 did not fix Redis OOM.",
                type="experience",
                context="resolution_feedback_unsuccessful",
                document_id="feedback-unsuccessful-111",
                metadata={
                    "incident_id": "INC-1001",
                    "outcome": "unsuccessful",
                    "outcome_timestamp": "2026-12-16T15:00:00Z",
                    "attempted_solution": "Restart redis only",
                    "source": "resolution_feedback",
                },
                scores=SimpleNamespace(semantic=0.84, keyword=8.0, final=0.97),
            ),
            SimpleNamespace(
                id="m-ok",
                text="Successful fix on INC-1001 set allkeys-lru.",
                type="experience",
                context="resolution_feedback_successful",
                document_id="feedback-successful-222",
                metadata={
                    "incident_id": "INC-1001",
                    "outcome": "successful",
                    "outcome_timestamp": "2026-12-16T15:10:00Z",
                    "attempted_solution": "Set allkeys-lru and TTL",
                    "source": "resolution_feedback",
                },
                scores=SimpleNamespace(semantic=0.86, keyword=10.0, final=0.99),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("Redis OOM")

    assert note is None
    # Both feedback documents on INC-1001 deduplicate into one incident while preserving
    # distinct outcome attempts in outcome_history alongside legacy sample INC-002.
    assert len(recalled) == 2
    assert [r.metadata.get("incident_id") for r in recalled] == ["INC-1001", "INC-002"]
    assert has_conflicting_outcomes(recalled[0]) is True
    assert get_incident_outcome(recalled[0]) is None
    attempts = get_outcome_attempts(recalled[0])
    assert [(a.document_id, a.outcome, a.timestamp) for a in attempts] == [
        ("feedback-unsuccessful-111", "unsuccessful", "2026-12-16T15:00:00Z"),
        ("feedback-successful-222", "successful", "2026-12-16T15:10:00Z"),
    ]
    assert get_incident_outcome(recalled[1]) is None
    # Backward compatibility: legacy record with no outcome works cleanly
    assert group_recalled_incidents([RecalledIncident(memory_id="x", text="t", fact_type="world")])[0].outcome is None


def test_conflicting_outcomes_for_same_incident_remain_separate_and_detected():
    raw_items = [
        RecalledIncident(
            memory_id="m-ok-1",
            text="INC-ADD52C6B was successfully resolved.",
            fact_type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome="successful",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "Start redis and bind 127.0.0.1",
                "outcome": "successful",
                "outcome_timestamp": "2026-12-16T17:17:24Z",
            },
            semantic_score=0.92,
        ),
        RecalledIncident(
            memory_id="m-fail-1",
            text="Attempted remediation for INC-ADD52C6B was unsuccessful.",
            fact_type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "Start redis and bind 127.0.0.1",
                "outcome": "unsuccessful",
                "outcome_timestamp": "2026-12-16T16:59:40Z",
            },
            semantic_score=0.90,
        ),
        RecalledIncident(
            memory_id="m-obs-shadow",
            text="Incident INC-ADD52C6B occurred due to ECONNREFUSED.",
            fact_type="observation",
            document_id=None,
            metadata={},
            semantic_score=0.89,
        ),
    ]

    grouped = group_recalled_incidents(raw_items)
    # Deduplicated into one INC-ADD52C6B incident while preserving both conflicting attempts separately
    assert len(grouped) == 1
    assert grouped[0].metadata["incident_id"] == "INC-ADD52C6B"
    assert has_conflicting_outcomes(grouped[0]) is True
    assert get_incident_outcome(grouped[0]) is None
    attempts = get_outcome_attempts(grouped[0])
    assert [(a.document_id, a.outcome) for a in attempts] == [
        ("feedback-successful-c279cae528a4", "successful"),
        ("feedback-unsuccessful-928442bf83e9", "unsuccessful"),
    ]
    assert detect_conflicting_incidents(grouped) == {"INC-ADD52C6B"}
    # Idempotency on already-grouped item
    re_grouped = group_recalled_incidents(grouped)
    assert len(re_grouped) == 1
    assert len(get_outcome_attempts(re_grouped[0])) == 2


def test_relevance_filtering_drops_unrelated_low_relevance_observations():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="obs-unrelated-low",
                text="The incident was successfully resolved by restarting nginx.",
                type="observation",
                document_id=None,
                metadata={},
                scores=SimpleNamespace(semantic=0.47, keyword=1.45, final=0.98),
            ),
            SimpleNamespace(
                id="obs-unrelated-mid-no-kw",
                text="Unrelated ElasticSearch circuit breaker observation.",
                type="observation",
                document_id=None,
                metadata={},
                scores=SimpleNamespace(semantic=0.65, keyword=None, final=0.95),
            ),
            SimpleNamespace(
                id="sample-low",
                text="Celery heartbeat timeout incident.",
                type="world",
                context="past_incident",
                document_id="sample-INC-012",
                metadata={"incident_id": "INC-012", "fix": "Increase heartbeat"},
                scores=SimpleNamespace(semantic=0.56, keyword=6.7, final=0.92),
            ),
            SimpleNamespace(
                id="sample-relevant",
                text="Expired TLS certificate incident.",
                type="world",
                context="past_incident",
                document_id="sample-INC-005",
                metadata={"incident_id": "INC-005", "fix": "Renew cert"},
                scores=SimpleNamespace(semantic=0.86, keyword=19.3, final=1.0),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("SSLCertVerificationError certificate expired")

    assert note is None
    assert [r.document_id for r in recalled] == ["sample-INC-005"]


def test_relevance_filtering_keeps_relevant_observations_without_document_id():
    obs_high_sem = RecalledIncident(
        memory_id="obs-high-sem",
        text="An Ingress redirect rule blocked /.well-known/acme-challenge.",
        fact_type="observation",
        document_id=None,
        metadata={},
        semantic_score=0.73,
        keyword_score=None,
        final_score=0.94,
    )
    obs_combined = RecalledIncident(
        memory_id="obs-combined",
        text="Redis eviction policy allkeys-lru prevents OOM command failures.",
        fact_type="observation",
        document_id=None,
        metadata={},
        semantic_score=0.64,
        keyword_score=3.4,
        final_score=0.91,
    )
    obs_low = RecalledIncident(
        memory_id="obs-low",
        text="Completely unrelated observation.",
        fact_type="observation",
        document_id=None,
        metadata={},
        semantic_score=0.45,
        keyword_score=None,
        final_score=0.99,
    )

    assert is_relevant_recalled_memory(obs_high_sem) is True
    assert is_relevant_recalled_memory(obs_combined) is True
    assert is_relevant_recalled_memory(obs_low) is False

    kept = group_recalled_incidents([obs_low, obs_high_sem, obs_combined])
    assert [r.memory_id for r in kept] == ["obs-high-sem", "obs-combined"]


def test_relevance_filtering_drops_unrelated_confirmed_feedback_and_avoids_false_conflicts():
    queries_and_scores = [
        ("ssl.SSLCertVerificationError: certificate has expired", "sample-INC-005", "SSL cert expired", 0.58, None, 0.60, None),
        ("Database connection timeout: could not connect to PostgreSQL server.", "sample-INC-001", "PostgreSQL QueuePool timeout", 0.669, 1.29, 0.58, None),
        ("Temporary failure in name resolution while connecting to the application server.", "sample-INC-010", "CoreDNS intermittent socket.gaierror Name or service not known", 0.646, 4.34, 0.630, 1.71),
        ("401 Unauthorized: invalid or expired access token.", "sample-INC-009", "CORS middleware HTTP 401", 0.604, None, 0.583, None),
        ("CrashLoopBackOff: container repeatedly exits after starting.", "sample-INC-003", "Kubernetes Pod container OOMKilled", 0.651, 1.14, 0.603, None),
    ]
    for query_text, expected_doc, expected_body, fail_sem, fail_kw, ok_sem, ok_kw in queries_and_scores:
        fake = FakeHindsightClient()
        fake.next_recall_response = SimpleNamespace(
            results=[
                SimpleNamespace(
                    id="fb-fail",
                    text="Incident INC-ADD52C6B occurred due to Redis connection failed ECONNREFUSED 127.0.0.1:6379.",
                    type="world",
                    context="resolution_feedback_unsuccessful",
                    document_id="feedback-unsuccessful-1",
                    metadata={
                        "incident_id": "INC-ADD52C6B",
                        "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                        "outcome": "unsuccessful",
                    },
                    scores=SimpleNamespace(semantic=fail_sem, keyword=fail_kw, final=0.95),
                ),
                SimpleNamespace(
                    id="fb-ok",
                    text="Successful attempt on INC-ADD52C6B bound Redis 127.0.0.1:6379.",
                    type="experience",
                    context="resolution_feedback_successful",
                    document_id="feedback-successful-2",
                    metadata={
                        "incident_id": "INC-ADD52C6B",
                        "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                        "outcome": "successful",
                    },
                    scores=SimpleNamespace(semantic=ok_sem, keyword=ok_kw, final=0.92),
                ),
                SimpleNamespace(
                    id="sample-match",
                    text=expected_body,
                    type="world",
                    context="past_incident",
                    document_id=expected_doc,
                    metadata={"incident_id": expected_doc.replace("sample-", ""), "fix": "Relevant remediation"},
                    scores=SimpleNamespace(semantic=0.72, keyword=8.0, final=0.90),
                ),
            ],
            chunks={},
        )
        store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
        recalled, _ = store.recall_similar_incidents(query_text)

        assert [r.document_id for r in recalled] == [expected_doc]
        assert detect_conflicting_incidents(recalled) == set()


def test_relevance_filtering_preserves_relevant_confirmed_feedback_and_conflicting_outcomes():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="obs-noise",
                text="Unrelated low-relevance observation.",
                type="observation",
                document_id=None,
                metadata={},
                scores=SimpleNamespace(semantic=0.45, keyword=None, final=1.0),
            ),
            SimpleNamespace(
                id="fb-fail",
                text="Unsuccessful attempt on INC-ADD52C6B for Redis ECONNREFUSED.",
                type="world",
                context="resolution_feedback_unsuccessful",
                document_id="feedback-unsuccessful-1",
                metadata={
                    "incident_id": "INC-ADD52C6B",
                    "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                    "outcome": "unsuccessful",
                },
                scores=SimpleNamespace(semantic=0.87, keyword=8.6, final=0.90),
            ),
            SimpleNamespace(
                id="fb-ok",
                text="Successful attempt on INC-ADD52C6B for Redis ECONNREFUSED.",
                type="experience",
                context="resolution_feedback_successful",
                document_id="feedback-successful-2",
                metadata={
                    "incident_id": "INC-ADD52C6B",
                    "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                    "outcome": "successful",
                },
                scores=SimpleNamespace(semantic=0.90, keyword=5.1, final=0.88),
            ),
            SimpleNamespace(
                id="sample-inc2",
                text="Redis TTL noeviction OOM.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "fix": "Add TTL"},
                scores=SimpleNamespace(semantic=0.69, keyword=4.8, final=0.80),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, _ = store.recall_similar_incidents("Redis connection failed: ECONNREFUSED 127.0.0.1:6379")

    # Noise observation dropped; INC-ADD52C6B deduplicates into one entry ahead of INC-002 (OOM)
    # while keeping both conflicting attempts separate inside outcome_history.
    assert [r.metadata.get("incident_id") for r in recalled] == [
        "INC-ADD52C6B",
        "INC-002",
    ]
    assert [(a.document_id, a.outcome) for a in get_outcome_attempts(recalled[0])] == [
        ("feedback-unsuccessful-1", "unsuccessful"),
        ("feedback-successful-2", "successful"),
    ]
    assert detect_conflicting_incidents(recalled) == {"INC-ADD52C6B"}


def test_relevance_ranking_outranks_unconfirmed_saved_fix_when_clearly_more_relevant():
    items = [
        RecalledIncident(
            memory_id="saved-low",
            text="PaymentService ERR-PX77 upstream handshake failed after cert rotation",
            fact_type="world",
            context="resolved_incident",
            document_id="resolved-6a0918dd32cd",
            metadata={"incident_id": "resolved-6a0918dd32cd", "source": "user_resolved", "fix": "Update certs"},
            semantic_score=0.723,
            keyword_score=1.82,
        ),
        RecalledIncident(
            memory_id="sample-high",
            text="Nginx 502 Bad Gateway upstream timeout",
            fact_type="world",
            context="past_incident",
            document_id="sample-INC-004",
            metadata={"incident_id": "INC-004", "fix": "Increase Gunicorn timeout"},
            semantic_score=0.786,
            keyword_score=21.25,
        ),
    ]
    ranked = group_recalled_incidents(items, query="502 Bad Gateway: upstream server returned an invalid response.")
    assert [r.document_id for r in ranked] == ["sample-INC-004", "resolved-6a0918dd32cd"]


def test_redis_connection_timeout_filters_unrelated_dedupes_conflicts_and_prioritizes_connectivity():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-postgres",
                text="Incident INC-001 occurred due to sqlalchemy.exc.TimeoutError: PostgreSQL connection pool exhausted.",
                type="world",
                context="past_incident",
                document_id="sample-INC-001",
                metadata={"incident_id": "INC-001", "error": "sqlalchemy.exc.TimeoutError: QueuePool limit reached, timeout 30.00", "fix": "Use session context manager"},
                scores=SimpleNamespace(semantic=0.696, keyword=8.31, final=0.95),
            ),
            SimpleNamespace(
                id="m-nginx",
                text="Incident INC-004 occurred due to Nginx 502 Bad Gateway upstream timeout.",
                type="world",
                context="past_incident",
                document_id="sample-INC-004",
                metadata={"incident_id": "INC-004", "error": "nginx: upstream prematurely closed connection (502 Bad Gateway)", "fix": "Increase Gunicorn timeout"},
                scores=SimpleNamespace(semantic=0.682, keyword=5.62, final=0.90),
            ),
            SimpleNamespace(
                id="m-uvicorn",
                text="Incident INC-008 occurred where uvicorn /healthz timed out under load.",
                type="world",
                context="past_incident",
                document_id="sample-INC-008",
                metadata={"incident_id": "INC-008", "error": "uvicorn health check /healthz timed out under load", "fix": "Use httpx.AsyncClient"},
                scores=SimpleNamespace(semantic=0.646, keyword=5.95, final=0.88),
            ),
            SimpleNamespace(
                id="m-rabbitmq",
                text="Remediation for INC-012 involves setting broker_heartbeat=0 for RabbitMQ.",
                type="world",
                context="past_incident",
                document_id="sample-INC-012",
                metadata={"incident_id": "INC-012", "error": "kombu.exceptions.OperationalError: RabbitMQ missed heartbeats", "fix": "Configure broker_heartbeat"},
                scores=SimpleNamespace(semantic=None, keyword=None, reranker=None, final=0.708),
            ),
            SimpleNamespace(
                id="m-pay-doc",
                text="PaymentService experienced checkout request timeouts with error ERR-PX77 upstream handshake failed.",
                type="world",
                context="resolved_incident",
                document_id="resolved-6a0918dd32cd",
                metadata={"incident_id": "resolved-6a0918dd32cd", "source": "user_resolved", "error": "PaymentService ERR-PX77", "fix": "Update certs"},
                scores=SimpleNamespace(semantic=0.693, keyword=1.82, final=0.87),
            ),
            SimpleNamespace(
                id="m-pay-obs",
                text="PaymentService experienced checkout request timeouts with error ERR-PX77 upstream handshake failed.",
                type="observation",
                document_id=None,
                metadata={},
                scores=SimpleNamespace(semantic=0.722, keyword=1.72, final=0.86),
            ),
            SimpleNamespace(
                id="m-oom",
                text="Incident INC-002 occurred due to Redis memory exhaustion (maxmemory).",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "error": "redis.exceptions.ResponseError: OOM command not allowed when used memory > 'maxmemory'", "fix": "Add TTL and allkeys-lru"},
                scores=SimpleNamespace(semantic=0.71, keyword=6.5, final=0.85),
            ),
            SimpleNamespace(
                id="m-redis-fail",
                text="Attempted remediation for INC-ADD52C6B Redis ECONNREFUSED 127.0.0.1:6379 was unsuccessful.",
                type="world",
                context="resolution_feedback_unsuccessful",
                document_id="feedback-unsuccessful-928442bf83e9",
                outcome_timestamp="2026-12-16T16:59:40Z",
                metadata={"incident_id": "INC-ADD52C6B", "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379", "attempted_solution": "Check redis status", "outcome": "unsuccessful", "outcome_timestamp": "2026-12-16T16:59:40Z"},
                scores=SimpleNamespace(semantic=0.729, keyword=2.38, final=0.98),
            ),
            SimpleNamespace(
                id="m-redis-ok",
                text="Incident INC-ADD52C6B Redis ECONNREFUSED 127.0.0.1:6379 was resolved.",
                type="world",
                context="resolution_feedback_successful",
                document_id="feedback-successful-c279cae528a4",
                outcome_timestamp="2026-12-16T17:17:24Z",
                metadata={"incident_id": "INC-ADD52C6B", "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379", "attempted_solution": "Start redis and verify bind", "outcome": "successful", "outcome_timestamp": "2026-12-16T17:17:24Z"},
                scores=SimpleNamespace(semantic=0.735, keyword=0.55, final=0.99),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, _ = store.recall_similar_incidents("Redis connection timeout")

    # All unrelated non-Redis incidents (Postgres, Nginx, Uvicorn, RabbitMQ, PaymentService) excluded;
    # INC-ADD52C6B deduplicated into a single incident card and prioritized ahead of Redis OOM (INC-002).
    assert [r.metadata.get("incident_id") for r in recalled] == ["INC-ADD52C6B", "INC-002"]
    assert has_conflicting_outcomes(recalled[0]) is True
    assert get_incident_outcome(recalled[0]) is None
    assert len(get_outcome_attempts(recalled[0])) == 2
    assert detect_conflicting_incidents(recalled) == {"INC-ADD52C6B"}


def test_malformed_recall_response_and_nan_scores_handled_safely():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            None,
            SimpleNamespace(
                id="m-bad",
                text="",
                type="world",
                metadata=["not", "a", "dict"],
                entities="not-a-list",
                scores=SimpleNamespace(semantic="NaN", keyword="inf", reranker="oops", final=None),
            ),
            SimpleNamespace(
                id="m-valid",
                text="Nginx upstream 502 Bad Gateway due to socket timeout.",
                type="world",
                context="past_incident",
                document_id="sample-INC-004",
                chunk_id="chunk-not-dict",
                metadata={"incident_id": "INC-004", "error": "502 Bad Gateway", "fix": "Check upstream"},
                scores=SimpleNamespace(semantic=0.81, keyword=4.2, reranker=None, final=0.84),
            ),
        ],
        chunks=["unexpected-list-instead-of-dict"],
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, note = store.recall_similar_incidents("502 Bad Gateway: upstream server returned invalid response")

    assert note is None
    assert len(recalled) == 1
    assert recalled[0].metadata["incident_id"] == "INC-004"
    assert recalled[0].chunk_text is None


def test_disjoint_failure_mode_filters_low_semantic_postgres_pool_from_postgres_auth():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-pg-pool",
                text="INC-001 SQLAlchemy QueuePool limit exceeded connecting to PostgreSQL.",
                type="world",
                context="past_incident",
                document_id="sample-INC-001",
                metadata={
                    "incident_id": "INC-001",
                    "error": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
                    "fix": "Increase pool_size and max_overflow",
                },
                scores=SimpleNamespace(semantic=0.64, keyword=3.1, reranker=None, final=0.72),
            ),
            SimpleNamespace(
                id="m-pg-auth",
                text="INC-019 PostgreSQL password authentication failed for user app_user.",
                type="world",
                context="past_incident",
                document_id="sample-INC-019",
                metadata={
                    "incident_id": "INC-019",
                    "error": "FATAL: password authentication failed for user app_user",
                    "fix": "Verify pg_hba.conf and user password",
                },
                scores=SimpleNamespace(semantic=0.79, keyword=5.4, reranker=None, final=0.88),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, _ = store.recall_similar_incidents(
        "PostgreSQL authentication failed for user application_user"
    )

    assert [r.metadata["incident_id"] for r in recalled] == ["INC-019"]
    assert not any(r.metadata.get("incident_id") == "INC-001" for r in recalled)


def test_redis_timeout_vs_econnrefused_symptom_matching_and_scoring():
    from hindsight_store import _mode_alignment_adjustment

    query = "Redis connection timeout while connecting to 127.0.0.1:6379"
    rec_timeout = RecalledIncident(
        memory_id="m-timeout",
        text="Redis socket timeout on 127.0.0.1:6379 under packet loss.",
        fact_type="world",
        context="past_incident",
        document_id="sample-INC-TMO",
        metadata={"incident_id": "INC-TMO", "error": "Redis connection timeout"},
        semantic_score=0.78,
        keyword_score=3.5,
    )
    rec_refused = RecalledIncident(
        memory_id="m-refused",
        text="INC-ADD52C6B Redis connection failed: ECONNREFUSED 127.0.0.1:6379.",
        fact_type="world",
        context="resolution_feedback_unsuccessful",
        document_id="feedback-unsuccessful-1",
        outcome="unsuccessful",
        metadata={"incident_id": "INC-ADD52C6B", "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379"},
        semantic_score=0.78,
        keyword_score=3.5,
    )
    rec_oom = RecalledIncident(
        memory_id="m-oom",
        text="INC-002 Redis OOM maxmemory exhausted.",
        fact_type="world",
        context="past_incident",
        document_id="sample-INC-002",
        metadata={"incident_id": "INC-002", "error": "Redis OOM command not allowed when used memory > maxmemory"},
        semantic_score=0.78,
        keyword_score=3.5,
    )

    assert classify_symptom_match(query, rec_timeout) == "exact"
    assert classify_symptom_match(query, rec_refused) == "related_connectivity"
    assert classify_symptom_match(query, rec_oom) == "different_mode"

    # Timeout exact match boosted (+0.08), ECONNREFUSED penalized (-0.03), OOM penalized deeper (-0.12)
    assert _mode_alignment_adjustment(query, rec_timeout) > 0
    assert _mode_alignment_adjustment(query, rec_refused) < 0
    assert _mode_alignment_adjustment(query, rec_oom) < _mode_alignment_adjustment(query, rec_refused)

    ranked = group_recalled_incidents([rec_oom, rec_refused, rec_timeout], query=query)
    assert [r.metadata["incident_id"] for r in ranked] == ["INC-TMO", "INC-ADD52C6B", "INC-002"]

    desc = describe_symptom_match(query, rec_refused)
    assert "not an exact match" in desc.lower()
    assert "econnrefused" in desc.lower() and "timeout" in desc.lower()


def test_redis_query_rejects_unrelated_payment_service_and_preserves_redis():
    fake = FakeHindsightClient()
    fake.next_recall_response = SimpleNamespace(
        results=[
            SimpleNamespace(
                id="m-pay-doc",
                text="PaymentService experienced checkout request timeouts with error ERR-PX77 upstream handshake failed.",
                type="world",
                context="resolved_incident",
                document_id="resolved-6a0918dd32cd",
                metadata={
                    "incident_id": "resolved-6a0918dd32cd",
                    "source": "user_resolved",
                    "error": "PaymentService checkout timeouts ERR-PX77",
                    "fix": "Rotate TLS bundle and restart PaymentService",
                },
                scores=SimpleNamespace(semantic=0.81, keyword=4.5, reranker=None, final=0.92),
            ),
            SimpleNamespace(
                id="m-pay-obs",
                text="PaymentService connection timeouts during checkout gateway call.",
                type="observation",
                document_id=None,
                metadata={},
                scores=SimpleNamespace(semantic=0.79, keyword=3.2, reranker=None, final=0.90),
            ),
            SimpleNamespace(
                id="m-redis-conn",
                text="INC-ADD52C6B Redis connection failed: ECONNREFUSED 127.0.0.1:6379.",
                type="world",
                context="resolution_feedback_unsuccessful",
                document_id="feedback-unsuccessful-928442bf83e9",
                outcome="unsuccessful",
                metadata={
                    "incident_id": "INC-ADD52C6B",
                    "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                    "attempted_solution": "Verify Redis status",
                    "outcome": "unsuccessful",
                },
                scores=SimpleNamespace(semantic=0.76, keyword=4.0, reranker=None, final=0.89),
            ),
            SimpleNamespace(
                id="m-redis-oom",
                text="INC-002 Redis maxmemory limit reached.",
                type="world",
                context="past_incident",
                document_id="sample-INC-002",
                metadata={"incident_id": "INC-002", "error": "Redis OOM", "fix": "Add key TTL"},
                scores=SimpleNamespace(semantic=0.69, keyword=3.6, reranker=None, final=0.80),
            ),
        ],
        chunks={},
    )
    store = IncidentMemoryStore(api_key="hs_key", client_factory=lambda **kw: fake)
    recalled, _ = store.recall_similar_incidents("Redis connection timeout while connecting to 127.0.0.1:6379")

    recalled_ids = [r.metadata.get("incident_id") or r.document_id for r in recalled]
    assert recalled_ids == ["INC-ADD52C6B", "INC-002"]
    assert not any("PaymentService" in (r.text or "") for r in recalled)
