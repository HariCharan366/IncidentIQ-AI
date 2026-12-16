from types import SimpleNamespace

import aiohttp
import pytest
from hindsight_client_api import exceptions as hindsight_exceptions

from hindsight_store import (
    DEFAULT_HINDSIGHT_BANK_ID,
    DEFAULT_HINDSIGHT_BASE_URL,
    HindsightStoreError,
    IncidentMemoryStore,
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
    # 5 raw facts across 3 unique incidents
    assert len(recalled) == 3
    # Relevant saved fix listed first, sample second, irrelevant saved fix stays last
    assert [r.document_id for r in recalled] == [
        "resolved-abc123",
        "sample-INC-002",
        "resolved-tf999",
    ]
    assert recalled[0].is_saved_fix is True
    assert len(recalled[0].matched_facts) == 2
    assert len(recalled[1].matched_facts) == 2
    # Idempotency check
    from hindsight_store import group_recalled_incidents
    assert [r.document_id for r in group_recalled_incidents(recalled)] == [
        "resolved-abc123",
        "sample-INC-002",
        "resolved-tf999",
    ]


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
