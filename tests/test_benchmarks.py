"""End-to-end automated verification of the 11 mandatory IncidentIQ-AI benchmarks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent import (
    CONFLICTING_OUTCOME_STATEMENT,
    UNKNOWN_FAILURE_REASON_STATEMENT,
    IncidentResponseAgent,
    IncidentSuggestion,
)
from hindsight_store import (
    IncidentMemoryStore,
    RecalledIncident,
    get_incident_outcome,
    group_recalled_incidents,
    has_conflicting_outcomes,
)


def _corpus_raw_results() -> list[SimpleNamespace]:
    """Mixed synthetic recall corpus matching real sample/feedback archetypes."""
    return [
        SimpleNamespace(
            id="r-redis-fail",
            text="INC-ADD52C6B Redis connection failed: ECONNREFUSED 127.0.0.1:6379 remediation failed.",
            type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "root_cause": "Redis daemon not running",
                "attempted_solution": "Start redis and verify bind",
                "outcome": "unsuccessful",
                "outcome_timestamp": "2026-12-16T16:59:40Z",
            },
            scores=SimpleNamespace(semantic=0.80, keyword=4.5, reranker=None, final=0.92),
        ),
        SimpleNamespace(
            id="r-redis-ok",
            text="INC-ADD52C6B Redis connection failed: ECONNREFUSED 127.0.0.1:6379 was resolved.",
            type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "root_cause": "Redis daemon not running",
                "attempted_solution": "Start redis and verify bind",
                "outcome": "successful",
                "outcome_timestamp": "2026-12-16T17:17:24Z",
            },
            scores=SimpleNamespace(semantic=0.82, keyword=4.2, reranker=None, final=0.94),
        ),
        SimpleNamespace(
            id="r-redis-oom",
            text="INC-002 redis.exceptions.ResponseError: OOM command not allowed when used memory > 'maxmemory'.",
            type="world",
            context="past_incident",
            document_id="sample-INC-002",
            metadata={
                "incident_id": "INC-002",
                "error": "redis.exceptions.ResponseError: OOM command not allowed when used memory > 'maxmemory'",
                "root_cause": "Redis keys cached without TTL and noeviction policy active.",
                "fix": "Set volatile/allkeys-lru policy and add TTLs",
            },
            scores=SimpleNamespace(semantic=0.73, keyword=4.0, reranker=None, final=0.81),
        ),
        SimpleNamespace(
            id="r-pg-pool",
            text="INC-001 sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached connecting to PostgreSQL.",
            type="world",
            context="past_incident",
            document_id="sample-INC-001",
            metadata={
                "incident_id": "INC-001",
                "error": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
                "root_cause": "SQLAlchemy connection pool exhausted under high traffic.",
                "fix": "Increase pool_size/max_overflow and check pg_stat_activity",
            },
            scores=SimpleNamespace(semantic=0.74, keyword=3.8, reranker=None, final=0.82),
        ),
        SimpleNamespace(
            id="r-nginx-502",
            text="INC-004 502 Bad Gateway: nginx connect() failed upstream gunicorn.sock.",
            type="world",
            context="past_incident",
            document_id="sample-INC-004",
            metadata={
                "incident_id": "INC-004",
                "error": "connect() to unix:/run/gunicorn.sock failed 502 Bad Gateway",
                "root_cause": "Gunicorn workers crashed leaving Nginx upstream unreachable.",
                "fix": "Check gunicorn status and socket permissions",
            },
            scores=SimpleNamespace(semantic=0.75, keyword=4.1, reranker=None, final=0.84),
        ),
        SimpleNamespace(
            id="r-uvicorn-loop",
            text="INC-008 FastAPI Uvicorn event loop blocked by synchronous requests.post and time.sleep calls.",
            type="world",
            context="past_incident",
            document_id="sample-INC-008",
            metadata={
                "incident_id": "INC-008",
                "error": "Uvicorn worker unresponsive due to synchronous blocking in async endpoint",
                "root_cause": "Blocking I/O inside asyncio event loop stalls health checks.",
                "fix": "Replace blocking calls with httpx.AsyncClient and asyncio.sleep",
            },
            scores=SimpleNamespace(semantic=0.74, keyword=4.3, reranker=None, final=0.83),
        ),
        SimpleNamespace(
            id="r-rabbitmq",
            text="INC-012 kombu.exceptions.OperationalError: RabbitMQ missed heartbeats from client.",
            type="world",
            context="past_incident",
            document_id="sample-INC-012",
            metadata={
                "incident_id": "INC-012",
                "error": "kombu.exceptions.OperationalError: RabbitMQ missed heartbeats",
                "root_cause": "Long synchronous tasks blocked AMQP heartbeat thread.",
                "fix": "Configure broker_heartbeat and inspect queue consumers",
            },
            scores=SimpleNamespace(semantic=0.75, keyword=4.2, reranker=None, final=0.83),
        ),
        SimpleNamespace(
            id="r-k8s-dns",
            text="INC-005 Kubernetes pod DNS lookup failed: Temporary failure in name resolution due to CoreDNS saturation.",
            type="world",
            context="past_incident",
            document_id="sample-INC-005",
            metadata={
                "incident_id": "INC-005",
                "error": "Kubernetes CoreDNS Temporary failure in name resolution",
                "root_cause": "CoreDNS pods throttled or CrashLoopBackOff.",
                "fix": "Inspect CoreDNS pods and kube-dns service endpoints",
            },
            scores=SimpleNamespace(semantic=0.76, keyword=4.4, reranker=None, final=0.85),
        ),
        SimpleNamespace(
            id="r-auth-401",
            text="INC-011 HTTP 401 Unauthorized: invalid or expired JWT access token.",
            type="world",
            context="past_incident",
            document_id="sample-INC-011",
            metadata={
                "incident_id": "INC-011",
                "error": "401 Unauthorized: invalid or expired access token",
                "root_cause": "Clock skew or stale signing key caused token rejection.",
                "fix": "Inspect token expiry/clock skew without disabling auth",
            },
            scores=SimpleNamespace(semantic=0.77, keyword=4.1, reranker=None, final=0.86),
        ),
        SimpleNamespace(
            id="r-ssl-cert",
            text="INC-003 ssl.SSLCertVerificationError: certificate has expired during TLS handshake.",
            type="world",
            context="past_incident",
            document_id="sample-INC-003",
            metadata={
                "incident_id": "INC-003",
                "error": "ssl.SSLCertVerificationError: certificate has expired",
                "root_cause": "TLS certificate expired and auto-renewal did not reload proxy.",
                "fix": "Inspect certificate chain with openssl s_client and renew certificate",
            },
            scores=SimpleNamespace(semantic=0.79, keyword=4.6, reranker=None, final=0.88),
        ),
    ]


class BenchmarkRecallFakeClient:
    def __init__(self, raw_results: list[SimpleNamespace]):
        self.raw_results = raw_results

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def create_bank(self, **kwargs):
        return SimpleNamespace(bank_id=kwargs["bank_id"])

    def recall(self, **kwargs):
        query = (kwargs.get("query") or "").lower()
        # Simulate noisy semantic neighbors from a real vector search alongside strong matches
        scored: list[SimpleNamespace] = []
        for item in self.raw_results:
            item_text = (item.text + " " + " ".join(str(v) for v in item.metadata.values())).lower()
            query_tokens = [t for t in query.replace(":", " ").split() if len(t) >= 3]
            hits = sum(1 for tok in query_tokens if tok in item_text)
            if hits > 0:
                sem = min(0.89, 0.72 + hits * 0.03)
                kw = float(hits * 2.1)
            else:
                # Noisy neighbor that should be rejected by relevance gate
                sem = 0.64
                kw = 0.0
            scored.append(
                SimpleNamespace(
                    id=item.id,
                    text=item.text,
                    type=item.type,
                    context=item.context,
                    document_id=item.document_id,
                    outcome_timestamp=getattr(item, "outcome_timestamp", None),
                    metadata=dict(item.metadata),
                    scores=SimpleNamespace(semantic=sem, keyword=kw, reranker=None, final=sem),
                )
            )
        return SimpleNamespace(results=scored, chunks={})


BENCHMARK_CASES = [
    pytest.param(
        "Redis connection timeout while connecting to 127.0.0.1:6379",
        "INC-ADD52C6B",
        {"INC-001", "INC-004", "INC-008", "INC-012", "INC-011", "INC-003"},
        "Check Redis connectivity:\n```bash\nredis-cli -h 127.0.0.1 -p 6379 ping\n```",
        id="01-redis-connection-timeout",
    ),
    pytest.param(
        "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
        "INC-ADD52C6B",
        {"INC-001", "INC-004", "INC-008", "INC-012", "INC-011", "INC-003"},
        "Verify Redis daemon status:\n```bash\nsystemctl status redis\n```",
        id="02-redis-connection-refused",
    ),
    pytest.param(
        "redis.exceptions.ResponseError: OOM command not allowed when used memory > 'maxmemory'",
        "INC-002",
        {"INC-001", "INC-004", "INC-008", "INC-012", "INC-011", "INC-003"},
        "Inspect Redis memory stats:\n```bash\nredis-cli info memory\n```",
        id="03-redis-out-of-memory",
    ),
    pytest.param(
        "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached connecting to PostgreSQL",
        "INC-001",
        {"INC-ADD52C6B", "INC-004", "INC-008", "INC-012", "INC-011", "INC-003"},
        "Inspect active PostgreSQL connections:\n```sql\nSELECT state, count(*) FROM pg_stat_activity GROUP BY state;\n```",
        id="04-postgresql-pool-exhaustion",
    ),
    pytest.param(
        "502 Bad Gateway: nginx upstream server returned invalid response from gunicorn",
        "INC-004",
        {"INC-ADD52C6B", "INC-001", "INC-008", "INC-012", "INC-011", "INC-003"},
        "Check Nginx and upstream logs:\n```bash\nsystemctl status nginx gunicorn\n```",
        id="05-nginx-502-bad-gateway",
    ),
    pytest.param(
        "FastAPI Uvicorn worker blocked in async event loop due to synchronous sleep",
        "INC-008",
        {"INC-ADD52C6B", "INC-001", "INC-004", "INC-012", "INC-011", "INC-003"},
        "Inspect blocking calls in async routes and verify worker logs:\n```bash\njournalctl -u uvicorn -n 50\n```",
        id="06-uvicorn-event-loop-blocking",
    ),
    pytest.param(
        "kombu.exceptions.OperationalError: RabbitMQ missed heartbeats",
        "INC-012",
        {"INC-ADD52C6B", "INC-001", "INC-004", "INC-008", "INC-011", "INC-003"},
        "Check RabbitMQ status and consumers:\n```bash\nsystemctl status rabbitmq-server\n```",
        id="07-rabbitmq-heartbeat-failure",
    ),
    pytest.param(
        "Kubernetes pod Temporary failure in name resolution via CoreDNS",
        "INC-005",
        {"INC-ADD52C6B", "INC-001", "INC-004", "INC-008", "INC-012", "INC-003"},
        "Inspect CoreDNS pods and endpoints:\n```bash\nkubectl get pods -n kube-system -l k8s-app=kube-dns\n```",
        id="08-kubernetes-dns-failure",
    ),
    pytest.param(
        "401 Unauthorized: invalid or expired JWT access token",
        "INC-011",
        {"INC-ADD52C6B", "INC-001", "INC-004", "INC-008", "INC-012", "INC-003"},
        "Check clock skew and token issuer metadata:\n```bash\ntimedatectl status\n```",
        id="09-authentication-failure",
    ),
    pytest.param(
        "ssl.SSLCertVerificationError: certificate has expired during TLS handshake",
        "INC-003",
        {"INC-ADD52C6B", "INC-001", "INC-004", "INC-008", "INC-012", "INC-011"},
        "Check peer certificate dates:\n```bash\nopenssl s_client -connect localhost:443 -servername localhost\n```",
        id="10-ssl-certificate-failure",
    ),
    pytest.param(
        "Proprietary FPGA PCIe DMA descriptor ring parity mismatch in board-rev7",
        None,
        {
            "INC-ADD52C6B",
            "INC-001",
            "INC-002",
            "INC-003",
            "INC-004",
            "INC-005",
            "INC-008",
            "INC-011",
            "INC-012",
        },
        "Inspect kernel driver dmesg output:\n```bash\ndmesg | tail -n 50\n```",
        id="11-completely-unrelated-incident",
    ),
]


class _BenchmarkFakeGroqClient:
    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_text))]
        )


@pytest.mark.parametrize(
    ("query", "expected_top_id", "excluded_ids", "diag_step"),
    BENCHMARK_CASES,
)
def test_eleven_benchmarks_recall_agent_and_ui_consistency(
    query: str,
    expected_top_id: str | None,
    excluded_ids: set[str],
    diag_step: str,
):
    store = IncidentMemoryStore(
        api_key="hs_key",
        client_factory=lambda **kw: BenchmarkRecallFakeClient(_corpus_raw_results()),
    )
    recalled, recall_note = store.recall_similar_incidents(query)
    recalled_ids = [
        m.metadata.get("incident_id") or m.document_id or m.memory_id for m in recalled
    ]

    if expected_top_id is None:
        assert recalled == []
    else:
        assert recalled_ids
        assert recalled_ids[0] == expected_top_id
        for bad_id in excluded_ids:
            assert bad_id not in recalled_ids

    if expected_top_id == "INC-ADD52C6B":
        assert recalled_ids.count("INC-ADD52C6B") == 1
        assert has_conflicting_outcomes(recalled[0]) is True
        assert get_incident_outcome(recalled[0]) is None

    fake_reply = json.dumps(
        {
            "root_cause": f"Hypothesized cause for {query[:40]}.",
            "suggested_fix": f"1. {diag_step}",
            "ai_hypotheses": "AI hypothesis subject to diagnostic verification.",
            "unknown_information": "Runtime configuration values in target environment.",
            "notes": "Grounded strictly in retrieved incidents.",
        }
    )
    agent = IncidentResponseAgent(
        api_key="gsk_test",
        client_factory=lambda **kw: _BenchmarkFakeGroqClient(fake_reply),
    )

    suggestion = agent.suggest_fix(query, recalled, use_memory=True)
    assert isinstance(suggestion, IncidentSuggestion)
    assert suggestion.recalled_count == len(group_recalled_incidents(recalled, query=query))
    assert "```" in suggestion.suggested_fix
    for bad_id in excluded_ids:
        assert bad_id not in suggestion.historical_facts

    if expected_top_id == "INC-ADD52C6B":
        assert CONFLICTING_OUTCOME_STATEMENT in suggestion.notes
        assert UNKNOWN_FAILURE_REASON_STATEMENT in suggestion.notes
    if expected_top_id is None:
        assert "No historical Hindsight records were used" in suggestion.historical_facts

    # Verify Streamlit UI end-to-end with the same store & agent
    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py")
    at.session_state["_memory_store"] = store
    at.session_state["_agent"] = agent
    at.run()

    at.text_area(key="error_input").set_value(query).run()
    at.button(key="analyze_btn").click().run()

    all_ui_text = "\n".join(
        [m.value for m in at.markdown]
        + [i.value for i in at.info]
        + [w.value for w in at.warning]
    )
    if expected_top_id is not None:
        assert expected_top_id in all_ui_text
        assert len(at.expander) == 1
        assert at.expander[0].label == f"Recalled Similar Incidents ({len(recalled)})"
    else:
        assert recall_note is None
        assert len(at.expander) == 0
        assert any("did not return any matching past incidents" in i.value for i in at.info)
    for bad_id in excluded_ids:
        assert bad_id not in all_ui_text
