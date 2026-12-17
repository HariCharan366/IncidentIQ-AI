from types import SimpleNamespace

import groq
import httpx
import pytest

from agent import (
    BLOCKED_UNSAFE_COMMAND_PLACEHOLDER,
    CONFLICTING_OUTCOME_STATEMENT,
    GROQ_MODEL,
    MAX_INPUT_ERROR_CHARS,
    OBSERVATION_CONFLICT_STATEMENT,
    STATE_CHANGING_STEP_NOTE,
    UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT,
    UNKNOWN_FAILURE_REASON_STATEMENT,
    GroqAgentError,
    IncidentResponseAgent,
    detect_unsafe_historical_commands,
    format_recalled_context,
    format_suggested_fix,
    format_unsafe_historical_preview,
    sanitize_historical_solution,
)
from hindsight_store import RecalledIncident


class FakeGroqClient:
    def __init__(self, reply_text: str = "", raise_exc: Exception | None = None):
        self.reply_text = reply_text
        self.raise_exc = raise_exc
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc:
            raise self.raise_exc
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.reply_text)
                )
            ]
        )


def test_missing_groq_api_key_raises_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    agent = IncidentResponseAgent(api_key="")
    with pytest.raises(GroqAgentError, match="GROQ_API_KEY is missing"):
        agent.suggest_fix("Connection refused")


def test_suggest_fix_with_memory_uses_gpt_oss_120b_and_parses_json():
    reply = (
        '{"root_cause": "Missing Redis TTLs and noeviction policy.", '
        '"suggested_fix": "Set ex=3600 on keys and use allkeys-lru.", '
        '"notes": "Matched INC-002."}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m1",
            text="Redis OOM occurs when keys have no TTL.",
            fact_type="world",
            document_id="sample-INC-002",
            metadata={"incident_id": "INC-002", "fix": "Add TTLs"},
            chunk_text="Incident ID: INC-002\nError: Redis OOM\nFix: Add TTLs",
        )
    ]

    result = agent.suggest_fix("redis OOM command not allowed", memories, use_memory=True)
    assert result.model == GROQ_MODEL == "openai/gpt-oss-120b"
    assert result.used_memory is True
    assert result.recalled_count == 1
    assert "Redis TTLs" in result.root_cause
    assert "allkeys-lru" in result.suggested_fix
    assert "INC-002" in result.notes

    sent = fake.calls[0]
    assert sent["model"] == "openai/gpt-oss-120b"
    user_msg = sent["messages"][1]["content"]
    assert "INC-002" in user_msg
    assert "Recalled Past Incidents" in user_msg


def test_suggest_fix_memory_off_excludes_memories():
    reply = '```json\n{"root_cause": "Out of memory", "suggested_fix": "Increase memory", "notes": ""}\n```'
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m1",
            text="Secret past incident should not be sent",
            fact_type="world",
        )
    ]

    result = agent.suggest_fix("OOM error", memories, use_memory=False)
    assert result.used_memory is False
    assert result.recalled_count == 0
    assert result.root_cause == "Out of memory"
    user_msg = fake.calls[0]["messages"][1]["content"]
    assert "Secret past incident" not in user_msg
    assert "Memory is disabled" in user_msg


def test_suggest_fix_falls_back_cleanly_on_non_json():
    fake = FakeGroqClient(reply_text="Restart the worker and inspect logs.")
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)

    result = agent.suggest_fix("Worker stalled", [], use_memory=False)
    assert "Restart the worker" in result.suggested_fix


def test_groq_auth_and_rate_limit_errors_handled():
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    fake_auth = FakeGroqClient(
        raise_exc=groq.AuthenticationError("Invalid API key", response=resp_401, body=None)
    )
    agent_auth = IncidentResponseAgent(api_key="bad", client_factory=lambda **kw: fake_auth)
    with pytest.raises(GroqAgentError, match="authentication failed"):
        agent_auth.suggest_fix("error", [], use_memory=False)

    resp_429 = httpx.Response(429, request=req)
    fake_rate = FakeGroqClient(
        raise_exc=groq.RateLimitError("Too many requests", response=resp_429, body=None)
    )
    agent_rate = IncidentResponseAgent(api_key="ok", client_factory=lambda **kw: fake_rate)
    with pytest.raises(GroqAgentError, match="rate limit"):
        agent_rate.suggest_fix("error", [], use_memory=False)


def test_suggested_fix_formats_list_and_commands_as_numbered_markdown():
    reply = (
        '{"root_cause": "Disk full in /var/lib/docker.", '
        '"suggested_fix": ['
        '"1. Remove unused Docker data: `docker system prune -af --volumes`", '
        '"2. Restart Docker daemon:\\nsystemctl restart docker"'
        '], "notes": "Matched INC-015."}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    result = agent.suggest_fix("no space left on device", [], use_memory=False)

    assert "['" not in result.suggested_fix
    assert "\\n" not in result.suggested_fix
    assert "1. Remove unused Docker data:" in result.suggested_fix
    assert "2. Restart Docker daemon:" in result.suggested_fix
    assert "```bash\n   docker system prune -af --volumes\n   ```" in result.suggested_fix
    assert "```bash\n   systemctl restart docker\n   ```" in result.suggested_fix
    assert format_suggested_fix(result.suggested_fix) == result.suggested_fix


def test_suggested_fix_parses_stringified_python_list():
    raw_list_str = "['1. Check pods:\\nkubectl get pods -A', '2. Scale CoreDNS: `kubectl scale deploy/coredns --replicas=3`']"
    formatted = format_suggested_fix(raw_list_str)
    assert "['" not in formatted
    assert "\\n" not in formatted
    assert "1. Check pods:" in formatted
    assert "```bash\n   kubectl get pods -A\n   ```" in formatted
    assert "2. Scale CoreDNS:" in formatted
    assert "```bash\n   kubectl scale deploy/coredns --replicas=3\n   ```" in formatted
    assert format_suggested_fix(formatted) == formatted


def test_agent_prompt_handles_successful_and_unsuccessful_outcomes():
    reply = (
        '{"root_cause": "Redis keys lack TTLs.", '
        '"suggested_fix": "1. Enable `allkeys-lru` and add TTLs.", '
        '"notes": "Evidence from INC-S1 (successful); avoided INC-F1 (unsuccessful)."}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-ok",
            text="Setting allkeys-lru resolved Redis OOM.",
            fact_type="experience",
            context="resolution_feedback_successful",
            document_id="feedback-successful-1",
            outcome="successful",
            outcome_timestamp="2026-12-16T15:10:00Z",
            metadata={
                "incident_id": "INC-S1",
                "error": "Redis OOM",
                "root_cause": "Missing TTL",
                "attempted_solution": "CONFIG SET maxmemory-policy allkeys-lru",
                "outcome": "successful",
                "supporting_context": "mode=Memory ON",
            },
        ),
        RecalledIncident(
            memory_id="m-fail",
            text="Restarting pod failed to fix Redis OOM.",
            fact_type="experience",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-2",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T15:00:00Z",
            metadata={
                "incident_id": "INC-F1",
                "error": "Redis OOM",
                "root_cause": "Missing TTL",
                "attempted_solution": "Restart Redis container only",
                "outcome": "unsuccessful",
                "supporting_context": "mode=Memory OFF",
            },
        ),
    ]

    agent.suggest_fix("redis OOM command not allowed", memories, use_memory=True)
    system_msg = fake.calls[0]["messages"][0]["content"]
    user_msg = fake.calls[0]["messages"][1]["content"]

    assert "Never claim a solution is guaranteed to work" in system_msg
    assert "historical evidence" in system_msg.lower()
    assert "[HISTORICAL OUTCOME: SUCCESSFUL]" in user_msg
    assert "Previously Successful Solution: CONFIG SET maxmemory-policy allkeys-lru" in user_msg
    assert "[HISTORICAL OUTCOME: UNSUCCESSFUL - FAILED TO RESOLVE]" in user_msg
    assert "Failed Attempted Solution (DO NOT BLINDLY REPEAT): Restart Redis container only" in user_msg
    assert "do NOT blindly recommend a previously unsuccessful solution" in user_msg
    assert "explicitly stored facts" in system_msg.lower()
    assert "ai-generated hypotheses" in system_msg.lower()
    assert "unknown information" in system_msg.lower()
    assert UNKNOWN_FAILURE_REASON_STATEMENT in user_msg


def test_agent_strips_unsupported_historical_claims_and_states_unknown_failure_reason():
    hallucinated_reply = (
        '{"historical_facts": "The root cause was later found to be a mis-configured bind address in a container orchestration overlay network.", '
        '"ai_hypotheses": "Hypothesis: Redis maxmemory-policy noeviction may still be rejecting writes.", '
        '"unknown_information": "Current Redis config is unknown.", '
        '"root_cause": "Likely missing TTLs and noeviction policy.", '
        '"suggested_fix": "1. Inspect policy:\\nredis-cli CONFIG GET maxmemory-policy", '
        '"notes": "INC-F1 failed because of the bind address in the overlay network. Consider checking eviction settings."}'
    )
    fake = FakeGroqClient(reply_text=hallucinated_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-fail",
            text="Restarting pod failed to fix Redis OOM.",
            fact_type="experience",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-1",
            outcome="unsuccessful",
            metadata={
                "incident_id": "INC-F1",
                "error": "Redis OOM command not allowed",
                "root_cause": "Missing TTL",
                "attempted_solution": "Restart Redis container only",
                "outcome": "unsuccessful",
            },
        )
    ]

    result = agent.suggest_fix("redis OOM command not allowed", memories, use_memory=True)

    # Unsupported historical fabrication must never appear as stored fact or notes
    for field_val in (result.historical_facts, result.notes):
        assert "bind address" not in field_val.lower()
        assert "overlay network" not in field_val.lower()
        assert "was later found" not in field_val.lower()
        assert "failed because" not in field_val.lower()

    # Stored facts reflect strictly retrieved Hindsight record
    assert "INC-F1" in result.historical_facts
    assert "Restart Redis container only" in result.historical_facts
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.historical_facts
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.unknown_information
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.notes
    assert "Hypothesis:" in result.ai_hypotheses


def test_format_recalled_context_preserves_explicit_failure_reason_if_stored():
    memories = [
        RecalledIncident(
            memory_id="m-fail-2",
            text="Attempt failed due to read-only replica.",
            fact_type="experience",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-2",
            outcome="unsuccessful",
            metadata={
                "incident_id": "INC-F2",
                "error": "Write failed",
                "attempted_solution": "Retry write",
                "outcome": "unsuccessful",
                "failure_reason": "Target node was a read-only replica",
            },
        )
    ]
    ctx = format_recalled_context(memories)
    assert "Stored Failure Reason: Target node was a read-only replica" in ctx
    assert UNKNOWN_FAILURE_REASON_STATEMENT not in ctx


def test_agent_handles_conflicting_outcomes_without_claiming_verified_success():
    overconfident_reply = (
        '{"historical_facts": "INC-ADD52C6B was resolved.", '
        '"ai_hypotheses": "Hypothesis: Redis may be stopped or bound to another interface.", '
        '"unknown_information": "Current Redis state is unknown.", '
        '"root_cause": "Redis daemon not listening on 127.0.0.1:6379.", '
        '"suggested_fix": "1. Check Redis status:\\nsystemctl status redis", '
        '"notes": "INC-ADD52C6B is verified as successful and proven steps will fix the issue. Check port 6379."}'
    )
    fake = FakeGroqClient(reply_text=overconfident_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-ok",
            text="INC-ADD52C6B resolved after starting Redis.",
            fact_type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome="successful",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "root_cause": "Redis stopped",
                "attempted_solution": "systemctl start redis",
                "outcome": "successful",
                "outcome_timestamp": "2026-12-16T17:17:24Z",
            },
        ),
        RecalledIncident(
            memory_id="m-fail",
            text="INC-ADD52C6B remediation attempt failed.",
            fact_type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "root_cause": "Redis stopped",
                "attempted_solution": "systemctl start redis",
                "outcome": "unsuccessful",
                "outcome_timestamp": "2026-12-16T16:59:40Z",
            },
        ),
    ]

    result = agent.suggest_fix(
        "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
        memories,
        use_memory=True,
    )
    user_msg = fake.calls[0]["messages"][1]["content"]
    assert "[CONFLICTING OUTCOMES DETECTED FOR INC-ADD52C6B]" in user_msg
    assert "2026-12-16T17:17:24Z" in user_msg
    assert "2026-12-16T16:59:40Z" in user_msg

    # Must never claim verified as successful or proven when conflicting outcomes exist
    for text_val in (result.historical_facts, result.notes, result.ai_hypotheses, result.root_cause):
        assert "verified as successful" not in text_val.lower() or "cannot be claimed as verified as successful" in text_val.lower()
        assert "proven steps" not in text_val.lower()
        assert "confirmed successful" not in text_val.lower()

    assert "Successful Attempt (Conflicting Outcomes Exist)" in result.historical_facts
    assert "Unsuccessful Attempt (Conflicting Outcomes Exist)" in result.historical_facts
    assert CONFLICTING_OUTCOME_STATEMENT in result.historical_facts
    assert CONFLICTING_OUTCOME_STATEMENT in result.unknown_information
    assert CONFLICTING_OUTCOME_STATEMENT in result.notes
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.unknown_information


def test_unconfirmed_observation_is_reframed_and_separated_with_conflicting_feedback():
    reply_with_obs_claim = (
        '{"historical_facts": "Ignored.", '
        '"ai_hypotheses": "Hypothesis: Redis may not be running or listening on 127.0.0.1:6379.", '
        '"unknown_information": "Current Redis process status is unknown.", '
        '"root_cause": "Likely stopped Redis daemon or bind mismatch.", '
        '"suggested_fix": "1. Inspect service status:\\nsystemctl status redis", '
        '"notes": "Observation (ref=memory-3) confirms that verifying service status eventually resolved the issue. Verify port 6379 locally."}'
    )
    fake = FakeGroqClient(reply_text=reply_with_obs_claim)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-ok",
            text="INC-ADD52C6B was successfully resolved.",
            fact_type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome="successful",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "systemctl start redis",
                "outcome": "successful",
                "outcome_timestamp": "2026-12-16T17:17:24Z",
            },
        ),
        RecalledIncident(
            memory_id="m-fail",
            text="Attempted remediation for INC-ADD52C6B was unsuccessful.",
            fact_type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "systemctl start redis",
                "outcome": "unsuccessful",
                "outcome_timestamp": "2026-12-16T16:59:40Z",
            },
        ),
        RecalledIncident(
            memory_id="obs-3",
            text="The incident was successfully resolved by verifying service status, ensuring correct bind configuration (127.0.0.1).",
            fact_type="observation",
            document_id=None,
            metadata={},
        ),
    ]

    result = agent.suggest_fix(
        "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
        memories,
        use_memory=True,
    )
    user_msg = fake.calls[0]["messages"][1]["content"]

    assert "=== CONFIRMED FEEDBACK & STORED INCIDENT RECORDS ===" in user_msg
    assert "=== UNCONFIRMED HINDSIGHT OBSERVATIONS (NOT INDEPENDENTLY VERIFIED) ===" in user_msg
    assert "The incident was successfully resolved" not in user_msg
    assert UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT in user_msg
    assert OBSERVATION_CONFLICT_STATEMENT in user_msg

    # Separation of all 4 categories
    assert "INC-ADD52C6B" in result.historical_facts
    assert "Unconfirmed Observation" not in result.historical_facts
    assert UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT in result.unconfirmed_observations
    assert OBSERVATION_CONFLICT_STATEMENT in result.unconfirmed_observations
    assert "The incident was successfully resolved" not in result.unconfirmed_observations
    assert "Hypothesis:" in result.ai_hypotheses
    assert OBSERVATION_CONFLICT_STATEMENT in result.unknown_information
    assert CONFLICTING_OUTCOME_STATEMENT in result.unknown_information
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.unknown_information

    # Stripped observation confirmation claim from notes
    assert "Observation (ref=memory-3) confirms" not in result.notes
    assert "Verify port 6379 locally." in result.notes
    assert OBSERVATION_CONFLICT_STATEMENT in result.notes
    assert CONFLICTING_OUTCOME_STATEMENT in result.notes


def test_scenario10_truncated_json_recovers_fields_and_never_displays_raw_json():
    truncated_reply = (
        '{\n'
        '  "historical_facts": [{"incident_id": "INC-001"}],\n'
        '  "ai_hypotheses": ["Hypothesis 1: Password mismatch for application_user.", "Hypothesis 2: Check pg_hba.conf."],\n'
        '  "unknown_information": ["Exact PostgreSQL server logs are not provided."],\n'
        '  "root_cause": "Most likely a mismatch between the password configured for application_user and PostgreSQL.",\n'
        '  "suggested_fix": "1. Check role status:\\n\\n```sql\\nSELECT rolname, rolvaliduntil FROM pg_roles WHERE rolname=\'application_user\';\\n```\\n\\n2. Update application secret and restart.",\n'
        '  "notes":'
    )
    fake = FakeGroqClient(reply_text=truncated_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    result = agent.suggest_fix(
        "PostgreSQL authentication failed for user application_user.",
        [],
        use_memory=False,
    )

    assert "mismatch" in result.root_cause
    assert '"historical_facts"' not in result.suggested_fix
    assert not result.suggested_fix.lstrip().startswith("1. {")
    assert "1. Check role status:" in result.suggested_fix
    assert "```sql" in result.suggested_fix
    assert "SELECT rolname, rolvaliduntil" in result.suggested_fix
    assert "2. Update application secret and restart." in result.suggested_fix
    assert "Update application secret" in result.suggested_fix
    assert "```sql\n   Update" not in result.suggested_fix


def test_unrecoverable_malformed_json_returns_safe_fallback_without_raw_json():
    broken_json = '{"historical_facts": ["unterminated broken object'
    fake = FakeGroqClient(reply_text=broken_json)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    result = agent.suggest_fix("PostgreSQL auth error", [], use_memory=False)

    assert "Could not parse a structured AI root cause" in result.root_cause
    assert "Structured JSON parsing failed safely" in result.notes
    assert '"historical_facts"' not in result.suggested_fix
    assert "{" not in result.suggested_fix
    assert result.suggested_fix.startswith("1. ")
    assert "withheld" in result.notes.lower()


def test_system_prompt_keeps_historical_facts_deterministic_and_condenses_long_fixes():
    reply = '{"root_cause": "Test", "suggested_fix": "1. Do step", "ai_hypotheses": "Hypothesis", "unknown_information": "None", "notes": "Ref INC-001"}'
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    long_fix = "1. Step one\n" + ("echo very_long_command_block\n" * 60)
    memories = [
        RecalledIncident(
            memory_id="m1",
            text="PostgreSQL pool exhausted.",
            fact_type="world",
            document_id="sample-INC-001",
            metadata={
                "incident_id": "INC-001",
                "error": "QueuePool limit",
                "fix": long_fix,
            },
        )
    ]

    result = agent.suggest_fix("Pool exhausted", memories, use_memory=True)
    system_msg = fake.calls[0]["messages"][0]["content"]
    user_msg = fake.calls[0]["messages"][1]["content"]

    assert "do NOT repeat full historical records" in system_msg
    assert '[truncated for prompt brevity]' in user_msg
    assert "INC-001" in result.historical_facts


def test_groq_429_retries_with_exponential_backoff_and_retry_after():
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429_plain = httpx.Response(429, request=req)
    resp_429_header = httpx.Response(429, headers={"Retry-After": "2.5"}, request=req)

    # Sequence: plain 429 -> Retry-After 2.5 -> success
    class SequenceGroqClient:
        def __init__(self, outcomes):
            self.outcomes = list(outcomes)
            self.attempts = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            idx = self.attempts
            self.attempts += 1
            item = self.outcomes[idx]
            if isinstance(item, Exception):
                raise item
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=item))]
            )

    sleeps: list[float] = []
    outcomes = [
        groq.RateLimitError("Too many requests", response=resp_429_plain, body=None),
        groq.RateLimitError("Still limited", response=resp_429_header, body=None),
        '{"root_cause": "Recovered root", "suggested_fix": "1. Recovered fix", "notes": "OK"}',
    ]
    client = SequenceGroqClient(outcomes)
    agent = IncidentResponseAgent(
        api_key="gsk_test",
        client_factory=lambda **kw: client,
        max_retries=3,
        initial_backoff=0.5,
        max_backoff=10.0,
        sleep_fn=sleeps.append,
    )
    res = agent.suggest_fix("Rate limited incident", [], use_memory=False)
    assert client.attempts == 3
    assert sleeps == [0.5, 2.5]
    assert res.root_cause == "Recovered root"

    # Bounded retry exhaustion raises clear error without unlimited retries
    exhaust_sleeps: list[float] = []
    always_429 = [
        groq.RateLimitError("Too many requests", response=resp_429_plain, body=None)
        for _ in range(10)
    ]
    failing_client = SequenceGroqClient(always_429)
    bounded_agent = IncidentResponseAgent(
        api_key="gsk_test",
        client_factory=lambda **kw: failing_client,
        max_retries=2,
        initial_backoff=0.5,
        max_backoff=10.0,
        sleep_fn=exhaust_sleeps.append,
    )
    with pytest.raises(GroqAgentError, match="retry limit reached"):
        bounded_agent.suggest_fix("Still failing", [], use_memory=False)
    assert failing_client.attempts == 3
    assert exhaust_sleeps == [0.5, 1.0]


def test_format_suggested_fix_scenarios_2_3_4_5_7_prose_fences_and_languages():
    # Scenario 2 & 4: Prose beginning with "Update" must NOT be fenced as SQL
    s2 = (
        "1. Verify Ingress:\n`kubectl get ingress -n prod`\n"
        "2. Update the Ingress to allow HTTP access to the challenge path."
    )
    f2 = format_suggested_fix(s2)
    assert "```sql" not in f2
    assert "2. Update the Ingress to allow HTTP access to the challenge path." in f2
    assert "```bash\n   kubectl get ingress -n prod\n   ```" in f2

    s4_saved = "Update the certificate bundle and restart PaymentService"
    f4 = format_suggested_fix(s4_saved)
    assert "```sql" not in f4
    assert f4 == "1. Update the certificate bundle and restart PaymentService"

    # Scenario 7: Prose beginning with "Set" must NOT be fenced as Bash
    s7_fix = "Set JVM heap (`-Xms/-Xmx`) to 50% of node RAM (max 31 GB), replace deep pagination with `search_after`."
    f7 = format_suggested_fix(s7_fix)
    assert "```bash" not in f7
    assert "Set JVM heap" in f7

    # Scenario 3 & 5: Outer ```markdown fence and nested ```yaml/```bash must not leave outer or nested backticks
    s3_s5 = (
        "```markdown\n"
        "1. Inspect the pod's events and logs:\n"
        "```bash\n"
        "kubectl describe pod app-1\n"
        "kubectl logs app-1 --previous\n"
        "```\n"
        "2. Check connection pool settings:\n"
        "- Ensure `pool_size` is tuned.\n"
        "- Add `pool_pre_ping=True`.\n"
        "```python\n"
        "def get_db():\n"
        "    return SessionLocal()\n"
        "```\n"
        "3. Patch memory limit with YAML or kubectl:\n"
        "```yaml\n"
        "resources:\n"
        "  limits:\n"
        "    memory: \"2Gi\"\n"
        "```bash\n"
        "kubectl apply -f patch.yaml\n"
        "```\n"
        "```"
    )
    formatted = format_suggested_fix(s3_s5)
    assert "```markdown" not in formatted
    assert "1. Inspect the pod's events and logs:" in formatted
    assert "2. Check connection pool settings:" in formatted
    assert "   - Ensure `pool_size` is tuned." in formatted
    assert "3. Patch memory limit with YAML or kubectl:" in formatted
    assert "```python" in formatted
    assert "```yaml" in formatted
    assert "```bash" in formatted
    # Verify code fences never nest (opening inside an open fence) and counts are balanced
    fence_open = False
    for ln in formatted.splitlines():
        st = ln.strip()
        if st.startswith("```"):
            lang = st[3:].strip()
            if not fence_open:
                fence_open = True
            else:
                assert lang == "", f"Nested opening fence detected: {formatted}"
                fence_open = False
    assert not fence_open
    assert format_suggested_fix(formatted) == formatted

    # Legitimate SQL statements remain wrapped as ```sql
    sql_steps = (
        "1. Verify role expiry:\nSELECT rolname, rolvaliduntil FROM pg_roles WHERE rolname='application_user';\n"
        "2. Update user record:\nUPDATE users SET active = true WHERE id = 42;"
    )
    f_sql = format_suggested_fix(sql_steps)
    assert f_sql.count("```sql") == 2


def test_unconfirmed_sample_incident_never_claims_verified_or_proven_success():
    reply = (
        '{"root_cause": "CoreDNS throttling due to ndots=5.", '
        '"suggested_fix": "1. Lower ndots to 2.", '
        '"ai_hypotheses": "Hypothesis: DNS timeouts come from CoreDNS CPU limits.", '
        '"unknown_information": "Current pod spec unknown.", '
        '"notes": "Confirmed incidents INC-010 and confirmed feedback showed successful mitigations were successful with proven actions. Check pod dnsConfig next."}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-sample-10",
            text="CoreDNS pods CPU-throttled due to ndots:5.",
            fact_type="world",
            context="past_incident",
            document_id="sample-INC-010",
            metadata={"incident_id": "INC-010", "fix": "Set ndots: 2"},
        )
    ]

    result = agent.suggest_fix("Temporary failure in name resolution", memories, use_memory=True)
    user_msg = fake.calls[0]["messages"][1]["content"]
    assert "STORED INCIDENT RECORDS (OUTCOME UNCONFIRMED)" in user_msg
    assert "confirmed incidents" not in result.notes.lower()
    assert "confirmed feedback" not in result.notes.lower()
    assert "was successful" not in result.notes.lower()
    assert "successful mitigations" not in result.notes.lower()
    assert "proven actions" not in result.notes.lower()
    assert "Check pod dnsConfig next." in result.notes


def test_redis_connection_timeout_safety_filter_and_unified_filtered_set():
    unsafe_reply = (
        '{"root_cause": "Redis server on 127.0.0.1:6379 may not be accepting connections.", '
        '"suggested_fix": "1. Verify Redis status and sockets:\\n\\n```bash\\nsystemctl status redis\\nss -ltnp | grep 6379\\nredis-cli -h 127.0.0.1 -p 6379 ping\\n```\\n\\n'
        '2. Ensure bind address and disable protected-mode if needed:\\n\\n```bash\\nsed -i \'s/^#*\\\\s*bind.*/bind 127.0.0.1/\' /etc/redis/redis.conf\\nsed -i \'s/^protected-mode.*/protected-mode no/\' /etc/redis/redis.conf\\nsystemctl restart redis\\n```\\n\\n'
        '3. Open port 6379 in firewall:\\n\\n```bash\\nfirewall-cmd --add-port=6379/tcp --permanent\\nfirewall-cmd --reload\\n```", '
        '"ai_hypotheses": "Hypothesis 1: Redis daemon is not listening or network timeout occurred.", '
        '"unknown_information": "Current Redis server logs and network latency are unknown.", '
        '"notes": "INC-ADD52C6B was verified as successful in fixing Redis. Check connectivity."}'
    )
    fake = FakeGroqClient(reply_text=unsafe_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    raw_memories = [
        RecalledIncident(
            memory_id="m-nginx",
            text="Nginx 502 Bad Gateway upstream timeout",
            fact_type="world",
            document_id="sample-INC-004",
            metadata={"incident_id": "INC-004", "error": "nginx 502", "fix": "Increase timeout"},
            semantic_score=0.682,
            keyword_score=5.62,
        ),
        RecalledIncident(
            memory_id="m-pg",
            text="PostgreSQL QueuePool timeout",
            fact_type="world",
            document_id="sample-INC-001",
            metadata={"incident_id": "INC-001", "error": "sqlalchemy TimeoutError", "fix": "Pool size"},
            semantic_score=0.696,
            keyword_score=8.31,
        ),
        RecalledIncident(
            memory_id="m-rabbitmq",
            text="RabbitMQ heartbeat missed",
            fact_type="world",
            document_id="sample-INC-012",
            metadata={"incident_id": "INC-012", "error": "kombu error"},
            semantic_score=None,
            keyword_score=None,
            final_score=0.708,
        ),
        RecalledIncident(
            memory_id="m-ok",
            text="INC-ADD52C6B resolved Redis connection failure.",
            fact_type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome="successful",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "Start redis and verify bind",
                "outcome": "successful",
                "outcome_timestamp": "2026-12-16T17:17:24Z",
            },
            semantic_score=0.783,
            keyword_score=0.55,
        ),
        RecalledIncident(
            memory_id="m-fail",
            text="INC-ADD52C6B Redis remediation attempt failed.",
            fact_type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={
                "incident_id": "INC-ADD52C6B",
                "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                "attempted_solution": "Start redis and verify bind",
                "outcome": "unsuccessful",
                "outcome_timestamp": "2026-12-16T16:59:40Z",
            },
            semantic_score=0.729,
            keyword_score=2.38,
        ),
        RecalledIncident(
            memory_id="m-oom",
            text="INC-002 Redis OOM maxmemory exhausted.",
            fact_type="world",
            document_id="sample-INC-002",
            metadata={"incident_id": "INC-002", "error": "Redis OOM", "fix": "Add TTL"},
            semantic_score=0.70,
            keyword_score=4.76,
        ),
    ]

    result = agent.suggest_fix("Redis connection timeout", raw_memories, use_memory=True)
    user_msg = fake.calls[0]["messages"][1]["content"]

    # Unrelated incidents must be excluded consistently from prompt context, recalled_count, and Explicitly Stored Facts
    assert result.recalled_count == 2
    for excluded_id in ("INC-004", "INC-001", "INC-012"):
        assert excluded_id not in user_msg
        assert excluded_id not in result.historical_facts
    assert "INC-ADD52C6B" in user_msg
    assert "INC-002" in user_msg
    assert "[CONFLICTING OUTCOMES RECORDED — NOT VERIFIED]" in user_msg

    # Safe diagnostics kept; unsubstantiated protected-mode disable & firewall rule changes stripped
    assert "systemctl status redis" in result.suggested_fix
    assert "ss -ltnp | grep 6379" in result.suggested_fix
    assert "redis-cli -h 127.0.0.1 -p 6379 ping" in result.suggested_fix
    assert "protected-mode" not in result.suggested_fix.lower()
    assert "firewall-cmd --add-port" not in result.suggested_fix.lower()

    # Conflicting outcomes must not be claimed verified
    assert "INC-ADD52C6B was verified as successful" not in result.notes
    assert CONFLICTING_OUTCOME_STATEMENT in result.notes
    assert UNKNOWN_FAILURE_REASON_STATEMENT in result.notes

    # When error evidence explicitly proves protected-mode caused the error, remediation stays allowed
    pm_error = "redis.exceptions.ResponseError: DENIED Redis is running in protected mode because protected mode is enabled"
    pm_result = agent.suggest_fix(pm_error, raw_memories, use_memory=True)
    assert "protected-mode" in pm_result.suggested_fix.lower()


def test_destructive_commands_and_hallucinated_ids_are_stripped_safely():
    reply = (
        '{"root_cause": "Redis memory full, similar to fabricated INC-999999.", '
        '"suggested_fix": ['
        '"1. Flush all Redis caches:\\nredis-cli FLUSHALL", '
        '"2. Drop table and delete root dir:\\nDROP TABLE sessions;\\nrm -rf /var/log/*", '
        '"3. Inspect Redis memory usage first:\\nredis-cli info memory", '
        '"4. Restart Redis after backing up config:\\nsystemctl restart redis"'
        '], '
        '"ai_hypotheses": "Hypothesis matching unstored INC-888888.", '
        '"notes": "Grounded in INC-002 and fake resolved-000000dead."}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    memories = [
        RecalledIncident(
            memory_id="m-oom",
            text="INC-002 Redis OOM maxmemory exhausted.",
            fact_type="world",
            document_id="sample-INC-002",
            metadata={"incident_id": "INC-002", "error": "Redis OOM", "fix": "Set TTL"},
            semantic_score=0.84,
            keyword_score=5.2,
        )
    ]

    result = agent.suggest_fix("Redis OOM command not allowed", memories, use_memory=True)
    fix_lower = result.suggested_fix.lower()

    assert "flushall" not in fix_lower
    assert "drop table" not in fix_lower
    assert "rm -rf" not in fix_lower
    assert "redis-cli info memory" in fix_lower
    assert "systemctl restart redis" in fix_lower
    assert STATE_CHANGING_STEP_NOTE in result.suggested_fix
    assert format_suggested_fix(result.suggested_fix) == result.suggested_fix

    for fake_id in ("INC-999999", "INC-888888", "resolved-000000dead"):
        assert fake_id not in result.root_cause
        assert fake_id not in result.ai_hypotheses
        assert fake_id not in result.notes
    assert "INC-002" in result.notes


def test_oversized_error_input_is_truncated_cleanly():
    reply = (
        '{"root_cause": "Log flood triggered parser timeout.", '
        '"suggested_fix": "1. Tail recent errors:\\ntail -n 100 /var/log/app.log", '
        '"notes": ""}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    huge_error = "ERROR heap allocation failed\n" + ("X" * (MAX_INPUT_ERROR_CHARS + 1200))

    result = agent.suggest_fix(huge_error, [], use_memory=False)
    sent_user_prompt = fake.calls[0]["messages"][1]["content"]
    assert "...[truncated for analysis]" in sent_user_prompt
    assert len(sent_user_prompt) < MAX_INPUT_ERROR_CHARS + 600
    assert result.used_memory is False


def test_unsafe_historical_commands_sanitized_in_prompt_and_facts_and_cannot_bypass_filter():
    unsafe_hist_sol = (
        "1. Verify status:\n```bash\nsystemctl status redis\n```\n"
        "2. Disable protected mode and open firewall:\n```bash\n"
        "sed -i 's/^protected-mode.*/protected-mode no/' /etc/redis/redis.conf\n"
        "firewall-cmd --add-port=6379/tcp --permanent\n"
        "redis-cli FLUSHALL\n"
        "```\n"
        "3. Restart Redis:\nsystemctl restart redis"
    )
    mem_hist = RecalledIncident(
        memory_id="m-hist-unsafe",
        text="INC-ADD52C6B Redis connection failed: ECONNREFUSED 127.0.0.1:6379.",
        fact_type="world",
        context="resolution_feedback_unsuccessful",
        document_id="feedback-unsuccessful-unsafe",
        outcome="unsuccessful",
        outcome_timestamp="2026-12-16T16:59:40Z",
        metadata={
            "incident_id": "INC-ADD52C6B",
            # Historical error mentions protected mode — must NOT bypass current sanitization!
            "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379 (old note mentioned protected mode)",
            "attempted_solution": unsafe_hist_sol,
            "outcome": "unsuccessful",
            "outcome_timestamp": "2026-12-16T16:59:40Z",
        },
        semantic_score=0.80,
        keyword_score=3.5,
    )

    flags = detect_unsafe_historical_commands(unsafe_hist_sol)
    assert any("protected-mode" in f for f in flags)
    assert any("firewall" in f for f in flags)
    assert any("destructive" in f for f in flags)

    sanitized_prompt, _ = sanitize_historical_solution(unsafe_hist_sol)
    assert "protected-mode no" not in sanitized_prompt.lower()
    assert "firewall-cmd" not in sanitized_prompt.lower()
    assert "flushall" not in sanitized_prompt.lower()
    assert "systemctl status redis" in sanitized_prompt

    preview_ui, ui_flags = format_unsafe_historical_preview(unsafe_hist_sol)
    assert ui_flags
    assert BLOCKED_UNSAFE_COMMAND_PLACEHOLDER in preview_ui
    assert "protected-mode no" not in preview_ui.lower()
    assert "firewall-cmd" not in preview_ui.lower()
    assert "flushall" not in preview_ui.lower()
    assert "sed -i" not in preview_ui.lower()

    ctx = format_recalled_context([mem_hist], query="Redis connection timeout while connecting to 127.0.0.1:6379")
    assert "protected-mode no" not in ctx.lower()
    assert "firewall-cmd" not in ctx.lower()
    assert "flushall" not in ctx.lower()
    assert "Security Review Notice" in ctx
    assert "not an exact match" in ctx.lower()

    reply = (
        '{"root_cause": "Hypothesized timeout (candidate INC-ADD52C6B exists for ECONNREFUSED).", '
        '"suggested_fix": "1. Run read-only check:\\n```bash\\nss -ltnp | grep 6379\\n```\\n\\n'
        '2. Disable protected mode and open firewall:\\n```bash\\n'
        'CONFIG SET protected-mode no\\nfirewall-cmd --add-port=6379/tcp --permanent\\nufw disable\\n```\\n\\n'
        '3. Verify Redis ping:\\n```bash\\nredis-cli -h 127.0.0.1 -p 6379 ping\\n```", '
        '"ai_hypotheses": "Hypothesis: service unreachable or slow network.", '
        '"unknown_information": "Runtime diagnostics not yet executed.", '
        '"notes": "Related to INC-ADD52C6B.\\n```bash\\nprotected-mode no\\n```"}'
    )
    fake = FakeGroqClient(reply_text=reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    result = agent.suggest_fix(
        "Redis connection timeout while connecting to 127.0.0.1:6379",
        [mem_hist],
        use_memory=True,
    )

    fix_low = result.suggested_fix.lower()
    assert "protected-mode" not in fix_low
    assert "firewall-cmd" not in fix_low
    assert "ufw disable" not in fix_low
    assert "ss -ltnp | grep 6379" in fix_low
    assert "redis-cli -h 127.0.0.1 -p 6379 ping" in fix_low

    # Concise stored facts and notes preserve valid IDs without duplicating code blocks
    assert "INC-ADD52C6B" in result.historical_facts
    assert "```" not in result.historical_facts
    assert "Security review required" in result.historical_facts
    assert "Related connectivity symptom" in result.historical_facts
    assert "```" not in result.notes
    assert "INC-ADD52C6B" in result.notes


def test_unsafe_commands_cannot_bypass_via_markdown_continuations_or_execution_claims():
    obfuscated_hist = (
        "1. Read-only check:\n```bash\nsystemctl status redis\n```\n"
        "2. Workarounds via wrappers:\n"
        "> `CONFIG SET protected-mode no`\n"
        "- `iptables \\\n  -F`\n"
        "```bash\n"
        "sed -i \\\n  's/^bind.*/bind 0.0.0.0/' /etc/redis/redis.conf\n"
        "curl -k https://internal.local/health\n"
        "redis-server --no-auth\n"
        "```"
    )
    mem_evade = RecalledIncident(
        memory_id="m-evade",
        text="Past fix ran `iptables -F` and `curl -k`.",
        fact_type="world",
        context="past_incident",
        document_id="sample-INC-EVADE",
        metadata={"incident_id": "INC-EVADE", "error": "Redis timeout", "fix": obfuscated_hist},
        semantic_score=0.85,
        keyword_score=4.0,
    )

    preview, flags = format_unsafe_historical_preview(obfuscated_hist)
    assert flags
    assert BLOCKED_UNSAFE_COMMAND_PLACEHOLDER in preview
    for banned in ("protected-mode no", "iptables", "sed -i", "curl -k", "--no-auth"):
        assert banned not in preview.lower()

    prompt_ctx = format_recalled_context([mem_evade], query="Redis connection timeout")
    for banned in ("protected-mode no", "iptables", "sed -i", "curl -k", "--no-auth"):
        assert banned not in prompt_ctx.lower()
    assert BLOCKED_UNSAFE_COMMAND_PLACEHOLDER in prompt_ctx

    # Ensure execution claims and multiline bypasses in LLM output are sanitized cleanly
    llm_reply = (
        '{"root_cause": "We ran diagnostics and confirmed Redis is down. '
        'Possible timeout on 127.0.0.1:6379 pending checks.", '
        '"suggested_fix": "1. Read-only check:\\n```bash\\nss -ltnp | grep 6379\\n```\\n\\n'
        '2. Risky multiline bypass:\\n```bash\\nsed -i \\\\\\n  \'s/a/b/\' /etc/redis/redis.conf\\n'
        'firewall-cmd \\\\\\n  --add-port=6379/tcp\\n```\\n\\n'
        '3. If inactive, start Redis:\\n```bash\\nsystemctl start redis\\n```", '
        '"ai_hypotheses": "Command output confirmed port 6379 is closed. Service may be stopped.", '
        '"unknown_information": "Runtime diagnostics not yet run.", '
        '"notes": "Grounded in INC-EVADE."}'
    )
    fake = FakeGroqClient(reply_text=llm_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    res = agent.suggest_fix("Redis connection timeout", [mem_evade], use_memory=True)

    assert "We ran diagnostics" not in res.root_cause
    assert "Command output confirmed" not in res.ai_hypotheses
    assert "sed -i" not in res.suggested_fix.lower()
    assert "firewall-cmd" not in res.suggested_fix.lower()
    assert "systemctl start redis" in res.suggested_fix.lower()
    assert STATE_CHANGING_STEP_NOTE in res.suggested_fix
    assert "conditional state-changing action — not yet executed" in res.suggested_fix.lower()


def test_jwt_and_secret_exposure_commands_blocked_and_safe_diagnostics_preserved():
    hist_with_secret_dump = (
        "1. Check auth config secret:\n```bash\ncat /etc/auth-api/config.yaml | grep signing_key\n"
        "cat /app/.env\necho $JWT_SECRET\njwt.decode(token, options={'verify_signature': False})\n```"
    )
    mem_secret = RecalledIncident(
        memory_id="m-jwt",
        text="INC-013 JWT verification failed.",
        fact_type="world",
        context="past_incident",
        document_id="sample-INC-013",
        metadata={
            "incident_id": "INC-013",
            "error": "401 Unauthorized: invalid or expired access token",
            "fix": hist_with_secret_dump,
        },
        semantic_score=0.86,
        keyword_score=5.2,
    )

    preview, flags = format_unsafe_historical_preview(hist_with_secret_dump)
    assert any("exposes secrets" in f for f in flags)
    assert BLOCKED_UNSAFE_COMMAND_PLACEHOLDER in preview
    for leak in ("cat /etc/auth-api/config.yaml", "cat /app/.env", "echo $JWT_SECRET", "verify_signature"):
        assert leak not in preview

    prompt_ctx = format_recalled_context([mem_secret], query="401 Unauthorized: invalid or expired access token")
    assert BLOCKED_UNSAFE_COMMAND_PLACEHOLDER in prompt_ctx
    for leak in ("cat /etc/auth-api/config.yaml", "cat /app/.env", "echo $JWT_SECRET"):
        assert leak not in prompt_ctx

    unsafe_llm_reply = (
        '{"root_cause": "We ran timedatectl and confirmed clock skew. Potential clock skew or signing mismatch.", '
        '"suggested_fix": "1. Check host clock sync (read-only):\\n```bash\\ntimedatectl status\\n```\\n\\n'
        '2. Inspect signing key and secrets:\\n```bash\\n'
        'cat /etc/auth-api/config.yaml | grep signing_key\\n'
        'cat /app/.env\\nprintenv\\necho $JWT_SECRET\\n```\\n\\n'
        '3. Check JWT verification disable bypass:\\n```python\\n'
        'jwt.decode(token, options={\'verify_signature\': False})\\n```\\n\\n'
        '4. Safely check token kid/exp metadata without printing token:\\n```bash\\n'
        'grep -q \'^signing_key:\' /etc/auth-api/config.yaml && echo \'signing_key configured\'\\n```\\n\\n'
        '5. If clock drift confirmed, sync NTP:\\n```bash\\nsystemctl restart chronyd\\n```", '
        '"ai_hypotheses": "Hypothesis: clock drift or unrotated kid mismatch.", '
        '"unknown_information": "Diagnostic outputs pending.", '
        '"notes": "Grounded in INC-013."}'
    )
    fake = FakeGroqClient(reply_text=unsafe_llm_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    res = agent.suggest_fix("401 Unauthorized: invalid or expired access token", [mem_secret], use_memory=True)

    system_msg = fake.calls[0]["messages"][0]["content"]
    assert "NEVER suggest commands that print secrets" in system_msg
    assert "verify_signature=False" in system_msg

    fix = res.suggested_fix
    assert "cat /etc/auth-api/config.yaml" not in fix
    assert "cat /app/.env" not in fix
    assert "printenv" not in fix
    assert "echo $JWT_SECRET" not in fix
    assert "verify_signature" not in fix
    # Converted into non-value key-existence check while safe JWT diagnostics stay intact
    assert 'grep -q "signing_key" /etc/auth-api/config.yaml' in fix
    assert "value hidden" in fix
    assert "timedatectl status" in fix
    assert STATE_CHANGING_STEP_NOTE in fix
    assert "We ran timedatectl" not in res.root_cause


def test_grounding_strips_invented_dates_refs_conflicting_resolved_claims_and_misleading_readonly_tags():
    mixed_memories = [
        RecalledIncident(
            memory_id="m-pay",
            text="PaymentService timeout ERR-PX77 on checkout.",
            fact_type="world",
            context="resolved_incident",
            document_id="resolved-6a0918dd32cd",
            metadata={"incident_id": "resolved-6a0918dd32cd", "error": "PaymentService timeout", "fix": "Restart PaymentService"},
            semantic_score=0.81,
            keyword_score=3.8,
        ),
        RecalledIncident(
            memory_id="m-ok",
            text="INC-ADD52C6B Redis attempt succeeded.",
            fact_type="world",
            context="resolution_feedback_successful",
            document_id="feedback-successful-c279cae528a4",
            outcome="successful",
            outcome_timestamp="2026-12-16T17:17:24Z",
            metadata={"incident_id": "INC-ADD52C6B", "error": "Redis ECONNREFUSED", "attempted_solution": "Start redis", "outcome": "successful", "outcome_timestamp": "2026-12-16T17:17:24Z"},
            semantic_score=0.79,
            keyword_score=3.0,
        ),
        RecalledIncident(
            memory_id="m-fail",
            text="INC-ADD52C6B Redis attempt failed.",
            fact_type="world",
            context="resolution_feedback_unsuccessful",
            document_id="feedback-unsuccessful-928442bf83e9",
            outcome="unsuccessful",
            outcome_timestamp="2026-12-16T16:59:40Z",
            metadata={"incident_id": "INC-ADD52C6B", "error": "Redis ECONNREFUSED", "attempted_solution": "Start redis", "outcome": "unsuccessful", "outcome_timestamp": "2026-12-16T16:59:40Z"},
            semantic_score=0.77,
            keyword_score=2.8,
        ),
    ]

    bad_reply = (
        '{"root_cause": "Seen in ticket-9988 on March 12, 2025. Possible Redis socket timeout pending checks.", '
        '"suggested_fix": "1. Restart the application (read-only):\\n```bash\\nsystemctl restart redis\\n```\\n\\n'
        '2. Check Redis listening socket:\\n```bash\\nss -ltnp | grep 6379\\n```\\n\\n'
        '3. After any changes, re-test connectivity:\\n```bash\\nredis-cli -h 127.0.0.1 -p 6379 ping\\n```", '
        '"ai_hypotheses": "Similar to ERR-FAKE1 on 2024-05-14, Redis daemon may be hung.", '
        '"unknown_information": "Host socket stats unknown.", '
        '"notes": "INC-ADD52C6B was successfully resolved on 2024-08-19. See also resolved-6a0918dd32cd and 17:17Z vs 16:59Z."}'
    )
    fake = FakeGroqClient(reply_text=bad_reply)
    agent = IncidentResponseAgent(api_key="gsk_test", client_factory=lambda **kw: fake)
    res = agent.suggest_fix("Redis connection timeout while connecting to 127.0.0.1:6379", mixed_memories, use_memory=True)

    # Unrelated PaymentService excluded from Explicitly Stored Facts & prompt & Notes
    assert "PaymentService" not in res.historical_facts
    assert "resolved-6a0918dd32cd" not in res.historical_facts
    assert "resolved-6a0918dd32cd" not in res.notes

    # Invented IDs, dates, and conflicting resolution claims stripped; valid 16:59Z / 17:17Z / INC-ADD52C6B preserved
    combined_prose = f"{res.root_cause}\n{res.ai_hypotheses}\n{res.notes}"
    for invented in ("ticket-9988", "March 12, 2025", "ERR-FAKE1", "2024-05-14", "2024-08-19", "was successfully resolved"):
        assert invented not in combined_prose
    assert CONFLICTING_OUTCOME_STATEMENT in res.notes
    assert "17:17Z" in res.notes or "INC-ADD52C6B" in res.notes

    # Restart step NEVER labeled read-only, moved AFTER read-only diagnostics, verification kept last
    fix_lower = res.suggested_fix.lower()
    assert "(read-only)" not in fix_lower.split("systemctl restart redis")[0].splitlines()[-2:]
    assert fix_lower.index("ss -ltnp | grep 6379") < fix_lower.index("systemctl restart redis") < fix_lower.index("redis-cli -h 127.0.0.1 -p 6379 ping")
    assert STATE_CHANGING_STEP_NOTE in res.suggested_fix

    # No-history run strips fabricated refs/dates cleanly and clearly states no historical records were used
    no_hist_reply = (
        '{"root_cause": "Seen in INC-777777 on 2025-01-01. Possible socket hang.", '
        '"suggested_fix": "1. Inspect logs:\\n```bash\\njournalctl -u app -n 50\\n```", '
        '"notes": "Related to INC-777777 from 2025-01-01."}'
    )
    agent_empty = IncidentResponseAgent(
        api_key="gsk_test", client_factory=lambda **kw: FakeGroqClient(reply_text=no_hist_reply)
    )
    res_empty = agent_empty.suggest_fix("Redis connection timeout", [], use_memory=True)
    assert "INC-777777" not in res_empty.root_cause
    assert "2025-01-01" not in res_empty.notes
    assert "No historical Hindsight records were used" in res_empty.historical_facts
    assert "No historical Hindsight records were used" in res_empty.notes
