from types import SimpleNamespace

import groq
import httpx
import pytest

from agent import (
    CONFLICTING_OUTCOME_STATEMENT,
    GROQ_MODEL,
    OBSERVATION_CONFLICT_STATEMENT,
    UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT,
    UNKNOWN_FAILURE_REASON_STATEMENT,
    GroqAgentError,
    IncidentResponseAgent,
    format_recalled_context,
    format_suggested_fix,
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
