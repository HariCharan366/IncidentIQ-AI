from types import SimpleNamespace

import groq
import httpx
import pytest

from agent import GROQ_MODEL, GroqAgentError, IncidentResponseAgent, format_suggested_fix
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
