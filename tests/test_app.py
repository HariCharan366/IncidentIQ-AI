from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import GroqAgentError, IncidentSuggestion
from hindsight_store import HindsightStoreError, RecalledIncident


class StubMemoryStore:
    def __init__(self, fail_load=False, fail_recall=False, fail_save=False):
        self.bank_id = "test-bank"
        self.fail_load = fail_load
        self.fail_recall = fail_recall
        self.fail_save = fail_save
        self.loaded_paths = []
        self.recall_queries = []
        self.saved = []

    def load_incidents_from_json(self, json_path, batch_size=10):
        if self.fail_load:
            raise HindsightStoreError("Hindsight authentication failed while loading sample incidents.")
        self.loaded_paths.append(Path(json_path))
        return 20

    def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
        if self.fail_recall:
            raise HindsightStoreError("Could not reach Hindsight while recalling similar incidents.")
        self.recall_queries.append(error_text)
        return (
            [
                RecalledIncident(
                    memory_id="m1",
                    text="Redis OOM occurs when keys lack TTL and maxmemory-policy is noeviction.",
                    fact_type="world",
                    context="past_incident",
                    document_id="sample-INC-002",
                    metadata={"incident_id": "INC-002", "fix": "Add TTL and use allkeys-lru"},
                    semantic_score=0.88,
                ),
                RecalledIncident(
                    memory_id="m2",
                    text="Duplicate fact for INC-002 should be grouped once.",
                    fact_type="world",
                    context="past_incident",
                    document_id="sample-INC-002",
                    metadata={"incident_id": "INC-002", "fix": "Add TTL and use allkeys-lru"},
                    semantic_score=0.72,
                ),
                RecalledIncident(
                    memory_id="m3",
                    text="User-saved fix for Redis OOM resolved the issue immediately.",
                    fact_type="world",
                    context="resolved_incident",
                    document_id="resolved-xyz789",
                    metadata={
                        "incident_id": "resolved-xyz789",
                        "source": "user_resolved",
                        "error": "Redis OOM command not allowed",
                        "root_cause": "Missing key TTL",
                        "fix": "redis-cli CONFIG SET maxmemory-policy allkeys-lru",
                    },
                    is_saved_fix=True,
                    semantic_score=0.86,
                ),
            ],
            None,
        )

    def save_resolved_incident(self, error, root_cause, fix):
        if self.fail_save:
            raise HindsightStoreError("Hindsight service returned a server error while saving resolved incident.")
        self.saved.append((error, root_cause, fix))
        return "resolved-abc123"


class StubAgent:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
        self.calls.append((error_text, len(recalled_memories or []), use_memory))
        if self.fail:
            raise GroqAgentError("Groq authentication failed.")
        if use_memory:
            return IncidentSuggestion(
                root_cause="Redis keys had no TTL.",
                suggested_fix="1. Set EXPIRE and allkeys-lru (matched INC-002):\n\n   ```bash\n   redis-cli CONFIG SET maxmemory-policy allkeys-lru\n   ```",
                notes="Matched INC-002.",
                raw_text="...",
                used_memory=True,
                recalled_count=len(recalled_memories or []),
            )
        return IncidentSuggestion(
            root_cause="Generic Redis memory full.",
            suggested_fix="Increase maxmemory.",
            notes="",
            raw_text="...",
            used_memory=False,
            recalled_count=0,
        )


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _new_app(store, agent):
    at = AppTest.from_file(APP_PATH)
    at.session_state["_memory_store"] = store
    at.session_state["_agent"] = agent
    return at


def test_load_samples_and_compare_memory_on_off_and_save_fix():
    store = StubMemoryStore()
    agent = StubAgent()
    at = _new_app(store, agent).run()
    assert not at.exception

    # 1. Load sample incidents
    at.button(key="load_samples_btn").click().run()
    assert len(store.loaded_paths) == 1
    assert any("Loaded 20 sample incidents" in s.value for s in at.success)

    # 2. Paste error & analyze with Memory ON (default True)
    at.text_area(key="error_input").set_value("Redis OOM command not allowed").run()
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 1
    # 3 raw items grouped into 2 unique incidents (resolved-xyz789 + INC-002)
    assert agent.calls[-1] == ("Redis OOM command not allowed", 2, True)
    assert "1. Set EXPIRE and allkeys-lru" in at.text_area(key="save_fix").value
    assert "['" not in at.text_area(key="save_fix").value

    # Verify grouped expander displays each incident once and saved fix first
    assert len(at.expander) == 1
    assert at.expander[0].label == "Recalled Similar Incidents (2)"
    md_values = [m.value for m in at.markdown]
    saved_idx = next(i for i, v in enumerate(md_values) if "Newly Saved Fix" in v and "resolved-xyz789" in v)
    sample_idx = next(i for i, v in enumerate(md_values) if "Past Incident" in v and "INC-002" in v)
    assert saved_idx < sample_idx
    assert sum(1 for v in md_values if "INC-002" in v and "Past Incident" in v) == 1

    # 3. Toggle Memory OFF and analyze again to compare
    at.toggle(key="use_memory_toggle").set_value(False).run()
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 1  # No extra Hindsight recall when OFF
    assert agent.calls[-1] == ("Redis OOM command not allowed", 0, False)
    subheaders = [sh.value for sh in at.subheader]
    assert "With Hindsight Memory (ON)" in subheaders
    assert "Without Memory (OFF)" in subheaders

    # 4. Save this fix
    at.text_area(key="save_root_cause").set_value("Confirmed: session keys missing TTL").run()
    at.text_area(key="save_fix").set_value("Add ex=3600 to redis SET").run()
    at.button(key="save_fix_btn").click().run()
    assert store.saved == [
        ("Redis OOM command not allowed", "Confirmed: session keys missing TTL", "Add ex=3600 to redis SET")
    ]
    assert any("resolved-abc123" in s.value for s in at.success)


def test_failed_api_calls_display_errors_cleanly():
    store = StubMemoryStore(fail_load=True, fail_recall=True, fail_save=True)
    agent = StubAgent(fail=True)
    at = _new_app(store, agent).run()

    # Load failure
    at.button(key="load_samples_btn").click().run()
    assert any("authentication failed" in e.value for e in at.error)

    # Recall failure with Memory ON
    at.text_area(key="error_input").set_value("Some error").run()
    at.button(key="analyze_btn").click().run()
    assert any("Could not reach Hindsight" in e.value for e in at.error)

    # Groq failure with Memory OFF
    at.toggle(key="use_memory_toggle").set_value(False).run()
    at.button(key="analyze_btn").click().run()
    assert any("Groq authentication failed" in e.value for e in at.error)

    # Save failure
    at.text_area(key="save_root_cause").set_value("Root").run()
    at.text_area(key="save_fix").set_value("Fix").run()
    at.button(key="save_fix_btn").click().run()
    assert any("saving resolved incident" in e.value for e in at.error)
