from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import (
    CONFLICTING_OUTCOME_STATEMENT,
    OBSERVATION_CONFLICT_STATEMENT,
    UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT,
    UNKNOWN_FAILURE_REASON_STATEMENT,
    GroqAgentError,
    IncidentSuggestion,
)
from hindsight_store import (
    DuplicateFeedbackError,
    FeedbackRecord,
    HindsightStoreError,
    RecalledIncident,
    has_conflicting_outcomes,
)


class StubMemoryStore:
    def __init__(self, fail_load=False, fail_recall=False, fail_save=False, fail_feedback=False):
        self.bank_id = "test-bank"
        self.fail_load = fail_load
        self.fail_recall = fail_recall
        self.fail_save = fail_save
        self.fail_feedback = fail_feedback
        self.loaded_paths = []
        self.recall_queries = []
        self.saved = []
        self.feedback_calls = []
        self._seen_feedback = set()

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
                    semantic_score=0.88,
                ),
            ],
            None,
        )

    def save_resolved_incident(self, error, root_cause, fix):
        if self.fail_save:
            raise HindsightStoreError("Hindsight service returned a server error while saving resolved incident.")
        self.saved.append((error, root_cause, fix))
        return "resolved-abc123"

    def save_resolution_feedback(
        self,
        incident_id,
        error,
        root_cause,
        suggested_fix,
        outcome,
        supporting_context="",
        timestamp=None,
    ):
        if self.fail_feedback:
            raise HindsightStoreError("Hindsight error while saving resolution feedback.")
        key = (incident_id, error, suggested_fix)
        if key in self._seen_feedback:
            raise DuplicateFeedbackError("Resolution feedback has already been submitted.")
        self._seen_feedback.add(key)
        self.feedback_calls.append(
            {
                "incident_id": incident_id,
                "error": error,
                "root_cause": root_cause,
                "suggested_fix": suggested_fix,
                "outcome": outcome,
                "supporting_context": supporting_context,
            }
        )
        return FeedbackRecord(
            document_id=f"feedback-{outcome}-test123",
            incident_id=incident_id,
            outcome=outcome,
            timestamp=timestamp or "2026-12-16T16:30:00Z",
        )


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

    # 5. Mark Memory ON suggestion as Successful & verify duplicate protection
    at.button(key="feedback_success_on").click().run()
    assert len(store.feedback_calls) == 1
    assert store.feedback_calls[0]["outcome"] == "successful"
    assert store.feedback_calls[0]["error"] == "Redis OOM command not allowed"
    assert store.feedback_calls[0]["incident_id"].startswith("INC-")
    assert any("Feedback saved:" in s.value and "Successful" in s.value for s in at.success)
    assert at.button(key="feedback_success_on").disabled is True
    assert at.button(key="feedback_fail_on").disabled is True

    # 6. Mark Memory OFF suggestion as Unsuccessful
    at.button(key="feedback_fail_off").click().run()
    assert len(store.feedback_calls) == 2
    assert store.feedback_calls[1]["outcome"] == "unsuccessful"
    assert any("Feedback saved:" in s.value and "Unsuccessful" in s.value for s in at.success)
    assert at.button(key="feedback_fail_off").disabled is True


def test_recalled_outcomes_display_and_feedback_error_handling():
    class OutcomeStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-ok",
                        text="Successful resolution worked.",
                        fact_type="experience",
                        context="resolution_feedback_successful",
                        document_id="feedback-successful-1",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T16:00:00Z",
                        metadata={
                            "incident_id": "INC-1",
                            "error": "Timeout",
                            "root_cause": "Pool exhausted",
                            "attempted_solution": "Use context manager",
                            "outcome": "successful",
                        },
                        semantic_score=0.90,
                    ),
                    RecalledIncident(
                        memory_id="m-fail",
                        text="Unsuccessful attempt failed.",
                        fact_type="experience",
                        context="resolution_feedback_unsuccessful",
                        document_id="feedback-unsuccessful-2",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T15:50:00Z",
                        metadata={
                            "incident_id": "INC-2",
                            "error": "Timeout",
                            "root_cause": "Pool exhausted",
                            "attempted_solution": "Restart service only",
                            "outcome": "unsuccessful",
                        },
                        semantic_score=0.85,
                    ),
                ],
                None,
            )

    store = OutcomeStore(fail_feedback=True)
    agent = StubAgent()
    at = _new_app(store, agent).run()

    # Feedback buttons should NOT exist before an incident is analyzed
    assert not any(b.key == "feedback_success_on" for b in at.button)

    at.text_area(key="error_input").set_value("Pool timeout").run()
    at.button(key="analyze_btn").click().run()

    md_values = [m.value for m in at.markdown]
    assert any("Previously Successful" in v for v in md_values)
    assert any("Previously Unsuccessful" in v for v in md_values)
    assert any("previously failed to resolve" in w.value for w in at.warning)

    # API error on feedback leaves buttons enabled for retry
    at.button(key="feedback_fail_on").click().run()
    assert any("saving resolution feedback" in e.value for e in at.error)
    assert at.button(key="feedback_fail_on").disabled is False


def test_ui_renders_explicit_facts_hypotheses_and_unknown_information():
    class GroundedStubAgent(StubAgent):
        def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
            return IncidentSuggestion(
                root_cause="Hypothesized missing Redis TTL.",
                suggested_fix="1. Check Redis policy:\n\n   ```bash\n   redis-cli CONFIG GET maxmemory-policy\n   ```",
                notes=UNKNOWN_FAILURE_REASON_STATEMENT,
                raw_text="{}",
                used_memory=use_memory,
                recalled_count=len(recalled_memories or []),
                historical_facts="- `INC-002` [Confirmed Unsuccessful] — Recorded solution: Restart pod",
                ai_hypotheses="Hypothesis: Eviction policy may still be noeviction.",
                unknown_information=UNKNOWN_FAILURE_REASON_STATEMENT,
            )

    store = StubMemoryStore()
    agent = GroundedStubAgent()
    at = _new_app(store, agent).run()
    at.text_area(key="error_input").set_value("Redis OOM").run()
    at.button(key="analyze_btn").click().run()

    md_values = [m.value for m in at.markdown]
    assert "**Explicitly Stored Facts**" in md_values
    assert "**AI-Generated Hypotheses**" in md_values
    assert "**Unknown Information**" in md_values
    assert any(UNKNOWN_FAILURE_REASON_STATEMENT in w.value for w in at.warning)


def test_conflicting_outcomes_ui_displays_both_indicators_and_conflict_warning():
    class ConflictingOutcomeStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-ok",
                        text="Successful attempt on INC-ADD52C6B.",
                        fact_type="world",
                        context="resolution_feedback_successful",
                        document_id="feedback-successful-c279cae528a4",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T17:17:24Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "systemctl start redis",
                            "outcome": "successful",
                        },
                        semantic_score=0.92,
                    ),
                    RecalledIncident(
                        memory_id="m-fail",
                        text="Unsuccessful attempt on INC-ADD52C6B.",
                        fact_type="world",
                        context="resolution_feedback_unsuccessful",
                        document_id="feedback-unsuccessful-928442bf83e9",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T16:59:40Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "systemctl start redis",
                            "outcome": "unsuccessful",
                        },
                        semantic_score=0.90,
                    ),
                ],
                None,
            )

    store = ConflictingOutcomeStore()
    agent = StubAgent()
    at = _new_app(store, agent).run()
    at.text_area(key="error_input").set_value("Redis ECONNREFUSED").run()
    at.button(key="analyze_btn").click().run()

    md_values = [m.value for m in at.markdown]
    assert any("Successful Attempt (Conflicting Outcomes)" in v for v in md_values)
    assert any("Unsuccessful Attempt (Conflicting Outcomes)" in v for v in md_values)
    assert not any("Verified Successful Solution" in v for v in md_values)
    assert any("Conflicting historical outcomes detected for INC-ADD52C6B" in w.value for w in at.warning)


def test_ui_separates_unconfirmed_observations_from_conflicting_feedback():
    class ObservationConflictStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-ok",
                        text="INC-ADD52C6B resolved.",
                        fact_type="world",
                        context="resolution_feedback_successful",
                        document_id="feedback-successful-c279cae528a4",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T17:17:24Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "systemctl start redis",
                            "outcome": "successful",
                        },
                        semantic_score=0.92,
                    ),
                    RecalledIncident(
                        memory_id="m-fail",
                        text="INC-ADD52C6B failed.",
                        fact_type="world",
                        context="resolution_feedback_unsuccessful",
                        document_id="feedback-unsuccessful-928442bf83e9",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T16:59:40Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "systemctl start redis",
                            "outcome": "unsuccessful",
                        },
                        semantic_score=0.90,
                    ),
                    RecalledIncident(
                        memory_id="obs-3",
                        text="The incident was successfully resolved by verifying service status.",
                        fact_type="observation",
                        document_id=None,
                        metadata={},
                        semantic_score=0.88,
                    ),
                ],
                None,
            )

    class SeparatedStubAgent(StubAgent):
        def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
            return IncidentSuggestion(
                root_cause="Hypothesized stopped Redis service.",
                suggested_fix="1. Check Redis:\n\n   ```bash\n   systemctl status redis\n   ```",
                notes=f"{CONFLICTING_OUTCOME_STATEMENT}\n\n{OBSERVATION_CONFLICT_STATEMENT}",
                raw_text="{}",
                used_memory=True,
                recalled_count=len(recalled_memories or []),
                historical_facts="- `INC-ADD52C6B` [Successful Attempt (Conflicting Outcomes Exist)]",
                unconfirmed_observations=f"- `obs-3` [Unconfirmed Observation] — {UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT} {OBSERVATION_CONFLICT_STATEMENT}",
                ai_hypotheses="Hypothesis: Redis service is stopped.",
                unknown_information=f"{OBSERVATION_CONFLICT_STATEMENT}\n{CONFLICTING_OUTCOME_STATEMENT}",
            )

    store = ObservationConflictStore()
    agent = SeparatedStubAgent()
    at = _new_app(store, agent).run()
    at.text_area(key="error_input").set_value("Redis ECONNREFUSED").run()
    at.button(key="analyze_btn").click().run()

    md_values = [m.value for m in at.markdown]
    info_values = [i.value for i in at.info]

    assert "**Explicitly Stored Facts**" in md_values
    assert "**Unconfirmed Observations**" in md_values
    assert "**AI-Generated Hypotheses**" in md_values
    assert "**Unknown Information**" in md_values
    assert any("Unconfirmed Observations (Outcome Not Independently Verified)" in v for v in md_values)

    all_rendered = "\n".join(md_values + info_values)
    assert "The incident was successfully resolved" not in all_rendered
    assert UNCONFIRMED_OBSERVATION_RESOLUTION_STATEMENT in all_rendered
    assert OBSERVATION_CONFLICT_STATEMENT in all_rendered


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


def test_recalled_incidents_preserved_and_displayed_when_groq_fails():
    class DiskSpaceStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-disk",
                        text="Incident INC-015 occurred due to no space left on device in /var/lib/docker.",
                        fact_type="world",
                        context="past_incident",
                        document_id="sample-INC-015",
                        metadata={
                            "incident_id": "INC-015",
                            "error": "write /var/lib/docker/overlay2/diff: no space left on device",
                            "root_cause": "Unrotated logs and Docker build cache filled volume.",
                            "fix": "docker system prune -af --volumes",
                        },
                        semantic_score=0.715,
                        keyword_score=16.39,
                    )
                ],
                None,
            )

    class RateLimitedAgent(StubAgent):
        def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
            raise GroqAgentError(
                "Groq API rate limit reached after 4 attempts (retry limit reached). Please wait a moment and try again."
            )

    err = "No space left on device while writing application logs."
    store = DiskSpaceStore()
    agent = RateLimitedAgent()
    at = _new_app(store, agent).run()

    at.text_area(key="error_input").set_value(err).run()
    at.button(key="analyze_btn").click().run()

    assert any(
        "AI suggestions could not be generated" in e.value and "rate limit" in e.value
        for e in at.error
    )
    assert any("AI suggestions could not be generated" in i.value for i in at.info)
    assert len(at.expander) == 1
    assert at.expander[0].label == "Recalled Similar Incidents (1)"
    md_values = "\n".join(m.value for m in at.markdown)
    assert "INC-015" in md_values
    assert "docker system prune -af --volumes" in md_values
    assert len(at.session_state["analysis_by_error"][err]["recalled"]) == 1


def test_relevance_outranks_saved_fix_in_recalled_ui():
    class MixedRelevanceStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-saved",
                        text="PaymentService ERR-PX77 upstream handshake failed after cert rotation",
                        fact_type="world",
                        context="resolved_incident",
                        document_id="resolved-6a0918dd32cd",
                        metadata={
                            "incident_id": "resolved-6a0918dd32cd",
                            "source": "user_resolved",
                            "error": "PaymentService ERR-PX77 upstream handshake failed",
                            "fix": "Update the certificate bundle and restart PaymentService",
                        },
                        semantic_score=0.723,
                        keyword_score=1.82,
                    ),
                    RecalledIncident(
                        memory_id="m-exact",
                        text="Nginx 502 Bad Gateway upstream closed connection",
                        fact_type="world",
                        context="past_incident",
                        document_id="sample-INC-004",
                        metadata={
                            "incident_id": "INC-004",
                            "error": "502 Bad Gateway",
                            "fix": "Increase Gunicorn timeout",
                        },
                        semantic_score=0.786,
                        keyword_score=21.25,
                    ),
                ],
                None,
            )

    at = _new_app(MixedRelevanceStore(), StubAgent()).run()
    at.text_area(key="error_input").set_value("502 Bad Gateway: upstream server returned an invalid response.").run()
    at.button(key="analyze_btn").click().run()

    md_values = [m.value for m in at.markdown]
    exact_idx = next(i for i, v in enumerate(md_values) if "**1. Past Incident**" in v and "INC-004" in v)
    saved_idx = next(i for i, v in enumerate(md_values) if "**2. 🆕 Newly Saved Fix**" in v and "resolved-6a0918dd32cd" in v)
    assert exact_idx < saved_idx


def test_redis_connection_timeout_ui_filters_unrelated_dedupes_conflicts_and_aligns_sections():
    class RedisTimeoutMixedStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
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
                        memory_id="m-uvicorn",
                        text="Uvicorn /healthz timed out under load",
                        fact_type="world",
                        document_id="sample-INC-008",
                        metadata={"incident_id": "INC-008", "error": "uvicorn /healthz timed out"},
                        semantic_score=0.646,
                        keyword_score=5.95,
                    ),
                    RecalledIncident(
                        memory_id="m-rabbit",
                        text="RabbitMQ missed heartbeats",
                        fact_type="world",
                        document_id="sample-INC-012",
                        metadata={"incident_id": "INC-012", "error": "kombu RabbitMQ"},
                        semantic_score=None,
                        keyword_score=None,
                        final_score=0.708,
                    ),
                    RecalledIncident(
                        memory_id="m-pay",
                        text="PaymentService ERR-PX77 upstream handshake failed timeout",
                        fact_type="observation",
                        document_id=None,
                        metadata={},
                        semantic_score=0.722,
                        keyword_score=1.72,
                    ),
                    RecalledIncident(
                        memory_id="m-redis-ok",
                        text="INC-ADD52C6B resolved Redis ECONNREFUSED.",
                        fact_type="world",
                        context="resolution_feedback_successful",
                        document_id="feedback-successful-c279cae528a4",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T17:17:24Z",
                        metadata={"incident_id": "INC-ADD52C6B", "error": "Redis ECONNREFUSED", "attempted_solution": "Start redis", "outcome": "successful"},
                        semantic_score=0.783,
                        keyword_score=0.55,
                    ),
                    RecalledIncident(
                        memory_id="m-redis-fail",
                        text="INC-ADD52C6B failed Redis ECONNREFUSED.",
                        fact_type="world",
                        context="resolution_feedback_unsuccessful",
                        document_id="feedback-unsuccessful-928442bf83e9",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T16:59:40Z",
                        metadata={"incident_id": "INC-ADD52C6B", "error": "Redis ECONNREFUSED", "attempted_solution": "Start redis", "outcome": "unsuccessful"},
                        semantic_score=0.729,
                        keyword_score=2.38,
                    ),
                    RecalledIncident(
                        memory_id="m-redis-oom",
                        text="INC-002 Redis OOM maxmemory exceeded.",
                        fact_type="world",
                        document_id="sample-INC-002",
                        metadata={"incident_id": "INC-002", "error": "Redis OOM", "fix": "Add TTL"},
                        semantic_score=0.70,
                        keyword_score=4.76,
                    ),
                ],
                None,
            )

    class InspectingAgent(StubAgent):
        def __init__(self):
            super().__init__()
            self.received_incident_ids = []

        def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
            self.received_incident_ids = [
                m.metadata.get("incident_id") or m.document_id
                for m in (recalled_memories or [])
            ]
            return IncidentSuggestion(
                root_cause="Hypothesized Redis connectivity timeout.",
                suggested_fix="1. Inspect Redis status:\n\n   ```bash\n   systemctl status redis\n   ```",
                notes=CONFLICTING_OUTCOME_STATEMENT,
                raw_text="{}",
                used_memory=True,
                recalled_count=len(recalled_memories or []),
                historical_facts="- `INC-ADD52C6B` [Successful & Unsuccessful Conflicting]\n- `INC-002` [Past Sample Incident]",
                ai_hypotheses="Hypothesis: Redis process stopped or unreachable.",
                unknown_information=CONFLICTING_OUTCOME_STATEMENT,
            )

    store = RedisTimeoutMixedStore()
    agent = InspectingAgent()
    at = _new_app(store, agent).run()
    err = "Redis connection timeout"
    at.text_area(key="error_input").set_value(err).run()
    at.button(key="analyze_btn").click().run()

    # Exact same filtered, deduplicated set passed to Agent and UI
    assert agent.received_incident_ids == ["INC-ADD52C6B", "INC-002"]
    assert len(at.expander) == 1
    assert at.expander[0].label == "Recalled Similar Incidents (2)"
    stored_rec = at.session_state["analysis_by_error"][err]["recalled"]
    assert has_conflicting_outcomes(stored_rec[0]) is True

    all_text = "\n".join([m.value for m in at.markdown] + [i.value for i in at.info])
    for unrelated in ("INC-004", "INC-001", "INC-008", "INC-012", "PaymentService", "Nginx", "PostgreSQL", "Uvicorn", "RabbitMQ"):
        assert unrelated not in all_text
    assert all_text.count("Conflicting Outcomes (Unverified)") == 1
    assert "Verified Successful Solution" not in all_text


def test_hindsight_failure_falls_back_to_ai_only_and_combined_failure_handled():
    store = StubMemoryStore(fail_recall=True)
    agent = StubAgent(fail=False)
    at = _new_app(store, agent).run()

    at.text_area(key="error_input").set_value("Redis connection failed: ECONNREFUSED 127.0.0.1:6379").run()
    at.button(key="analyze_btn").click().run()

    # Displays Hindsight failure clearly, yet still runs AI-only fallback (use_memory=False)
    assert any("Hindsight memory unavailable" in e.value for e in at.error)
    assert any("AI-only fallback" in w.value for w in at.warning)
    assert any(s.value == "Suggested Fix (AI-Only Fallback — Memory Unavailable)" for s in at.subheader)
    assert agent.calls[-1][2] is False
    assert [m.value for m in at.metric] == ["Redis", "Connection Refused", "High"]

    # When both Hindsight and Groq fail on a new query, combined failure warning renders cleanly
    at_both_fail = _new_app(StubMemoryStore(fail_recall=True), StubAgent(fail=True)).run()
    at_both_fail.text_area(key="error_input").set_value("ssl.SSLCertVerificationError: certificate has expired").run()
    at_both_fail.button(key="analyze_btn").click().run()

    assert any("Hindsight memory unavailable" in e.value for e in at_both_fail.error)
    assert any("AI suggestions could not be generated" in e.value for e in at_both_fail.error)
    assert any("Both Hindsight Memory and Groq AI" in w.value for w in at_both_fail.warning)


def test_empty_input_and_corrupted_session_state_handled_cleanly():
    at = AppTest.from_file(APP_PATH)
    at.session_state["_memory_store"] = StubMemoryStore()
    at.session_state["_agent"] = StubAgent()
    at.session_state["analysis_by_error"] = "corrupted-non-dict"
    at.session_state["submitted_feedback"] = ["corrupted-list"]
    at.run()

    assert isinstance(at.session_state["analysis_by_error"], dict)
    assert isinstance(at.session_state["submitted_feedback"], dict)
    at.button(key="analyze_btn").click().run()
    assert any("Please paste an error message before analyzing" in w.value for w in at.warning)


def test_ui_labels_unsafe_historical_commands_explains_symptom_and_avoids_duplication():
    from agent import IncidentResponseAgent as RealAgent
    from types import SimpleNamespace

    unsafe_sol = (
        "1. Check Redis socket:\n```bash\nss -ltnp | grep 6379\n```\n"
        "2. Disable security:\n```bash\nCONFIG SET protected-mode no\nfirewall-cmd --add-port=6379/tcp --permanent\n```"
    )

    class MixedUnsafeRedisStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-fail",
                        text="INC-ADD52C6B failed on Redis ECONNREFUSED.",
                        fact_type="world",
                        context="resolution_feedback_unsuccessful",
                        document_id="feedback-unsuccessful-1",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T16:59:40Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                            "attempted_solution": unsafe_sol,
                            "outcome": "unsuccessful",
                            "outcome_timestamp": "2026-12-16T16:59:40Z",
                        },
                        semantic_score=0.79,
                        keyword_score=2.5,
                    ),
                    RecalledIncident(
                        memory_id="m-ok",
                        text="INC-ADD52C6B succeeded later.",
                        fact_type="world",
                        context="resolution_feedback_successful",
                        document_id="feedback-successful-2",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T17:17:24Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis connection failed: ECONNREFUSED 127.0.0.1:6379",
                            "attempted_solution": "1. Verify Redis service status:\n```bash\nsystemctl status redis\n```",
                            "outcome": "successful",
                            "outcome_timestamp": "2026-12-16T17:17:24Z",
                        },
                        semantic_score=0.81,
                        keyword_score=2.0,
                    ),
                ],
                None,
            )

    fake_json = (
        '{"root_cause": "Hypothesized timeout reaching 127.0.0.1:6379; diagnostic confirmation required.", '
        '"suggested_fix": "1. Read-only diagnostics:\\n```bash\\nsystemctl status redis\\nss -ltnp | grep 6379\\n```\\n\\n'
        '2. Verify with ping after any change:\\n```bash\\nredis-cli -h 127.0.0.1 -p 6379 ping\\n```", '
        '"ai_hypotheses": "Hypothesis: hung Redis process or packet drops.", '
        '"unknown_information": "Diagnostic command outputs pending.", '
        '"notes": "Related ECONNREFUSED history exists under INC-ADD52C6B."}'
    )

    class EchoFakeGroq:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **ckw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=fake_json))]
                    )
                )
            )

    real_agent = RealAgent(api_key="gsk_test", client_factory=lambda **kw: EchoFakeGroq(**kw))
    at = _new_app(MixedUnsafeRedisStore(), real_agent).run()
    at.text_area(key="error_input").set_value("Redis connection timeout while connecting to 127.0.0.1:6379").run()
    at.button(key="analyze_btn").click().run()

    assert len(at.exception) == 0
    assert any("Security review required" in w.value for w in at.warning)
    assert any("not an exact match" in c.value.lower() for c in at.caption)
    all_md = "\n".join(m.value for m in at.markdown)
    all_info = "\n".join(i.value for i in at.info)
    all_warnings = [w.value for w in at.warning]
    assert "[BLOCKED UNSAFE COMMAND — SECURITY REVIEW REQUIRED]" in all_md
    assert "protected-mode no" not in all_md.lower()
    assert "firewall-cmd" not in all_md.lower()
    assert "INC-ADD52C6B" in all_info
    assert "```" not in all_info  # Stored facts & notes stay concise without repeated code blocks


def test_ui_conflict_and_security_warnings_rendered_once_per_incident():
    from agent import (
        CONFLICTING_OUTCOME_STATEMENT,
        UNKNOWN_FAILURE_REASON_STATEMENT,
        IncidentResponseAgent as RealAgent,
    )
    from types import SimpleNamespace

    class BothAttemptsUnsafeStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            return (
                [
                    RecalledIncident(
                        memory_id="m1",
                        text="INC-ADD52C6B failed.",
                        fact_type="world",
                        context="resolution_feedback_unsuccessful",
                        document_id="fb-u1",
                        outcome="unsuccessful",
                        outcome_timestamp="2026-12-16T16:59:40Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "1. Bad fix:\n```bash\nCONFIG SET protected-mode no\n```",
                            "outcome": "unsuccessful",
                            "outcome_timestamp": "2026-12-16T16:59:40Z",
                        },
                        semantic_score=0.80,
                        keyword_score=3.0,
                    ),
                    RecalledIncident(
                        memory_id="m2",
                        text="INC-ADD52C6B succeeded.",
                        fact_type="world",
                        context="resolution_feedback_successful",
                        document_id="fb-s2",
                        outcome="successful",
                        outcome_timestamp="2026-12-16T17:17:24Z",
                        metadata={
                            "incident_id": "INC-ADD52C6B",
                            "error": "Redis ECONNREFUSED",
                            "attempted_solution": "1. Status:\n```bash\nsystemctl status redis\n```\n2. Unsafe:\n```bash\nfirewall-cmd --add-port=6379/tcp\n```",
                            "outcome": "successful",
                            "outcome_timestamp": "2026-12-16T17:17:24Z",
                        },
                        semantic_score=0.82,
                        keyword_score=2.5,
                    ),
                ],
                None,
            )

    fake_json = (
        '{"root_cause": "Hypothesized timeout.", '
        '"suggested_fix": "1. Read-only check:\\n```bash\\nss -ltnp | grep 6379\\n```", '
        '"ai_hypotheses": "Hypothesis: Redis socket unavailable.", '
        '"unknown_information": "Runtime diagnostics pending.", '
        '"notes": "Related ECONNREFUSED history under INC-ADD52C6B."}'
    )

    class EchoFake:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **ckw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=fake_json))]
                    )
                )
            )

    agent = RealAgent(api_key="gsk_test", client_factory=lambda **kw: EchoFake(**kw))
    at = _new_app(BothAttemptsUnsafeStore(), agent).run()
    at.text_area(key="error_input").set_value("Redis connection timeout while connecting to 127.0.0.1:6379").run()
    at.button(key="analyze_btn").click().run()

    warnings = [w.value for w in at.warning]
    conflict_banners = [w for w in warnings if "Conflicting historical outcomes detected" in w]
    security_banners = [w for w in warnings if "Security review required for `INC-ADD52C6B`" in w]
    assert len(conflict_banners) == 1
    assert len(security_banners) == 1

    # Conflicting and unknown boilerplate must not be duplicated into Notes / References or Facts
    info_blocks = [i.value for i in at.info]
    conflict_info_count = sum(1 for blk in info_blocks if CONFLICTING_OUTCOME_STATEMENT in blk)
    unknown_info_in_facts = sum(1 for blk in info_blocks if UNKNOWN_FAILURE_REASON_STATEMENT in blk)
    assert conflict_info_count == 0
    assert unknown_info_in_facts == 0
    all_md = "\n".join(m.value for m in at.markdown)
    assert "protected-mode no" not in all_md.lower()
    assert "firewall-cmd" not in all_md.lower()
    assert "[BLOCKED UNSAFE COMMAND — SECURITY REVIEW REQUIRED]" in all_md


def test_memory_on_off_on_isolation_eliminates_stale_recalled_incidents():
    class AuthRecallStore(StubMemoryStore):
        def recall_similar_incidents(self, error_text, budget="mid", max_tokens=2048, limit=8):
            self.recall_queries.append(error_text)
            return (
                [
                    RecalledIncident(
                        memory_id="m-013",
                        text="INC-013 JWT ImmatureSignatureError due to NTP skew.",
                        fact_type="world",
                        context="past_incident",
                        document_id="sample-INC-013",
                        metadata={"incident_id": "INC-013", "error": "401 Unauthorized: token iat invalid", "fix": "Sync NTP"},
                        semantic_score=0.86,
                        keyword_score=5.0,
                    ),
                    RecalledIncident(
                        memory_id="m-009",
                        text="INC-009 CORS preflight blocked.",
                        fact_type="world",
                        context="past_incident",
                        document_id="sample-INC-009",
                        metadata={"incident_id": "INC-009", "error": "403 CORS preflight", "fix": "Configure CORS"},
                        semantic_score=0.81,
                        keyword_score=4.2,
                    ),
                    RecalledIncident(
                        memory_id="m-005",
                        text="INC-005 TLS certificate expired.",
                        fact_type="world",
                        context="past_incident",
                        document_id="sample-INC-005",
                        metadata={"incident_id": "INC-005", "error": "SSL certificate has expired", "fix": "Renew cert"},
                        semantic_score=0.79,
                        keyword_score=3.8,
                    ),
                ],
                None,
            )

    class ModeAwareAgent(StubAgent):
        def suggest_fix(self, error_text, recalled_memories=None, use_memory=True):
            self.calls.append((error_text, len(recalled_memories or []), use_memory))
            if use_memory:
                refs = ", ".join(m.metadata.get("incident_id", "") for m in (recalled_memories or []))
                return IncidentSuggestion(
                    root_cause="Possible JWT clock skew.",
                    suggested_fix="1. Check host clock:\n\n   ```bash\n   timedatectl status\n   ```",
                    notes=f"Matched {refs}.",
                    raw_text="{}",
                    used_memory=True,
                    recalled_count=len(recalled_memories or []),
                    historical_facts=f"- {refs} [Past Sample Incident (outcome unconfirmed)]",
                )
            return IncidentSuggestion(
                root_cause="AI-only hypothesis: token expired or signing key mismatch.",
                suggested_fix="1. Verify clock without secret exposure:\n\n   ```bash\n   timedatectl status\n   ```",
                notes="",
                raw_text="{}",
                used_memory=False,
                recalled_count=0,
                historical_facts="No historical Hindsight records were used (Memory OFF or no matching records retrieved).",
            )

    store = AuthRecallStore()
    agent = ModeAwareAgent()
    err1 = "401 Unauthorized: invalid or expired access token"
    at = _new_app(store, agent).run()

    # A. Memory ON recalls only mode-relevant auth incidents cleanly (drops unrelated INC-005 TLS)
    at.text_area(key="error_input").set_value(err1).run()
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 1
    assert agent.calls[-1] == (err1, 2, True)
    assert len(at.expander) == 1
    assert at.expander[0].label == "Recalled Similar Incidents (2)"
    assert "recalled" in at.session_state["analysis_by_error"][err1]

    # B. Toggle Memory OFF -> Analyze: clears stale recalled data and displays explicit Memory OFF message
    at.toggle(key="use_memory_toggle").set_value(False).run()
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 1  # No Hindsight call when Memory OFF
    assert agent.calls[-1] == (err1, 0, False)
    assert "recalled" not in at.session_state["analysis_by_error"][err1]
    assert at.session_state["analysis_by_error"][err1]["last_mode"] == "off"
    assert len(at.expander) == 0  # Recalled Similar Incidents expander must NOT appear when OFF
    assert any("Hindsight Memory is OFF. No historical incidents were recalled." in i.value for i in at.info)
    assert any("No historical Hindsight records were used" in i.value for i in at.info)

    # C. Analyze a fresh second error while Memory is still OFF: zero recall & zero leakage
    err2 = "Redis connection timeout on 127.0.0.1:6379"
    at.text_area(key="error_input").set_value(err2).run()
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 1
    assert agent.calls[-1] == (err2, 0, False)
    all_err2_ui = "\n".join([m.value for m in at.markdown] + [i.value for i in at.info])
    for leaked_id in ("INC-009", "INC-013", "INC-005"):
        assert leaked_id not in all_err2_ui
    assert len(at.expander) == 0
    assert any("Hindsight Memory is OFF. No historical incidents were recalled." in i.value for i in at.info)

    # D. Toggle Memory ON again on err1 -> fresh Hindsight retrieval resumes cleanly
    at.text_area(key="error_input").set_value(err1).run()
    at.toggle(key="use_memory_toggle").set_value(True).run()
    # Switching back ON before clicking Analyze still has zero stale recalled data
    assert len(at.expander) == 0
    at.button(key="analyze_btn").click().run()
    assert len(store.recall_queries) == 2
    assert agent.calls[-1] == (err1, 2, True)
    assert len(at.expander) == 1
    assert at.expander[0].label == "Recalled Similar Incidents (2)"


def test_save_resolution_distinguishes_unedited_ai_hypothesis_from_confirmed_fix():
    store = StubMemoryStore()
    agent = StubAgent()
    at = _new_app(store, agent).run()

    err = "Redis OOM command not allowed"
    at.text_area(key="error_input").set_value(err).run()
    at.button(key="analyze_btn").click().run()

    # Clicking "Save this fix" on unedited AI hypothesis + diagnostic steps without confirmation warns & blocks blind save
    at.button(key="save_fix_btn").click().run()
    assert store.saved == []
    assert any("unverified AI hypothesis" in w.value for w in at.warning)

    # Once operator replaces draft with verified root cause and applied remediation, saving succeeds cleanly
    at.text_area(key="save_root_cause").set_value("Confirmed: session keys had no TTL in prod redis.conf").run()
    at.text_area(key="save_fix").set_value("Added ex=3600 to all session keys and reloaded config").run()
    at.button(key="save_fix_btn").click().run()
    assert len(store.saved) == 1
    assert store.saved[0][1].startswith("Confirmed:")
    assert any("resolved-abc123" in s.value for s in at.success)
