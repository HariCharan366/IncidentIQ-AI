from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import (
    GROQ_MODEL,
    GroqAgentError,
    IncidentResponseAgent,
    IncidentSuggestion,
    format_suggested_fix,
    format_unconfirmed_observation_text,
    is_unconfirmed_observation,
)
from hindsight_store import (
    DuplicateFeedbackError,
    HindsightStoreError,
    IncidentMemoryStore,
    RecalledIncident,
    detect_conflicting_incidents,
    generate_incident_id,
    get_incident_outcome,
    get_outcome_attempts,
    group_recalled_incidents,
    has_conflicting_outcomes,
    is_saved_fix_incident,
)

SAMPLE_INCIDENTS_PATH = Path(__file__).resolve().parent / "sample_incidents.json"


def _get_memory_store() -> IncidentMemoryStore:
    injected = st.session_state.get("_memory_store")
    if injected is not None:
        return injected
    return IncidentMemoryStore()


def _get_agent() -> IncidentResponseAgent:
    injected = st.session_state.get("_agent")
    if injected is not None:
        return injected
    return IncidentResponseAgent()


def _init_session_state() -> None:
    st.session_state.setdefault("analysis_by_error", {})
    st.session_state.setdefault("submitted_feedback", {})
    st.session_state.setdefault("save_root_cause", "")
    st.session_state.setdefault("save_fix", "")
    st.session_state.setdefault("last_error_key", "")


def _feedback_key(incident_id: str, error_text: str, suggested_fix: str) -> str:
    return hashlib.sha256(
        f"{incident_id.strip()}\n{error_text.strip()}\n{suggested_fix.strip()}".encode("utf-8")
    ).hexdigest()[:16]


def _render_feedback_controls(
    suggestion: IncidentSuggestion,
    mode_key: str,
    clean_error: str,
    incident_id: str,
    recalled: list[RecalledIncident],
    store: IncidentMemoryStore,
) -> None:
    if not clean_error or not incident_id.strip() or not suggestion.suggested_fix.strip():
        return

    fb_key = _feedback_key(incident_id, clean_error, suggestion.suggested_fix)
    existing = st.session_state["submitted_feedback"].get(fb_key)
    already_submitted = existing is not None

    st.caption(f"Resolution Feedback (Incident `{incident_id}`)")
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        mark_success = st.button(
            "Mark as Successful",
            key=f"feedback_success_{mode_key}",
            disabled=already_submitted,
            use_container_width=True,
        )
    with btn_col2:
        mark_unsuccess = st.button(
            "Mark as Unsuccessful",
            key=f"feedback_fail_{mode_key}",
            disabled=already_submitted,
            use_container_width=True,
        )

    if mark_success or mark_unsuccess:
        if already_submitted:
            st.warning("Feedback has already been submitted for this suggested solution.")
        else:
            selected_outcome = "successful" if mark_success else "unsuccessful"
            refs = [
                m.metadata.get("incident_id") or m.document_id or ""
                for m in recalled[:3]
            ]
            ref_str = ", ".join(r for r in refs if r) or "none"
            supporting_context = (
                f"mode={'Memory ON' if suggestion.used_memory else 'Memory OFF'}; "
                f"recalled_refs={ref_str}"
            )
            with st.spinner("Saving resolution feedback to Hindsight..."):
                try:
                    record = store.save_resolution_feedback(
                        incident_id=incident_id,
                        error=clean_error,
                        root_cause=suggestion.root_cause,
                        suggested_fix=suggestion.suggested_fix,
                        outcome=selected_outcome,
                        supporting_context=supporting_context,
                    )
                    st.session_state["submitted_feedback"][fb_key] = {
                        "outcome": record.outcome,
                        "document_id": record.document_id,
                        "incident_id": record.incident_id,
                        "timestamp": record.timestamp,
                    }
                    st.rerun()
                except DuplicateFeedbackError as exc:
                    st.warning(str(exc))
                except HindsightStoreError as exc:
                    st.error(str(exc))

    if existing is not None:
        outcome_label = "Successful" if existing["outcome"] == "successful" else "Unsuccessful"
        st.success(
            f"Feedback saved: **{outcome_label}** for `{existing['incident_id']}` "
            f"({existing['document_id']} at {existing['timestamp']})."
        )


def _render_suggestion_card(
    title: str,
    suggestion: IncidentSuggestion,
    mode_key: str,
    clean_error: str,
    incident_id: str,
    recalled: list[RecalledIncident],
    store: IncidentMemoryStore,
) -> None:
    st.subheader(title)
    st.caption(
        f"Model: `{suggestion.model}` | "
        f"Hindsight Memory: {'ON' if suggestion.used_memory else 'OFF'}"
        + (
            f" ({suggestion.recalled_count} recalled)"
            if suggestion.used_memory
            else ""
        )
    )
    st.markdown("**Likely Root Cause**")
    st.markdown(suggestion.root_cause)
    st.markdown("**Suggested Fix**")
    st.markdown(format_suggested_fix(suggestion.suggested_fix))
    if suggestion.historical_facts:
        st.markdown("**Explicitly Stored Facts**")
        st.info(suggestion.historical_facts)
    if suggestion.unconfirmed_observations:
        st.markdown("**Unconfirmed Observations**")
        st.caption("Consolidated Hindsight observations (not independently verified)")
        st.info(suggestion.unconfirmed_observations)
    if suggestion.ai_hypotheses:
        st.markdown("**AI-Generated Hypotheses**")
        st.markdown(suggestion.ai_hypotheses)
    if suggestion.unknown_information:
        st.markdown("**Unknown Information**")
        st.warning(suggestion.unknown_information)
    if suggestion.notes:
        st.markdown("**Notes / References**")
        st.info(suggestion.notes)
    _render_feedback_controls(
        suggestion=suggestion,
        mode_key=mode_key,
        clean_error=clean_error,
        incident_id=incident_id,
        recalled=recalled,
        store=store,
    )


def _render_recalled_incidents(
    recalled: list[RecalledIncident],
    note: str | None,
    query: str | None = None,
) -> None:
    if note:
        st.info(note)
        return
    grouped = group_recalled_incidents(recalled, query=query)
    if not grouped:
        st.info("Hindsight did not return any matching past incidents for this error.")
        return

    conflicting_ids = detect_conflicting_incidents(grouped)
    has_conflict = bool(conflicting_ids)
    record_items = [m for m in grouped if not is_unconfirmed_observation(m)]
    observation_items = [m for m in grouped if is_unconfirmed_observation(m)]

    with st.expander(f"Recalled Similar Incidents ({len(grouped)})", expanded=True):
        if conflicting_ids:
            st.warning(
                f"Conflicting historical outcomes detected for {', '.join(sorted(conflicting_ids))}: "
                "both successful and unsuccessful attempts exist. Do not treat any solution as verified "
                "as successful without verifying it in your environment."
            )
        for idx, mem in enumerate(record_items, start=1):
            ref = mem.metadata.get("incident_id") or mem.document_id or f"memory-{idx}"
            outcome = get_incident_outcome(mem)
            saved_fix = is_saved_fix_incident(mem)
            attempts = get_outcome_attempts(mem)
            in_conflict = has_conflicting_outcomes(mem) or (ref in conflicting_ids)

            with st.container(border=True):
                if in_conflict and len(attempts) > 1:
                    st.markdown(f"**{idx}. ⚠️ Conflicting Outcomes (Unverified)** — `{ref}`")
                    st.caption(
                        "Both successful and unsuccessful resolution feedback records exist for this incident; "
                        "neither outcome is independently verified."
                    )
                    for att in attempts:
                        if att.outcome == "successful":
                            st.markdown("**✅ Successful Attempt (Conflicting Outcomes)**")
                            att_fix_heading = "**Recorded Successful Attempt (Not Verified — Conflicting Evidence)**"
                        elif att.outcome == "unsuccessful":
                            st.markdown("**❌ Unsuccessful Attempt (Conflicting Outcomes)**")
                            st.warning(
                                "This attempted solution previously failed to resolve a similar incident. "
                                "Review why it failed before retrying."
                            )
                            att_fix_heading = "**Unsuccessful Attempted Solution**"
                        else:
                            st.markdown("**Recorded Incident Attempt (outcome unconfirmed)**")
                            att_fix_heading = "**Recorded Fix**"

                        if att.error:
                            st.markdown("**Error**")
                            st.code(att.error, language=None)
                        if att.root_cause:
                            st.markdown(f"**Root Cause:** {att.root_cause}")
                        if att.solution:
                            st.markdown(att_fix_heading)
                            st.markdown(format_suggested_fix(att.solution))
                        att_meta: list[str] = []
                        if att.timestamp:
                            att_meta.append(f"Recorded: {att.timestamp}")
                        if att.document_id:
                            att_meta.append(f"Document: `{att.document_id}`")
                        if att_meta:
                            st.caption(" | ".join(att_meta))
                    continue

                if outcome == "successful":
                    if in_conflict:
                        st.markdown(f"**{idx}. ✅ Successful Attempt (Conflicting Outcomes)** — `{ref}`")
                        fix_heading = "**Recorded Successful Attempt (Not Verified — Conflicting Evidence)**"
                    else:
                        st.markdown(f"**{idx}. ✅ Previously Successful** — `{ref}`")
                        fix_heading = "**Verified Successful Solution**"
                elif outcome == "unsuccessful":
                    if in_conflict:
                        st.markdown(f"**{idx}. ❌ Unsuccessful Attempt (Conflicting Outcomes)** — `{ref}`")
                    else:
                        st.markdown(f"**{idx}. ❌ Previously Unsuccessful** — `{ref}`")
                    st.warning(
                        "This attempted solution previously failed to resolve a similar incident. "
                        "Review why it failed before retrying."
                    )
                    fix_heading = "**Unsuccessful Attempted Solution**"
                elif saved_fix:
                    st.markdown(f"**{idx}. 🆕 Newly Saved Fix** — `{ref}`")
                    fix_heading = "**Recorded Fix**"
                else:
                    st.markdown(f"**{idx}. Past Incident** — `{ref}`")
                    fix_heading = "**Recorded Fix**"

                err_text = mem.metadata.get("error", "").strip()
                cause_text = mem.metadata.get("root_cause", "").strip()
                fix_text = (
                    mem.metadata.get("attempted_solution")
                    or mem.metadata.get("fix")
                    or ""
                ).strip()

                if err_text:
                    st.markdown("**Error**")
                    st.code(err_text, language=None)
                if cause_text:
                    st.markdown(f"**Root Cause:** {cause_text}")
                if fix_text:
                    st.markdown(fix_heading)
                    st.markdown(format_suggested_fix(fix_text))
                if not (err_text or cause_text or fix_text):
                    facts = mem.matched_facts or (mem.text,)
                    for fact in facts:
                        st.write(fact)
                    if mem.chunk_text:
                        st.caption(mem.chunk_text)
                else:
                    meta_parts: list[str] = []
                    ts = mem.outcome_timestamp or mem.metadata.get("outcome_timestamp")
                    if ts:
                        meta_parts.append(f"Recorded: {ts}")
                    facts = [f for f in (mem.matched_facts or (mem.text,)) if f]
                    if facts:
                        meta_parts.append("Hindsight summary: " + " • ".join(facts[:2]))
                    if meta_parts:
                        st.caption(" | ".join(meta_parts))

        if observation_items:
            st.markdown("**Unconfirmed Observations (Outcome Not Independently Verified)**")
            for obs_idx, obs in enumerate(observation_items, start=1):
                ref = obs.document_id or f"observation-{obs_idx}"
                with st.container(border=True):
                    st.markdown(f"**{obs_idx}. Unconfirmed Observation** — `{ref}`")
                    facts = obs.matched_facts or (obs.text,)
                    for fact in facts:
                        st.write(
                            format_unconfirmed_observation_text(fact, has_conflict=has_conflict)
                        )


def main() -> None:
    load_dotenv(override=False)
    st.set_page_config(
        page_title="Incident Response Agent with Memory",
        layout="wide",
    )
    _init_session_state()

    store = _get_memory_store()
    agent = _get_agent()

    st.title("Incident Response Agent with Memory")
    st.caption(
        f"Memory: Hindsight (`{store.bank_id}`) | LLM: Groq (`{GROQ_MODEL}`)"
    )

    with st.sidebar:
        st.header("Past Incidents")
        st.write("Load 20 realistic sample incidents from `sample_incidents.json` into Hindsight.")
        if st.button("Load Sample Incidents", use_container_width=True, key="load_samples_btn"):
            with st.spinner("Loading sample incidents into Hindsight..."):
                try:
                    loaded_count = store.load_incidents_from_json(SAMPLE_INCIDENTS_PATH)
                    st.success(f"Loaded {loaded_count} sample incidents into Hindsight.")
                except HindsightStoreError as exc:
                    st.error(str(exc))

    error_text = st.text_area(
        "Paste New Error / Incident Log",
        placeholder=(
            "Example: redis.exceptions.ResponseError: "
            "OOM command not allowed when used memory > 'maxmemory'"
        ),
        height=130,
        key="error_input",
    )
    clean_error = error_text.strip()

    if clean_error != st.session_state["last_error_key"]:
        st.session_state["last_error_key"] = clean_error
        existing = st.session_state["analysis_by_error"].get(clean_error, {})
        latest = existing.get("on") or existing.get("off")
        st.session_state["save_root_cause"] = latest.root_cause if latest else ""
        st.session_state["save_fix"] = latest.suggested_fix if latest else ""

    col_toggle, col_btn = st.columns([2, 1])
    with col_toggle:
        use_memory = st.toggle(
            "Use Hindsight Memory",
            value=True,
            help="Toggle ON to recall similar past incidents from Hindsight; toggle OFF to compare baseline LLM output.",
            key="use_memory_toggle",
        )
    with col_btn:
        analyze_clicked = st.button(
            "Analyze & Suggest Fix",
            type="primary",
            use_container_width=True,
            key="analyze_btn",
        )

    if analyze_clicked:
        if not clean_error:
            st.warning("Please paste an error message before analyzing.")
        else:
            recalled: list[RecalledIncident] = []
            recall_note: str | None = None
            recall_ok = True

            if use_memory:
                with st.spinner("Recalling similar incidents from Hindsight..."):
                    try:
                        recalled, recall_note = store.recall_similar_incidents(clean_error)
                        recalled = group_recalled_incidents(recalled, query=clean_error)
                        entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                        entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                        entry["recalled"] = recalled
                        entry["recall_note"] = recall_note
                    except HindsightStoreError as exc:
                        recall_ok = False
                        st.error(str(exc))

            if recall_ok:
                with st.spinner(f"Generating fix with Groq ({GROQ_MODEL})..."):
                    try:
                        suggestion = agent.suggest_fix(
                            error_text=clean_error,
                            recalled_memories=recalled,
                            use_memory=use_memory,
                        )
                        entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                        entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                        entry.pop("ai_error", None)
                        if use_memory:
                            entry["on"] = suggestion
                            entry["recalled"] = recalled
                            entry["recall_note"] = recall_note
                        else:
                            entry["off"] = suggestion

                        st.session_state["save_root_cause"] = suggestion.root_cause
                        st.session_state["save_fix"] = suggestion.suggested_fix
                    except GroqAgentError as exc:
                        entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                        entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                        entry["ai_error"] = str(exc)
                        st.error(f"AI suggestions could not be generated: {exc}")

    current_entry = st.session_state["analysis_by_error"].get(clean_error, {})
    current_incident_id = current_entry.get("incident_id") or (
        generate_incident_id(clean_error) if clean_error else ""
    )
    current_recalled: list[RecalledIncident] = current_entry.get("recalled", [])
    on_suggestion: IncidentSuggestion | None = current_entry.get("on")
    off_suggestion: IncidentSuggestion | None = current_entry.get("off")

    if on_suggestion and off_suggestion:
        st.divider()
        left_col, right_col = st.columns(2)
        with left_col:
            _render_suggestion_card(
                "With Hindsight Memory (ON)",
                on_suggestion,
                mode_key="on",
                clean_error=clean_error,
                incident_id=current_incident_id,
                recalled=current_recalled,
                store=store,
            )
        with right_col:
            _render_suggestion_card(
                "Without Memory (OFF)",
                off_suggestion,
                mode_key="off",
                clean_error=clean_error,
                incident_id=current_incident_id,
                recalled=[],
                store=store,
            )
    elif on_suggestion:
        st.divider()
        _render_suggestion_card(
            "Suggested Fix (Memory ON)",
            on_suggestion,
            mode_key="on",
            clean_error=clean_error,
            incident_id=current_incident_id,
            recalled=current_recalled,
            store=store,
        )
    elif off_suggestion:
        st.divider()
        _render_suggestion_card(
            "Suggested Fix (Memory OFF)",
            off_suggestion,
            mode_key="off",
            clean_error=clean_error,
            incident_id=current_incident_id,
            recalled=[],
            store=store,
        )

    if "recalled" in current_entry or current_entry.get("recall_note"):
        if current_entry.get("ai_error") and not on_suggestion:
            st.info(
                "AI suggestions could not be generated for this query, "
                "but matching historical incidents recalled from Hindsight are still displayed below."
            )
        _render_recalled_incidents(
            current_entry.get("recalled", []),
            current_entry.get("recall_note"),
            query=clean_error,
        )

    st.divider()
    st.subheader("Save Resolved Incident to Hindsight")
    root_cause_input = st.text_area(
        "Root Cause",
        height=90,
        key="save_root_cause",
        placeholder="Confirmed root cause of this incident...",
    )
    fix_input = st.text_area(
        "Fix Applied",
        height=110,
        key="save_fix",
        placeholder="Exact fix or commands that resolved this incident...",
    )

    if st.button("Save this fix", key="save_fix_btn"):
        if not clean_error:
            st.warning("Paste the incident error above before saving.")
        elif not root_cause_input.strip() or not fix_input.strip():
            st.warning("Please fill in both Root Cause and Fix Applied before saving.")
        else:
            with st.spinner("Saving resolved incident to Hindsight..."):
                try:
                    doc_id = store.save_resolved_incident(
                        error=clean_error,
                        root_cause=root_cause_input,
                        fix=fix_input,
                    )
                    st.success(f"Saved resolved incident to Hindsight ({doc_id}).")
                except HindsightStoreError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
