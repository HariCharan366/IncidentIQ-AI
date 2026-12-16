from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import (
    GROQ_MODEL,
    GroqAgentError,
    IncidentResponseAgent,
    IncidentSuggestion,
    format_suggested_fix,
)
from hindsight_store import (
    HindsightStoreError,
    IncidentMemoryStore,
    RecalledIncident,
    group_recalled_incidents,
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
    st.session_state.setdefault("save_root_cause", "")
    st.session_state.setdefault("save_fix", "")
    st.session_state.setdefault("last_error_key", "")


def _render_suggestion_card(title: str, suggestion: IncidentSuggestion) -> None:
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
    if suggestion.notes:
        st.markdown("**Notes / References**")
        st.info(suggestion.notes)


def _render_recalled_incidents(recalled: list[RecalledIncident], note: str | None) -> None:
    if note:
        st.info(note)
        return
    grouped = group_recalled_incidents(recalled)
    if not grouped:
        st.info("Hindsight did not return any matching past incidents for this error.")
        return

    with st.expander(f"Recalled Similar Incidents ({len(grouped)})", expanded=True):
        for idx, mem in enumerate(grouped, start=1):
            ref = mem.metadata.get("incident_id") or mem.document_id or f"memory-{idx}"
            saved_fix = is_saved_fix_incident(mem)
            badge = "Newly Saved Fix" if saved_fix else "Past Incident"

            with st.container(border=True):
                if saved_fix:
                    st.markdown(f"**{idx}. 🆕 {badge}** — `{ref}`")
                else:
                    st.markdown(f"**{idx}. {badge}** — `{ref}`")

                err_text = mem.metadata.get("error", "").strip()
                cause_text = mem.metadata.get("root_cause", "").strip()
                fix_text = mem.metadata.get("fix", "").strip()

                if err_text:
                    st.markdown("**Error**")
                    st.code(err_text, language=None)
                if cause_text:
                    st.markdown(f"**Root Cause:** {cause_text}")
                if fix_text:
                    st.markdown("**Recorded Fix**")
                    st.markdown(format_suggested_fix(fix_text))
                if not (err_text or cause_text or fix_text):
                    facts = mem.matched_facts or (mem.text,)
                    for fact in facts:
                        st.write(fact)
                    if mem.chunk_text:
                        st.caption(mem.chunk_text)
                else:
                    facts = [f for f in (mem.matched_facts or (mem.text,)) if f]
                    if facts:
                        st.caption("Hindsight summary: " + " • ".join(facts[:2]))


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
                        recalled = group_recalled_incidents(recalled)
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
                        if use_memory:
                            entry["on"] = suggestion
                            entry["recalled"] = recalled
                            entry["recall_note"] = recall_note
                        else:
                            entry["off"] = suggestion

                        st.session_state["save_root_cause"] = suggestion.root_cause
                        st.session_state["save_fix"] = suggestion.suggested_fix
                    except GroqAgentError as exc:
                        st.error(str(exc))

    current_entry = st.session_state["analysis_by_error"].get(clean_error, {})
    on_suggestion: IncidentSuggestion | None = current_entry.get("on")
    off_suggestion: IncidentSuggestion | None = current_entry.get("off")

    if on_suggestion and off_suggestion:
        st.divider()
        left_col, right_col = st.columns(2)
        with left_col:
            _render_suggestion_card("With Hindsight Memory (ON)", on_suggestion)
        with right_col:
            _render_suggestion_card("Without Memory (OFF)", off_suggestion)
    elif on_suggestion:
        st.divider()
        _render_suggestion_card("Suggested Fix (Memory ON)", on_suggestion)
    elif off_suggestion:
        st.divider()
        _render_suggestion_card("Suggested Fix (Memory OFF)", off_suggestion)

    if "recalled" in current_entry or current_entry.get("recall_note"):
        _render_recalled_incidents(
            current_entry.get("recalled", []),
            current_entry.get("recall_note"),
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
