from __future__ import annotations

import hashlib
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import (
    CONFLICTING_OUTCOME_STATEMENT,
    GROQ_MODEL,
    MAX_INPUT_ERROR_CHARS,
    UNKNOWN_FAILURE_REASON_STATEMENT,
    GroqAgentError,
    IncidentResponseAgent,
    IncidentSuggestion,
    format_suggested_fix,
    format_unconfirmed_observation_text,
    format_unsafe_historical_preview,
    is_unconfirmed_observation,
)
from hindsight_store import (
    DuplicateFeedbackError,
    HindsightStoreError,
    IncidentMemoryStore,
    RecalledIncident,
    describe_symptom_match,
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
    if not isinstance(st.session_state.get("analysis_by_error"), dict):
        st.session_state["analysis_by_error"] = {}
    if not isinstance(st.session_state.get("submitted_feedback"), dict):
        st.session_state["submitted_feedback"] = {}
    if not isinstance(st.session_state.get("save_root_cause"), str):
        st.session_state["save_root_cause"] = ""
    if not isinstance(st.session_state.get("save_fix"), str):
        st.session_state["save_fix"] = ""
    if not isinstance(st.session_state.get("last_error_key"), str):
        st.session_state["last_error_key"] = ""


def _classify_incident_signal(error_text: str) -> tuple[str, str, str]:
    """Return (service_domain, failure_pattern, severity) deterministically from the error text."""
    low = error_text.lower()
    if any(k in low for k in ("redis", "econnrefused 127.0.0.1:6379", ":6379", "maxmemory")):
        service = "Redis"
    elif any(k in low for k in ("postgres", "postgresql", "psql", "pg_hba", "sqlalchemy", "pool")):
        service = "PostgreSQL"
    elif any(k in low for k in ("nginx", "502", "bad gateway", "upstream")):
        service = "Nginx / HTTP Gateway"
    elif any(k in low for k in ("uvicorn", "event loop", "fastapi", "starlette", "asgi")):
        service = "Uvicorn / ASGI"
    elif any(k in low for k in ("rabbitmq", "amqp", "heartbeat", "pika", "5672")):
        service = "RabbitMQ"
    elif any(k in low for k in ("kubernetes", "crashloopbackoff", "coredns", "kube-dns", "kubectl", "pod")):
        service = "Kubernetes"
    elif any(k in low for k in ("ssl", "tls", "certificate", "x509")):
        service = "TLS / Certificate"
    elif any(k in low for k in ("401", "403", "unauthorized", "authentication", "jwt", "access token")):
        service = "Authentication / IAM"
    elif any(k in low for k in ("no space left on device", "enospc", "disk")):
        service = "Storage / Disk"
    elif any(k in low for k in ("name resolution", "nxdomain", "dns", "eai_again")):
        service = "DNS / Network"
    elif any(k in low for k in ("outofmemoryerror", "heap space", "oom", "oomkilled")):
        service = "JVM / Runtime Memory"
    else:
        service = "Application Service"

    if any(k in low for k in ("econnrefused", "connection refused")):
        pattern = "Connection Refused"
    elif any(k in low for k in ("timeout", "timed out", "etimedout")):
        pattern = "Timeout"
    elif any(k in low for k in ("authentication failed", "401", "unauthorized", "invalid or expired access token")):
        pattern = "Auth / Credential Failure"
    elif any(k in low for k in ("certificate", "ssl", "x509", "handshake")):
        pattern = "SSL / TLS Error"
    elif any(k in low for k in ("name resolution", "coredns", "nxdomain", "eai_again")):
        pattern = "DNS Resolution Failure"
    elif any(k in low for k in ("outofmemory", "maxmemory", "oom", "heap space")):
        pattern = "Memory Exhaustion"
    elif any(k in low for k in ("pool", "max_connections", "too many clients", "exhausted")):
        pattern = "Pool / Connection Limit"
    elif any(k in low for k in ("502", "bad gateway", "upstream")):
        pattern = "Upstream 502 Failure"
    elif any(k in low for k in ("event loop", "blocking")):
        pattern = "Event-Loop Blocking"
    elif "heartbeat" in low:
        pattern = "Heartbeat Timeout"
    elif any(k in low for k in ("no space left", "enospc")):
        pattern = "Disk Exhaustion"
    elif "crashloopbackoff" in low:
        pattern = "Container Crash Loop"
    else:
        pattern = "Runtime Error"

    if re.search(
        r"\b(?:oom|outofmemory|no space left|crashloopbackoff|502|authentication failed|certificate has expired|heartbeat)\b",
        low,
    ):
        severity = "High"
    elif re.search(r"\b(?:timeout|econnrefused|unauthorized|name resolution|pool)\b", low):
        severity = "High"
    else:
        severity = "Medium"
    return service, pattern, severity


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

    st.caption(f"Resolution Feedback on AI Suggestion (Incident `{incident_id}`)")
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
                f"recalled_refs={ref_str}; source=ai_suggestion_feedback"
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


def _dedupe_text_paragraphs(text: str, *already_displayed: str) -> str:
    """Avoid repeating identical conflict/unknown boilerplate paragraphs across UI boxes."""
    if not text.strip():
        return ""
    prior = "\n".join(p for p in already_displayed if p)
    kept: list[str] = []
    for para in text.split("\n\n"):
        cleaned = para.strip()
        if not cleaned:
            continue
        if cleaned in (CONFLICTING_OUTCOME_STATEMENT, UNKNOWN_FAILURE_REASON_STATEMENT) and cleaned in prior:
            continue
        kept.append(cleaned)
    return "\n\n".join(kept).strip()


def _dedupe_facts_for_ui(facts_text: str, conflicting_banner_shown: bool, unknown_info: str) -> str:
    """Keep concise stored facts clean without repeating long conflict/unknown trailers shown elsewhere."""
    if not facts_text.strip():
        return ""
    kept_lines: list[str] = []
    for raw_ln in facts_text.splitlines():
        st = raw_ln.strip()
        if not st:
            continue
        if conflicting_banner_shown and st.startswith("- Conflict Notice:"):
            continue
        if UNKNOWN_FAILURE_REASON_STATEMENT in unknown_info and st.startswith(f"- ") and UNKNOWN_FAILURE_REASON_STATEMENT in st:
            st = st.replace(UNKNOWN_FAILURE_REASON_STATEMENT, "Failure reason: unknown (not recorded)")
        kept_lines.append(st)
    return "\n".join(kept_lines).strip()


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
    has_conflict_banner = bool(recalled and detect_conflicting_incidents(group_recalled_incidents(recalled, query=clean_error)))
    display_facts = _dedupe_facts_for_ui(
        suggestion.historical_facts,
        conflicting_banner_shown=has_conflict_banner,
        unknown_info=suggestion.unknown_information,
    )
    if display_facts:
        st.markdown("**Explicitly Stored Facts**")
        st.info(display_facts)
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
    display_notes = _dedupe_text_paragraphs(
        suggestion.notes,
        display_facts,
        suggestion.unknown_information,
    ) if hasattr(suggestion, "notes") else ""
    if display_notes:
        st.markdown("**Notes / References**")
        st.info(display_notes)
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
            symptom_note = describe_symptom_match(query, mem)

            with st.container(border=True):
                if in_conflict and len(attempts) > 1:
                    st.markdown(f"**{idx}. ⚠️ Conflicting Outcomes (Unverified)** — `{ref}`")
                    if symptom_note:
                        st.caption(symptom_note)
                    previews: list[tuple[str, list[str]]] = []
                    incident_flags: list[str] = []
                    for att in attempts:
                        p_text, p_flags = format_unsafe_historical_preview(att.solution) if att.solution else ("", [])
                        previews.append((p_text, p_flags))
                        for fl in p_flags:
                            if fl not in incident_flags:
                                incident_flags.append(fl)
                    if incident_flags:
                        st.warning(
                            f"Security review required for `{ref}`: historical record contains unsafe "
                            f"command(s) ({', '.join(incident_flags)}). Blocked commands are withheld from execution."
                        )
                    for att, (safe_preview, _) in zip(attempts, previews):
                        if att.outcome == "successful":
                            st.markdown("**✅ Successful Attempt (Conflicting Outcomes)**")
                            att_fix_heading = "**Recorded Successful Attempt (Not Verified — Conflicting Evidence)**"
                        elif att.outcome == "unsuccessful":
                            st.markdown("**❌ Unsuccessful Attempt (Conflicting Outcomes)**")
                            att_fix_heading = "**Unsuccessful Attempted Solution**"
                        else:
                            st.markdown("**Recorded Incident Attempt (outcome unconfirmed)**")
                            att_fix_heading = "**Recorded Fix**"

                        if att.error:
                            st.markdown("**Error**")
                            st.code(att.error, language=None)
                        if att.root_cause:
                            st.markdown(f"**Root Cause:** {att.root_cause}")
                        if att.outcome == "unsuccessful":
                            reason_txt = att.failure_reason.strip() if att.failure_reason else "Unknown (not recorded)"
                            st.markdown(f"**Failure Reason:** {reason_txt}")
                        if att.solution:
                            st.markdown(att_fix_heading)
                            st.markdown(safe_preview)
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
                if symptom_note:
                    st.caption(symptom_note)

                err_text = mem.metadata.get("error", "").strip()
                cause_text = mem.metadata.get("root_cause", "").strip()
                failure_reason_text = mem.metadata.get("failure_reason", "").strip()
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
                if outcome == "unsuccessful":
                    st.markdown(
                        f"**Failure Reason:** {failure_reason_text or 'Unknown (not recorded)'}"
                    )
                if fix_text:
                    st.markdown(fix_heading)
                    safe_preview, unsafe_flags = format_unsafe_historical_preview(fix_text)
                    if unsafe_flags:
                        st.warning(
                            f"Security review required: this historical record contains unsafe "
                            f"command(s) ({', '.join(unsafe_flags)}). Do not execute as a default fix."
                        )
                    st.markdown(safe_preview)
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
        st.divider()
        st.caption(
            "Safety Notice: IncidentIQ-AI is an advisory tool. Always run read-only "
            "diagnostics first and review commands before applying state changes."
        )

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
    if len(clean_error) > MAX_INPUT_ERROR_CHARS:
        st.caption(
            f"Input length is {len(clean_error)} characters; "
            f"AI analysis truncates logs after {MAX_INPUT_ERROR_CHARS} characters."
        )

    if clean_error != st.session_state["last_error_key"]:
        st.session_state["last_error_key"] = clean_error
        existing = st.session_state["analysis_by_error"].get(clean_error, {})
        if existing.get("last_mode") == "off":
            latest = existing.get("off") or existing.get("on")
        else:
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
            memory_error_msg: str | None = None
            effective_use_memory = use_memory

            if use_memory:
                with st.spinner("Recalling similar incidents from Hindsight..."):
                    try:
                        recalled, recall_note = store.recall_similar_incidents(clean_error)
                        recalled = group_recalled_incidents(recalled, query=clean_error)
                        entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                        entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                        entry["recalled"] = recalled
                        entry["recall_note"] = recall_note
                        entry["last_mode"] = "on"
                        entry.pop("memory_error", None)
                    except HindsightStoreError as exc:
                        recall_ok = False
                        effective_use_memory = False
                        recalled = []
                        recall_note = None
                        memory_error_msg = str(exc)
                        entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                        entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                        entry.pop("recalled", None)
                        entry.pop("recall_note", None)
                        entry["last_mode"] = "off"
                        entry["memory_error"] = memory_error_msg
                        st.error(f"Hindsight memory unavailable (falling back to AI-only analysis): {exc}")
            else:
                recalled = []
                recall_note = None
                entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                # Eliminate any stale Hindsight recall results when Memory is OFF
                entry.pop("recalled", None)
                entry.pop("recall_note", None)
                entry.pop("memory_error", None)
                entry["last_mode"] = "off"

            spinner_label = (
                f"Generating AI-only fallback with Groq ({GROQ_MODEL})..."
                if not recall_ok
                else f"Generating fix with Groq ({GROQ_MODEL})..."
            )
            with st.spinner(spinner_label):
                try:
                    suggestion = agent.suggest_fix(
                        error_text=clean_error,
                        recalled_memories=recalled if (recall_ok and effective_use_memory) else [],
                        use_memory=effective_use_memory,
                    )
                    entry = st.session_state["analysis_by_error"].setdefault(clean_error, {})
                    entry["incident_id"] = entry.get("incident_id") or generate_incident_id(clean_error)
                    entry.pop("ai_error", None)
                    if effective_use_memory:
                        entry["on"] = suggestion
                        entry["recalled"] = recalled
                        entry["recall_note"] = recall_note
                        entry["last_mode"] = "on"
                    else:
                        entry["off"] = suggestion
                        entry.pop("recalled", None)
                        entry.pop("recall_note", None)
                        entry["last_mode"] = "off"

                    entry["ai_draft_root_cause"] = suggestion.root_cause.strip()
                    entry["ai_draft_fix"] = suggestion.suggested_fix.strip()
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
    memory_active_for_view = bool(use_memory) and current_entry.get("last_mode") != "off"
    current_recalled: list[RecalledIncident] = (
        list(current_entry.get("recalled", [])) if memory_active_for_view else []
    )
    on_suggestion: IncidentSuggestion | None = current_entry.get("on")
    off_suggestion: IncidentSuggestion | None = current_entry.get("off")

    if clean_error and (current_entry or analyze_clicked):
        service_label, pattern_label, severity_label = _classify_incident_signal(clean_error)
        m1, m2, m3 = st.columns(3)
        m1.metric("Detected Service", service_label)
        m2.metric("Failure Pattern", pattern_label)
        m3.metric("Estimated Severity", severity_label)

    if current_entry.get("memory_error") and not current_entry.get("on"):
        st.warning(
            "Hindsight Cloud recall failed for this incident; displaying AI-only fallback "
            "without historical memory."
        )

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
        fallback_title = (
            "Suggested Fix (AI-Only Fallback — Memory Unavailable)"
            if current_entry.get("memory_error")
            else "Suggested Fix (Memory OFF)"
        )
        _render_suggestion_card(
            fallback_title,
            off_suggestion,
            mode_key="off",
            clean_error=clean_error,
            incident_id=current_incident_id,
            recalled=[],
            store=store,
        )
    elif not clean_error:
        st.info(
            "Paste an error message or stack trace above and click "
            "**Analyze & Suggest Fix** to recall past incidents and diagnose the issue."
        )

    if current_entry.get("ai_error") and current_entry.get("memory_error") and not (
        on_suggestion or off_suggestion
    ):
        st.warning(
            "Both Hindsight Memory and Groq AI are currently unavailable. "
            "Check your network connection and API keys in `.env`, then try again."
        )

    if not use_memory or current_entry.get("last_mode") == "off":
        if not use_memory or off_suggestion or current_entry:
            st.info("Hindsight Memory is OFF. No historical incidents were recalled.")
    elif "recalled" in current_entry or current_entry.get("recall_note"):
        if current_entry.get("ai_error") and not on_suggestion:
            st.info(
                "AI suggestions could not be generated for this query, "
                "but matching historical incidents recalled from Hindsight are still displayed below."
            )
        _render_recalled_incidents(
            current_recalled,
            current_entry.get("recall_note"),
            query=clean_error,
        )

    st.divider()
    st.subheader("Save Confirmed Resolution to Hindsight")
    st.caption(
        "Pre-filled from the AI hypothesis and suggested steps as a starting draft. "
        "Replace or edit them to record the user-confirmed root cause and actual fix applied."
    )
    root_cause_input = st.text_area(
        "Confirmed Root Cause (edit AI hypothesis before saving)",
        height=90,
        key="save_root_cause",
        placeholder="Enter the confirmed root cause verified during investigation...",
    )
    fix_input = st.text_area(
        "Actual Fix Applied (edit suggested steps before saving)",
        height=110,
        key="save_fix",
        placeholder="Enter the exact remediation commands or fix actually applied...",
    )

    draft_root = current_entry.get("ai_draft_root_cause", "").strip()
    draft_fix = current_entry.get("ai_draft_fix", "").strip()
    is_unedited_ai_draft = bool(
        clean_error
        and draft_root
        and draft_fix
        and root_cause_input.strip() == draft_root
        and fix_input.strip() == draft_fix
    )
    confirm_unedited = False
    if is_unedited_ai_draft:
        confirm_unedited = st.checkbox(
            "I confirm this AI hypothesis and suggested fix match the verified root cause and applied resolution",
            value=False,
            key="confirm_unedited_resolution",
        )

    if st.button("Save this fix", key="save_fix_btn"):
        if not clean_error:
            st.warning("Paste the incident error above before saving.")
        elif not root_cause_input.strip() or not fix_input.strip():
            st.warning("Please fill in both Root Cause and Fix Applied before saving.")
        elif is_unedited_ai_draft and not confirm_unedited:
            st.warning(
                "Fields still match the unverified AI hypothesis and diagnostic suggestion. "
                "Edit them with your verified root cause and applied fix, or check confirmation above before saving."
            )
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
