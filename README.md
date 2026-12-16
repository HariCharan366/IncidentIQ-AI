# IncidentIQ-AI — Incident Response Agent with Persistent Memory

IncidentIQ-AI is a Python + Streamlit incident triage assistant powered by **Hindsight Cloud** long-term memory (`hindsight-client`) and **Groq** (`openai/gpt-oss-120b`). It recalls relevant past incidents and resolution outcomes, pairs retrieved evidence with safe diagnostic steps, and supports **Memory ON vs Memory OFF** comparison and outcome-based feedback learning.

---

## Problem Statement

On-call and backend engineers frequently face recurring production failures—Redis connectivity errors, PostgreSQL pool exhaustion, Nginx upstream `502` responses, event-loop blocking, TLS expiry, authentication skew, and DNS throttling—whose institutional context is scattered across chat logs or forgotten after a firefight. Without structured resolution memory, teams repeat failed attempts or follow unverified suggestions blindly.

IncidentIQ-AI addresses this by:
1. Recalling only domain- and failure-mode-aligned historical incidents from Hindsight Cloud.
2. Separating **explicitly stored facts**, **unconfirmed Hindsight observations**, **AI-generated hypotheses**, and **unknown information**.
3. Preserving both **successful** and **unsuccessful** feedback records independently so conflicting or unverified attempts are never mislabeled as proven fixes.
4. Enforcing safe read-only diagnostic ordering before state-changing or configuration edits.

---

## Main Features

- **20 Realistic Sample Incidents (`sample_incidents.json`)**: Load curated real-world production incidents (PostgreSQL, Redis, Nginx/Gunicorn, Kubernetes/CoreDNS, Celery/RabbitMQ, FastAPI/Uvicorn, JWT auth, Docker disk exhaustion, TLS cert renewal) into Hindsight with idempotent document IDs (`sample-INC-*`).
- **Signal Classification Strip**: Deterministic detection of primary service domain, failure pattern, and estimated severity in the UI (`_classify_incident_signal`).
- **Strict Hindsight Relevance & Deduplication**:
  - Filters out vector/graph noise using real score thresholds, failure-mode alignment (`_FAILURE_MODE_TAXONOMY`), and mutually exclusive tech-stack checks (`_TECH_STACK_TAXONOMY`).
  - Deduplicates multiple Hindsight chunks and feedback events by `incident_id` (`group_recalled_incidents`).
  - Ranks results by composite relevance (reranker/semantic/keyword + failure-mode alignment) rather than letting unverified saved fixes or unrelated feedback override relevance.
- **Resolution Feedback & Outcome-Based Learning**:
  - Dedicated **Mark as Successful** and **Mark as Unsuccessful** controls (`_render_feedback_controls`) store independent outcome records via Hindsight Retain with deterministic duplicate-submission protection.
  - Conflicting outcomes (both successful and unsuccessful attempts for the same incident) remain preserved chronologically (`OutcomeAttempt`) and are explicitly marked unverified.
  - Failed attempts without a recorded failure reason explicitly state that the exact reason for failure is unknown rather than inventing one.
- **Memory ON vs Memory OFF Side-by-Side Comparison**: Toggle **Use Hindsight Memory** ON or OFF on the same incident to inspect grounded memory-assisted analysis alongside baseline LLM output.
- **Safety & Grounding Guardrails**:
  - Orders remediation steps from read-only diagnostics -> evidence collection -> verification -> low-risk fixes -> post-change checks.
  - Strips destructive commands (`FLUSHALL`, `FLUSHDB`, `DROP DATABASE/TABLE`, `TRUNCATE TABLE`, recursive `rm -r`), TLS/auth bypasses (`--insecure`, `verify=False`, `NODE_TLS_REJECT_UNAUTHORIZED=0`), and unsubstantiated Redis `protected-mode no` / firewall changes unless backed by error or failure evidence.
  - Annotates state-changing commands with `STATE_CHANGING_STEP_NOTE` and redacts fabricated `INC-*` / `resolved-*` references.
- **Graceful Degradation Under Outages**:
  - If Hindsight Cloud fails during recall, `app.py` surfaces the memory error and falls back cleanly to **AI-only analysis** (`use_memory=False`).
  - If Groq fails (e.g., auth error or exhausted `429` rate-limit retries), recalled historical incidents remain preserved and displayed in the UI.
- **Save Resolved Incident**: Stores validated fixes from resolved incidents via `save_resolved_incident` (`resolved-<hash>`).

---

## Architecture

```mermaid
flowchart TD
    User["Engineer pastes error log in Streamlit UI (app.py)"] --> Classify["Signal Classifier + Session State Guard"]
    Classify -->|Memory ON| HindsightRecall["IncidentMemoryStore.recall_similar_incidents (hindsight_store.py)"]
    Classify -->|Memory OFF| GroqDirect["IncidentResponseAgent.suggest_fix (use_memory=False)"]

    HindsightRecall -->|Raw Chunks, World Facts, Observations| FilterGroup["Tech-Stack & Failure-Mode Gate + group_recalled_incidents"]
    HindsightRecall -->|HindsightStoreError| FallbackAI["Display error & fall back to AI-only analysis"]

    FilterGroup --> PromptBuilder["IncidentResponseAgent (agent.py) - Groq openai/gpt-oss-120b"]
    FallbackAI --> PromptBuilder
    GroqDirect --> PromptBuilder

    PromptBuilder -->|JSON Parse + Truncated JSON Recovery| Grounding["Deterministic Facts + Unconfirmed Observations + Safety/ID Sanitizers"]
    Grounding -->|GroqAgentError| PreserveRecall["Show error + preserve recalled incidents in UI"]
    Grounding --> RenderUI["Structured Diagnosis Cards + Unified Recalled Incidents Expander"]

    RenderUI -->|Mark Successful / Unsuccessful| FeedbackRetain["save_resolution_feedback -> Hindsight Retain"]
    RenderUI -->|Save this fix| ResolvedRetain["save_resolved_incident -> Hindsight Retain"]
```

---

## Technology Stack

| Layer | Technology | Tested Version |
| :--- | :--- | :--- |
| Language | Python | `3.12.10` |
| Web UI | Streamlit | `1.68.0` (`>=1.40.0`) |
| LLM Provider | Groq API (`openai/gpt-oss-120b`) | `groq 1.7.0` (`>=1.0.0`) |
| Memory Engine | Hindsight Cloud (`hindsight-client`) | `1.3.2` (`>=1.3.0`) |
| Config / Secrets | `python-dotenv` | `1.2.4` (`>=1.0.0`) |
| Test Framework | `pytest` + `streamlit.testing.v1.AppTest` | `9.2.0` (`>=8.0.0`) |

---

## How Hindsight Memory Works

1. **Retain (`load_incidents_from_json`, `save_resolved_incident`, `save_resolution_feedback`)**:
   - Sample incidents retain JSON-encoded `error`, `root_cause`, and `fix` payloads using deterministic `document_id` values (`sample-INC-*`) so reloading samples is idempotent.
   - User-resolved incidents are stored under `resolved-<sha256_prefix>` with `context="resolved_incident"`.
   - Resolution feedback is stored under `feedback-<outcome>-<sha256_prefix>` with `context="resolution_feedback_successful"` or `"resolution_feedback_unsuccessful"`, keeping every attempt independent rather than overwriting earlier history.
2. **Recall & Filtering (`recall_similar_incidents`, `is_relevant_recalled_memory`, `group_recalled_incidents`)**:
   - Rejects graph filler hits lacking real semantic/keyword/reranker evidence and rejects malformed empty items.
   - Enforces minimum semantic, keyword, or reranker score gates plus non-generic query term overlap (`_count_specific_query_overlap`).
   - Enforces disjoint tech-stack rejection (`_has_disjoint_tech_stack`) and disjoint failure-mode rejection (`_has_disjoint_failure_mode`) so unrelated database, gateway, broker, TLS, or auth records do not leak across domains.
   - Groups multiple chunks and feedback documents sharing the same `incident_id` into one card containing chronological `OutcomeAttempt` entries, flagging conflicting outcomes clearly without ever promoting unverified or conflicting records to "verified successful".
   - Retains relevant consolidated observations without requiring a `document_id`, while labeling them explicitly as unconfirmed observations.

---

## How AI Analysis Works

1. **Prompt Construction & History Separation (`_build_messages`)**:
   - Prompts Groq (`openai/gpt-oss-120b`, `temperature=0.2`, `max_completion_tokens=2200`, `reasoning_effort="low"`) with recalled incidents formatted by outcome tier.
   - Oversized pasted inputs above `MAX_INPUT_ERROR_CHARS` (`8000` chars) are truncated safely before transmission.
2. **Deterministic Facts & Resilient JSON Parsing (`_parse_suggestion_payload`)**:
   - Structured historical facts (`Explicitly Stored Facts`) and unconfirmed observations (`Unconfirmed Observations`) are assembled deterministically in Python (`_build_stored_facts_summary`) rather than trusting LLM paraphrases.
   - Recoverable partial/truncated JSON is extracted via `_extract_partial_json_fields` without exposing raw JSON strings in **Suggested Fix** (`_looks_like_json_payload` + `SAFE_FALLBACK_SUGGESTED_FIX`).
   - List/shell/SQL outputs are normalized into numbered Markdown blocks (`format_suggested_fix`) without nested backtick fences or misclassified prose lines.
3. **Post-Processing Guardrails (`_enforce_grounding`)**:
   - Strips unsupported retrospective discovery/root-cause fabrications (`_strip_unsupported_historical_claims`), unverified success claims (`_strip_unverified_success_claims`), and fabricated incident IDs (`_strip_hallucinated_incident_ids`).
   - Removes destructive or unsubstantiated security-relaxation steps (`_sanitize_unverified_security_changes`) and adds `STATE_CHANGING_STEP_NOTE` beneath state-mutating steps.
4. **Rate-Limit Resilience**: Bounded exponential backoff retries HTTP `429` responses up to `max_retries` (`DEFAULT_MAX_RETRIES = 3`, max `5`), respecting `Retry-After` headers.

---

## Setup on Windows

### 1. Prerequisites
- Python 3.12 installed cleanly (`python --version`).
- A **Groq API key** (`GROQ_API_KEY`).
- A **Hindsight Cloud API key** (`HINDSIGHT_API_KEY`).

### 2. Create and Activate the Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials locally (`.env` is listed in `.gitignore` and must never be committed):

```powershell
Copy-Item .env.example .env
```

`.env.example` template:
```env
HINDSIGHT_API_KEY=
HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io
GROQ_API_KEY=
HINDSIGHT_BANK_ID=incident-response-bank
```

---

## Running the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

By default, Streamlit loads configuration from `.streamlit/config.toml` and exposes the health endpoint at `/_stcore/health`.

---

## Running Tests

Run syntax compilation and the full automated test suite:

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py agent.py hindsight_store.py
.\.venv\Scripts\python.exe -m pytest -v
```

Test modules included in `tests/`:
- `tests/test_sample_data.py` — validates the 20 incident records and required schema in `sample_incidents.json`.
- `tests/test_hindsight_store.py` — tests Hindsight Cloud config, idempotent sample loading, relevance thresholds, disjoint failure-mode/tech-stack filtering, outcome feedback deduplication/conflict detection, and malformed payload handling.
- `tests/test_agent.py` — tests Groq prompts, Markdown/command formatting, truncated/malformed JSON recovery, 429 retry/backoff, destructive-command stripping, fabricated-ID redaction, grounding checks, and oversized-input truncation.
- `tests/test_app.py` — tests full Streamlit UI workflows via `AppTest`, Memory ON/OFF side-by-side comparison, feedback submission, Groq outage preservation of recalled incidents, and Hindsight outage AI-only fallback.
- `tests/test_benchmarks.py` — end-to-end parameterized verification across all 11 benchmark failure scenarios (Redis timeout/refused/OOM, PostgreSQL pool exhaustion, Nginx 502, Uvicorn event-loop blocking, RabbitMQ heartbeat failure, Kubernetes DNS failure, 401 auth failure, TLS cert expiry, and unrelated incident rejection).

---

## Sample Incident Workflow

1. Open the sidebar and click **Load Sample Incidents** (first-time setup for an empty Hindsight bank).
2. Paste an incident error into **Paste New Error / Incident Log**, e.g.:
   ```text
   Redis connection failed: ECONNREFUSED 127.0.0.1:6379
   ```
3. Ensure **Use Hindsight Memory** is ON and click **Analyze & Suggest Fix**.
4. Review the detected signal metrics (**Detected Service**, **Failure Pattern**, **Estimated Severity**), **Likely Root Cause**, **Suggested Fix**, **Explicitly Stored Facts**, **AI-Generated Hypotheses**, **Unknown Information**, and **Recalled Similar Incidents**.
5. Optionally toggle **Use Hindsight Memory** OFF and re-analyze to inspect the **With Hindsight Memory (ON)** vs **Without Memory (OFF)** side-by-side comparison.
6. Click **Mark as Successful** or **Mark as Unsuccessful** to retain verified feedback, or save a verified custom fix under **Save Resolved Incident to Hindsight**.

---

## Screenshots

> Interactive browser screenshot capture via Chrome DevTools was unavailable in the offline headless check environment (`DevToolsActivePort` missing). Start the app locally with `streamlit run app.py` and capture the views below after verification:

- `[Placeholder] Main Analysis Dashboard (Memory ON — Signals, Root Cause, Suggested Fix & Grounding Sections)`
- `[Placeholder] Memory ON vs Memory OFF Side-by-Side Comparison View`
- `[Placeholder] Recalled Similar Incidents Expander (Conflicting & Unconfirmed Outcomes)`

---

## Known Limitations

- **Single-User Local Session Tracking**: Duplicate feedback tracking within a single UI session relies on Streamlit `st.session_state` and deterministic `document_id` keys (`outcome + incident_id + timestamp` scoped).
- **Advisory Only**: Commands generated in **Suggested Fix** are formatted for operator review and never executed automatically against local or remote hosts.
- **External Free-Tier Limits**: Live recall and analysis latency and availability depend on Hindsight Cloud and Groq API quotas/rate limits (`429` bursts may temporarily block suggestions after `max_retries` attempts).
- **Superseding Conflicting Outcomes**: When both successful and unsuccessful feedback records exist for the same `incident_id`, both are preserved chronologically and flagged unverified until an explicit verification workflow or bank-level consolidation is implemented.

---

## Deployment Preparation

The project is ready for containerized, VM, or PaaS deployment (e.g., Streamlit Community Cloud, Docker, Render, Railway, or internal Linux/Windows hosts):

- **Entry point**: `app.py`
- **Dependencies**: `requirements.txt` (`streamlit>=1.40.0`, `groq>=1.0.0`, `hindsight-client>=1.3.0`, `python-dotenv>=1.0.0`)
- **Streamlit runtime defaults**: `.streamlit/config.toml` sets headless mode, XSRF protection enabled, usage stats disabled, and consistent light theme defaults without storing any secrets.
- **Required runtime environment variables**: Set `GROQ_API_KEY` and `HINDSIGHT_API_KEY` (plus optional `HINDSIGHT_BASE_URL` and `HINDSIGHT_BANK_ID`) in the hosting provider's secret manager—never commit `.env` or `.streamlit/secrets.toml`.
- **Start command**:
  ```bash
  streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0
  ```
- **Health check path**: `/_stcore/health` (returns HTTP `200 ok`).
