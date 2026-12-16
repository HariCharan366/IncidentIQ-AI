# Incident Response Agent with Memory

A lightweight Streamlit application that diagnoses production errors using **Groq** (`openai/gpt-oss-120b`) augmented by persistent agent memory in **Hindsight** (`hindsight-client`).

---

## Features

1. **Load Sample Past Incidents**: Ingest 20 realistic production incidents (`error`, `root_cause`, `fix`) from `sample_incidents.json` into a Hindsight memory bank.
2. **Error Diagnosis & Fix Suggestion**: Paste an error log or stack trace to recall matching past incidents from Hindsight and generate a grounded root cause and fix via Groq `openai/gpt-oss-120b`.
3. **Memory ON / OFF Comparison**: Toggle **Use Hindsight Memory** on or off for the same error to compare memory-grounded answers against baseline LLM responses side by side.
4. **Save This Fix**: Persist newly resolved incidents (`error`, `root_cause`, `fix`) back into Hindsight so the agent learns over time.
5. **Resolution Feedback & Outcome-Based Learning**: Mark AI-suggested fixes as **Successful** or **Unsuccessful** so Hindsight records verified outcomes alongside attempted solutions, preventing repeated failed suggestions in future incidents.

---

## How Hindsight Is Used

This app uses the official [`hindsight-client`](https://pypi.org/project/hindsight-client/) Python SDK (`Hindsight`) connected to **Hindsight Cloud** (`https://api.hindsight.vectorize.io` by default, or any self-hosted Hindsight URL via `HINDSIGHT_BASE_URL`):

### 1. Memory Bank Isolation (`create_bank`)
All incident records live in a dedicated memory bank (`incident-response-bank` by default, configurable via `HINDSIGHT_BANK_ID`). When initializing the bank in `hindsight_store.py`, `create_bank(...)` sets a domain-specific `retain_mission` instructing Hindsight's extraction pipeline to preserve exact error signatures, status codes, service/library names, root causes, and concrete remediation steps.

### 2. Retaining Incidents (`retain_batch` and `retain`)
- **Bulk sample ingestion**: Clicking **Load Sample Incidents** sends items from `sample_incidents.json` in batches using `client.retain_batch(..., retain_async=False)`.
- **Continuous learning**: Clicking **Save this fix** calls `client.retain(..., retain_async=False)` with `context="resolved_incident"`.
- **Resolution feedback outcomes**: Clicking **Mark as Successful** or **Mark as Unsuccessful** calls `client.retain(..., retain_async=False)` with an ISO-8601 `timestamp`, distinct `context` (`"resolution_feedback_successful"` vs `"resolution_feedback_unsuccessful"`), and a dedicated `document_id` (`feedback-successful-<hash>` or `feedback-unsuccessful-<hash>`) so feedback never overwrites `sample-*` or `resolved-*` records and never conflates successful and unsuccessful attempts.
- **Idempotent upserts (`document_id`)**: Every retained incident carries a deterministic `document_id` (`sample-INC-001` for sample records, `resolved-<sha256>` for user-saved fixes, `feedback-<outcome>-<sha256>` for feedback). Re-loading sample incidents updates existing documents instead of duplicating memories.
- **Structured context & metadata**: Each item attaches `context` and string `metadata` (`incident_id`, `error`, `root_cause`, `fix`, and for feedback: `attempted_solution`, `outcome`, `outcome_timestamp`, `supporting_context`, `source`). Hindsight extracts atomic facts, resolves entities, and connects related incidents in its memory graph.

### 3. Recalling Similar Incidents (`recall`)
When **Use Hindsight Memory** is **ON**, `recall_similar_incidents()` calls:
```python
client.recall(
    bank_id=self.bank_id,
    query=error_text,
    budget="mid",
    max_tokens=1500,
    include_chunks=True,
)
```
Hindsight runs parallel **TEMPR** retrieval (semantic similarity, BM25 keyword search, entity graph traversal, and temporal scoring) and returns ranked facts along with their source text chunks (`include_chunks=True`). `hindsight_store.py` groups facts by `document_id` so each incident or feedback attempt appears once, prioritizes relevant verified **Successful** solutions and user-saved fixes first (followed by relevant **Unsuccessful** warnings and sample incidents), and passes the grouped top 8 matches into `openai/gpt-oss-120b`.

In `agent.py`, historical outcomes are explicitly labeled (`[HISTORICAL OUTCOME: SUCCESSFUL]` vs `[HISTORICAL OUTCOME: UNSUCCESSFUL - FAILED TO RESOLVE]`):
- **Successful** solutions act as supporting context when error details match.
- **Unsuccessful** attempted solutions are flagged so the LLM does not blindly recommend a previously failed fix and instead explains why it may or may not apply and suggests a better alternative.
- **Historical evidence vs. new suggestions**: The prompt instructs the LLM to cite recalled incident IDs separately from new recommendations and never claim a solution is guaranteed to work.

When **Use Hindsight Memory** is **OFF**, Hindsight `recall()` is skipped and Groq analyzes only the pasted error, letting you compare both outputs directly in the UI.

### 4. Conflicting Outcomes & Safely Superseding Earlier Outcomes
- **Preserving conflicting evidence**: Because successful and unsuccessful feedback use distinct `document_id` prefixes (`feedback-successful-...` vs `feedback-unsuccessful-...`), both records coexist independently in Hindsight without merging or overwriting each other. When conflicting outcomes exist for the same incident, IncidentIQ-AI displays both `✅` and `❌` records alongside a conflict warning, labels the solution as unverified, and blocks any claim that the solution is "verified as successful" or "proven."
- **Recommended mechanism to supersede an earlier outcome after verification**:
  1. **Append a verification-superseding document**: Retain a new record with `metadata` including `supersedes_document_id="<earlier-doc-id>"`, `verification_status="verified_superseded"`, `verification_evidence="<test/ticket link>"`, and `verified_at="<ISO-8601 UTC timestamp>"` so history remains auditable.
  2. **Curate the stale memory unit in Hindsight** *(optional)*: Use Hindsight's memory curation endpoint (`PATCH /v1/default/banks/{bank_id}/memories/{memory_id}`) to invalidate the superseded fact while preserving the audit trail in Hindsight.

### 5. Error & Edge-Case Handling
- If the memory bank has not been created yet (first query before loading incidents), Hindsight returns `404 NotFoundException`; `hindsight_store.py` handles this gracefully and prompts you to load samples or save a fix first.
- Missing keys, invalid credentials (`401`/`403`), rate limits (`429`), timeouts, and connection errors from either Hindsight or Groq are caught and surfaced as clear error banners in Streamlit.

---

## Project Files

- `app.py` — Streamlit UI (sample loader, error input, Memory ON/OFF toggle, side-by-side comparison, Save this fix).
- `hindsight_store.py` — Hindsight Cloud client wrapper (`ensure_bank`, `load_incidents_from_json`, `recall_similar_incidents`, `save_resolved_incident`).
- `agent.py` — Groq `openai/gpt-oss-120b` prompt builder and response parser.
- `sample_incidents.json` — 20 realistic production incidents (`id`, `error`, `root_cause`, `fix`).
- `.env` / `.env.example` — API keys and optional endpoint settings (`.env` is excluded by `.gitignore`).
- `tests/` — Pytest unit and Streamlit `AppTest` suite.

---

## Setup & Running

### 1. Configure `.env`
Add your API keys to `.env`:
```env
HINDSIGHT_API_KEY=your_hindsight_api_key
HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io
GROQ_API_KEY=your_groq_api_key
```
> Leaving `HINDSIGHT_BASE_URL` blank defaults automatically to `https://api.hindsight.vectorize.io`.

### 2. Install Dependencies (if not already installed)
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Run the App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
