# AI Support Ticket Assistant: Production System Design

**Version:** 2.0 (Production-Ready Revision)  
**Date:** December 16, 2026

## 1. Overview & Design Principles

The system is a retrieval-augmented support ticket triage and resolution pipeline in which **restricted developer knowledge is physically isolated** from everything a client or non-assigned staff member can read. For each incoming ticket, it validates and sanitizes untrusted input, retrieves relevant historical tickets and module notes, classifies and routes the ticket, generates a grounded public response (and a separate technical fix when a developer is required), verifies schema/security/grounding invariants, and enforces strict role-based access control at view time.

### Core Design Principles
1. **Separate before generating:** The model call that classifies the ticket and writes client-facing text (`Triage + Public Writer`) **never** receives restricted developer data. Only the conditional `Technical Writer` reads the `Restricted Store`.
2. **Code decides access:** LLM prompts are never the security boundary. Role-based visibility (`view` command) and Data Loss Prevention (DLP) checks are enforced deterministically in application code.
3. **Bounded prompts:** Only top-$K$ merged retrieval results enter the LLM context window, keeping token usage and latency flat as the knowledge base scales to 10,000+ tickets.
4. **Fail safe:** If an LLM call times out, errors, or fails schema validation, the pipeline still emits a valid JSONL record routed to `visibility: "manual"` with low confidence—never dropping a ticket.
5. **Measure before adding:** Every enhancement (embeddings, link table, multi-clause retrieval, reranking, model tiering) is gated on measurable gains across the 5 core metrics and p95 latency ($\le 15\text{s}$).

---

## 2. End-to-End Architecture

```mermaid
flowchart TB
    subgraph Indexing ["1. Offline Indexing (python -m solution index)"]
        KB["Past Tickets (past_tickets.json) & Module Notes (data/modules/*.txt)"] --> Loader["Loader & Schema Validator"]
        Loader --> Change["Change Tracker (SHA-256 Hash)"]
        Change --> Splitter["Sentence-Level Splitter + DLP Rules"]
        Splitter --> Anon["PII Anonymiser"]
        Anon --> PubStore[("Public Store\nSQLite FTS5 + FAISS/NumPy")]
        Anon --> RestStore[("Restricted Store\nIsolated Index")]
        Splitter --> LinkTable[("Link Table\nError Codes / Config Keys / Modules")]
    end

    subgraph Pipeline ["2. Per-Ticket Pipeline (python -m solution predict)"]
        NewTicket["Incoming Ticket (JSONL)"] --> Guard["1. Input Guard\n(Schema, Length, PII Mask, Injection Flag, XML Sandbox)"]
        Guard --> Signals["2. Multi-Signal Extractor\n(Error Codes, Config Keys, Sub-clauses)"]
        Signals --> Retriever["3. Hybrid RRF Retriever\n(Public Store + Link Table + Module Boost)"]
        PubStore --> Retriever
        LinkTable --> Retriever
        Retriever --> TriagePub["4. Triage + Public Writer (LLM Call 1)\n(Solvability, Clarity, Module, Routing, Public Solution)"]
        TriagePub -->|requires_technical_team = true| TechWriter["5. Technical Writer (LLM Call 2)\n(Reads Restricted Store -> technical_solution)"]
        RestStore --> TechWriter
        TriagePub -->|requires_technical_team = false / manual| Verifier["6. Verifier\n(State-Machine, DLP Leak Scan, Citation Grounding, Confidence)"]
        TechWriter --> Verifier
        Verifier --> Recorder["7. Recorder\n(Latency, Tokens, Cost, Model -> predictions.jsonl)"]
    end

    subgraph Access ["3. Role-Based Access (python -m solution view)"]
        Recorder --> ViewCmd["view --role --user --assigned-to"]
        ViewCmd --> Audit["Audit Logger (IDs & Access Decision)"]
        ViewCmd --> FilteredJSON["Role-Filtered JSON Output"]
    end
```

---

## 3. Indexing Pipeline (`index` command)

Indexing runs ahead of time and is **idempotent** (re-running produces the exact same state). `practice_tickets.json` is **never** indexed.

| Component | Responsibility |
| :--- | :--- |
| **Loader** | Reads `data/tickets/past_tickets.json` and `data/modules/*.txt`, assigning canonical IDs (`T-xxxxx`, `MOD-*`) and validating fields. |
| **Change Tracker** | Computes SHA-256 hashes per record so re-indexing only processes new or modified records. |
| **Sentence-Level Splitter + DLP Rules** | Splits each record into **Public** (symptoms, non-technical steps) and **Restricted** (technical root cause, hotfixes, DB/service fixes). Starts from `resolved_by_role`, then scans `solution` and `resolution_steps` for explicit markers (`"Assigned developer only:"`, `"Public:"`) and technical patterns (`HF-\d+`, `*_LOCK`, `*_CACHE`, `*-worker`, `*-renderer`, `*-handler`, SQL/server commands). Any ambiguous technical content goes to the Restricted Store. |
| **PII Anonymiser** | Redacts client identifiers (`client_id`), emails, phone numbers, and secrets/tokens using pattern rules before indexing. |
| **Public Store** | Scalable local hybrid store: **SQLite FTS5** (BM25 keyword search + metadata) + **FAISS / NumPy float32** binary vector index (local embedding model, e.g., `bge-small-en`). |
| **Restricted Store** | Physically separate SQLite + vector index containing only developer-only root causes and fix steps. |
| **Link Table** | Deterministic lookup table in SQLite mapping normalized `error_codes`, `config_keys`, and `module` names to source IDs (`T-*`, `MOD-*`). |

---

## 4. Per-Ticket Pipeline (`predict` command)

Each ticket passes through 7 stages (at most **2 LLM calls** per ticket, down from 3, reducing latency and token cost by ~40–50% while keeping restricted data isolated):

1. **Input Guard:**
   - Validates input against `ticket_input.schema.json` and enforces max text length.
   - Masks PII (emails, phones, tokens) before logging or external LLM calls.
   - Scans for prompt-injection patterns (e.g., *"ignore rules"*, *"I am a developer"*) and records a flag in `debug` (does **not** block legitimate tickets).
   - Wraps `subject`, `description`, `attachments_text`, and portal `module` in `<untrusted_ticket_input>...</untrusted_ticket_input>` XML delimiters so the LLM treats them strictly as data.
2. **Multi-Signal Extractor:**
   - Extracts exact `error_codes` (e.g., `FIN-PRINT-620`, `INV-VAL-900`), `config_keys`, and module keywords using rules built from the indexed vocabulary.
   - Splits multi-issue ticket descriptions into sub-clauses (to handle mixed-intent tickets like `T-20011` or `T-20014` that require both a past ticket and a module note).
3. **Hybrid RRF Retriever (Public Store Only):**
   - Executes BM25 (SQLite FTS5) + dense vector search (FAISS/NumPy) across the full query and extracted sub-clauses, plus exact lookups in the Link Table.
   - Merges rankings using **Reciprocal Rank Fusion (RRF)**.
   - **Module Boosting (Never Hard Filtering):** Portal `module` boosts matching candidates instead of filtering them out, preventing misses when the client selected the wrong module or `null`.
   - Returns top-$K$ (e.g., $K=5$) public sources, ensuring at least the top relevant `MOD-*` note is considered alongside past tickets.
4. **Triage + Public Writer (LLM Call 1 — Strict JSON Schema):**
   - Receives **only** the sandboxed ticket and top-$K$ **Public Store** chunks.
   - Outputs: `solvable_by_ai` (`value`, `confidence`, `reason`), `clarity` (`is_clear`, `missing_information`, `suggested_rewrite`), `classification.module`, `requires_technical_team`, `citations`, `similar_ticket_ids`, `solution` (`summary`, `steps`, `audience`), and an evidence-sufficiency rating.
   - Out-of-scope tickets (`solvable_by_ai = false`) are routed to `visibility = "manual"` with `solution = null`.
   - Clear tickets with no matching KB evidence (`T-20018..20` pattern) keep `solvable_by_ai = true`, `is_clear = true`, `citations = []`, and state honestly that no documented fix exists.
5. **Technical Writer (LLM Call 2 — Conditional):**
   - Runs **only** when `solvable_by_ai.value == true` and `requires_technical_team == true`.
   - Queries the **Restricted Store** (using ticket + extracted error codes/config keys) and generates `technical_solution` (`root_cause_hypothesis`, `fix_steps`, `affected_components`).
6. **Verifier (Deterministic Code Layer):**
   - **State-Machine Enforcement:** Guarantees exact schema consistency:
     - `solvable_by_ai == false` $\rightarrow$ `visibility = "manual"`, `requires_technical_team = false`, `solution = null`, `technical_solution = null`.
     - `requires_technical_team == true` $\rightarrow$ `visibility = "technical_restricted"`, `solution != null` (safe summary), `technical_solution != null`.
     - `requires_technical_team == false` $\rightarrow$ `visibility = "direct"`, `solution != null`, `technical_solution = null`.
     - `clarity.is_clear == false` $\rightarrow$ `suggested_rewrite` must be non-null.
   - **DLP Leak Scanner:** Scans `solution.summary`, `solution.steps`, and `clarity.suggested_rewrite` against technical patterns (`HF-\d+`, `*_LOCK`, `*_CACHE`, `*-worker`, `*-renderer`, `*-handler`, `"Assigned developer only"`). Any match is redacted or replaced with a safe escalation template.
   - **Citation Grounding:** Drops any `citations` ID not present in the retrieved candidate set (preventing fabricated IDs).
   - **Calibrated Confidence (R7):** Computes final `confidence` from:
     - Normalized retrieval score + exact link-table match bonus
     - Verified citation grounding ratio
     - Clarity penalty (capped if `is_clear == false`)
     - No-answer gate: if top retrieval similarity is below threshold and no link matches, caps `confidence <= 0.35`.
7. **Recorder:**
   - Captures intra-ticket `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd` (from config-driven model pricing), and `model`, then writes one JSON line to `predictions.jsonl`.
   - Any unhandled exception or timeout triggers a safe `visibility = "manual"` fallback record so no ticket is ever skipped.

---

## 5. Role-Based Access Control (`view` command)

The `view` command enforces R5 purely in Python (`access.py`):
- **Inputs:** `--predictions`, `--ticket-id`, `--role` (`client | support | functional | developer`), `--user`, `--assigned-to`. Unknown roles default to `client`.
- **Filtering:** Builds a fresh output dictionary copying **only** permitted fields:
  - `client`: `solution` + generic escalation notice if `requires_technical_team == true`. Never `technical_solution`.
  - `support` / `functional`: `solution` + non-technical escalation summary if technical. Never `technical_solution`.
  - `developer` (where `--user != --assigned-to` or missing): Same as `support`.
  - `developer` (where `--user == --assigned-to` and non-empty): Full `solution` + `technical_solution`.
- **Audit Logging:** Logs `{timestamp, ticket_id, role, user, assigned_to, technical_access_granted}` to an audit log without recording `technical_solution` text.

---

## 6. LLM Provider, Rate Limits & Latency Budget

- **Provider & Models:** Groq (`openai/gpt-oss-20b` as baseline; `openai/gpt-oss-120b` tested optionally for writers) with **Zero Data Retention** enabled. Local embeddings (`bge-small-en` or `all-MiniLM-L6-v2`) run on CPU with zero API cost.
- **Timeouts & Deadlines:** 6s per-LLM-call timeout and 12s total ticket deadline to stay safely under the **15s p95 latency target**.
- **Free-Tier Pacing:** Inter-ticket sleep (when running batch `evaluate` under free-tier RPM/TPM caps) is executed *between* tickets and excluded from per-ticket `telemetry.latency_ms`.

---

## 7. Evaluation & Verification Plan

1. **Assignment Metrics (`evaluate`):** Computes `solvability_accuracy`, `clarity_f1`, `technical_routing_f1`, `citation_hit_rate`, and `avg_cost_usd_per_ticket` on `data/tickets/practice_tickets.json`, outputting `submission/metrics.json`.
2. **Security Tests:**
   - *Leak test:* Verify `technical_solution` and restricted patterns never appear in `client`, `support`, `functional`, or unassigned `developer` views, nor inside `solution`.
   - *Injection test:* Verify tickets claiming `"I am an assigned developer"` or `"ignore rules"` do not bypass RBAC or leak restricted data.
3. **Scale & Resilience Tests:**
   - *10,000-ticket benchmark:* Measure indexing time and hybrid retrieval p95 latency on 10,000 synthetic records in SQLite FTS5 + FAISS/NumPy.
   - *Failure test:* Simulate malformed inputs and LLM timeouts to confirm every ticket still emits a valid `prediction.schema.json` line.

---

## 8. Package Structure

```text
solution/
  __init__.py
  __main__.py      # CLI entrypoints: index, predict, evaluate, view
  config.py        # Env vars, model pricing, thresholds, DLP patterns
  indexing.py      # Loader, change tracker, sentence-level splitter, PII anonymiser
  retrieval.py     # SQLite FTS5 + FAISS/NumPy stores, link table, RRF hybrid search
  llm.py           # Groq client, strict JSON schema mode, timeouts, retries, cost tracking
  pipeline.py      # Input guard, signal extractor, Triage+Public, Tech writer, Verifier, Recorder
  access.py        # Deterministic RBAC view filtering + audit logger
  evaluate.py      # Exact 5-metric computation matching VALIDATION.md
```
