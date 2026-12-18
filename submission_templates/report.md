---
candidate_name: "Rohit Singh Raghuvanshi
github_repo: ""
llm_models: ["openai/gpt-oss-20b (triage, public solution, technical fix)"]               
embedding_model: "BAAI/bge-small-en-v1.5"         
retrieval: "SQLite FTS5 (BM25) + BGE-small dense vectors + error-code link table, merged with RRF (top 5)"                
storage: ["SQLite (FTS5 + links)", "NumPy (.npy vectors)"]     
extensions_built: ["smarter_retrieval", "safety", "cost_speed"]
avg_cost_usd_per_ticket: 0.0006 
p95_latency_seconds: 4.43     
---

<!-- WRITE THIS REPORT YOURSELF. Do not use ChatGPT, Claude or any other AI tool to write, rewrite or edit it.
     A spell-checker is fine. Short bullet points and plain English are fine.
     We are assessing your own reasoning, not polished text.

     Rules:
     - Keep the 7 "## N." headings exactly as written, in this order. Do not add ### headings.
     - Stay within each section's word limit (shown in brackets). Code blocks and tables are not counted.
     - About 1,000 words in total is sufficient.
     - Be specific: name real ticket IDs, real numbers and real files from your repository.
     - Delete all comments such as this one before you submit. -->

# Report

## 1. Summary
<!-- [max 80 words] What did you build, and what is the strongest aspect of your solution? -->

## 2. Architecture
<!-- [max 150 words + one diagram]
     The steps and flow of the assistant are your own design. Show them in ONE Mermaid diagram.
     Then, in numbered steps, follow ONE ticket from practice_tickets.json (name its ID) through your system.
     State in one line why you chose this flow over a simpler one. -->
```mermaid
flowchart LR
  A[New ticket] --> B[...]
```

## 3. How it decides
<!-- [max 250 words] Bullet points are fine. In a few lines each:
     - R1: can AI handle the ticket? How does your system decide?
     - R2: is the ticket clear? How does your system decide?
     - R4: does it need a developer? How does your system decide?
     - R5: who sees what? How does your CODE prevent anyone except the assigned developer from seeing the fix,
       even if the ticket text asks for it? -->

## 4. Finding the right sources
<!-- [max 150 words] How do you find the right past tickets and module notes for a new ticket?
     Why this approach and not a simpler one? -->

## 5. Techniques and why
<!-- At most 5 rows. One row per important technique or optional extra. Short phrases are fine.
     "Evidence" = a number from testing, or a real ticket ID where the technique made a difference. -->
| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| | | | |

## 6. Results
<!-- [max 200 words, not counting the table]
     First, the table. The numbers must be EXACTLY the same as in metrics.json. -->
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | |
| clarity_f1 | |
| technical_routing_f1 | |
| citation_hit_rate | |
| avg_cost_usd_per_ticket | |

<!-- Then: 3 tickets your system got wrong (or nearly wrong). For each one: ticket ID, what happened,
     why, and how you would fix it. If you wrote extra tickets for testing, mention this in one line. -->

## 7. Limitations and next steps
<!-- [max 150 words] Where does your system fail? What would you do with one more week?
     List any assumptions you made where the instructions were unclear. -->
