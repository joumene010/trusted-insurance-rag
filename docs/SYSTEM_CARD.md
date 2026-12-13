# System card – Trusted insurance RAG

| | |
|---|---|
| **Purpose** | Answer questions about the general conditions of home and car insurance contracts, with the source of every sentence. |
| **Users** | Policyholders and customer advisors. |
| **Out of scope** | Pricing, underwriting, claim decisions, legal or financial advice, health or life insurance. The assistant never makes or changes a decision about a person. |
| **Data** | Fictional general conditions (`data/policies/`) of a fictional insurer, "ExempleAssur". No real customer data. |
| **Model** | Default: deterministic extractive generator (offline). Optional: any OpenAI-compatible chat model, pinned to a dated version (`LLM_MODEL`), temperature 0. |
| **Prompt version** | `answer-v1.0` (in `config.py`, stored with every answer). |

## How it can fail, and what limits the damage

| Risk | Control | Where |
|---|---|---|
| Answer not supported by the contract (hallucination) | Only sentences that cite a retrieved source are kept; otherwise the assistant abstains. | `graph.py` `verify` |
| Answer from an outdated contract version | Older revisions are marked `superseded` at ingestion and filtered before search. | `ingest.py`, `retrieval.py` |
| Answer from unreviewed content | Sources without `trust: reviewed` are excluded by default. | `retrieval.py` |
| Question outside the documents | Absolute evidence score with a calibrated threshold (`min_evidence = 0.30`); below it the assistant says it does not know. | `retrieval.py`, `evals/run_evals.py --sweep` |
| Direct prompt injection | Pattern-based detection on the question; the request is blocked and logged. | `guards.py` |
| Indirect prompt injection (inside a document) | Chunks carrying instructions are quarantined; all retrieved text is delimited and presented as data. | `graph.py` `retrieve`, `guards.py` |
| Data exfiltration through links or images | Links and images are removed from answers. | `graph.py` `verify` |
| Personal data exposure | Masked before logging, search or any model call, and again on the output. | `pii.py` |
| Over-reliance | Every answer carries an AI disclosure and the contract reference to check. | `config.py` `DISCLOSURE` |

## Human oversight

The assistant informs, it does not decide. Advisors remain responsible for any
statement made to a customer. Abstentions point the user to an advisor.

## Evaluation

`python evals/run_evals.py` runs 34 labelled cases (answerable questions,
superseded-revision traps, unanswerable questions, an unreviewed-source trap,
direct and indirect injections, personal data). The CI fails if a gate is not
met. Latest results: `evals/results/latest.json`.

Known limits:

* The golden set is small (34 cases) and the threshold was calibrated on it, so
  the scores are optimistic. A real deployment needs a larger set built from
  real, anonymised questions.
* Injection detection is pattern-based: it stops common attacks, not every
  rephrasing. The structural controls (delimiting, citation check, link removal)
  are the main defence.
* PII detection covers French formats (email, phone, IBAN, NIR, card, plate),
  not names or addresses.

## Traceability

Each question writes one audit record (`audit/audit.jsonl`): timestamp, masked
question, status, prompt version, model, retrieved chunks with revision,
citations, evidence score and threshold, guard events. Records are deleted after
30 days (`python -m trusted_rag purge-audit`).
