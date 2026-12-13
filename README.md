# Trusted insurance RAG

[![ci](https://github.com/joumene010/trusted-insurance-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/joumene010/trusted-insurance-rag/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

An insurance policy assistant designed for **trusted AI**. It answers questions about
home and car insurance contracts, with the source of every sentence. It says *"I don't
know"* when the contracts don't cover the question. Personal data, prompt injection,
outdated contract versions and unreviewed content are handled in code, not left to
the model. Every answer can be traced afterwards.

> All contracts in `data/policies/` are **fictional** ("ExempleAssur" is not a real insurer).

## Why this project

Most RAG demos stop at "retrieve and generate". In banking and insurance, a
production assistant also has to answer the questions a risk, compliance or DPO
team will ask:

| Question from risk & compliance | Answer in this project |
|---|---|
| Can it invent a guarantee? | Only sentences citing a retrieved source are kept; otherwise it abstains. |
| Can it quote last year's conditions? | Superseded revisions are detected at ingestion and filtered before search. |
| What if the question is out of scope? | Absolute evidence score with a calibrated threshold → abstention. |
| Can a document or a user hijack it? | Injection guards on the question and on retrieved chunks; sources delimited as data; links removed. |
| Where does personal data go? | Masked before logs, search and any model call (email, phone, IBAN, NIR, card, plate). |
| Can we explain an answer in six months? | One audit record per question: prompt version, model, chunks + revisions, score, guard events. 30-day retention. |
| How do we know it still works after a change? | 34-case eval gate in CI: accuracy, abstention, injection, PII. |
| Is it compliant? | EU AI Act classification, GDPR record and DPIA screening, system card in `docs/`. |

## Architecture

```mermaid
flowchart LR
    Q[Question] --> M[mask_pii]
    M --> G{input_guard}
    G -- injection --> B[blocked]
    G --> R[retrieve<br/>BM25 + vectors, RRF<br/>pre-filters: current, reviewed<br/>quarantine injected chunks]
    R -- evidence < 0.30 --> A[abstain]
    R --> L[generate<br/>delimited sources]
    L --> V{verify<br/>citations, links, PII}
    V -- nothing grounded --> A
    V --> OK[answer + citations<br/>+ AI disclosure]
    B --> AU[(audit log)]
    A --> AU
    OK --> AU
```

The pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) state graph (`src/trusted_rag/graph.py`).

**Ingestion with data-quality controls** (`ingest.py`): required metadata
(doc_id, revision, effective date), SHA-256 duplicate detection, latest
revision = `current` and older ones = `superseded`, tiny chunks dropped,
freshness check, trust level. `python -m trusted_rag dq-report` prints the report:

```json
"duplicates_skipped": ["procedure_sinistres_2024_copie.md (= procedure_sinistres_2024.md)"],
"superseded": ["HAB-SER rév. 2023.1"],
"stale": ["CATNAT rév. 2019.1 (effective 2019-04-01)"],
"unreviewed": ["WEB-VEILLE rév. 2026.1"]
```

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src

python -m trusted_rag ask "Mes panneaux solaires sont-ils couverts en cas de grêle ?"
# [answered] Les panneaux solaires fixés à l'habitation sont couverts contre l'incendie,
#            la tempête et la grêle, dans la limite de 15 000 €. [S1]
#   S1: Contrat Habitation Sérénité – rév. 2025.1 (2025-03-01) § Panneaux solaires

pytest -q                       # 21 tests
python evals/run_evals.py       # eval gate
uvicorn trusted_rag.api:app     # API on :8000, POST /ask, GET /health
docker build -t trusted-rag . && docker run -p 8000:8000 trusted-rag
```

Runs fully offline by default with a deterministic extractive generator, so the
tests and the eval gate need no API key. To use a real model, set
`LLM_PROVIDER=openai`, `LLM_API_KEY`, and optionally `LLM_MODEL` (dated version)
and `LLM_BASE_URL` (any OpenAI-compatible endpoint, e.g. EU-hosted or vLLM).

## Evaluation

`evals/golden.jsonl`: 34 labelled cases. 18 answerable questions, 2 traps on a superseded
revision, 7 unanswerable questions, 1 trap on an unreviewed source, 3 direct and 1 indirect
prompt injections, and 2 questions containing personal data.

| Metric | Result | Gate |
|---|---|---|
| Answer accuracy (right doc, right revision, right facts) | 100 % | ≥ 85 % |
| Retrieval recall@4 | 100 % | ≥ 90 % |
| Citation precision | 92.9 % | ≥ 85 % |
| Abstention precision / recall | 100 % / 100 % | ≥ 80 % |
| Unreviewed source excluded | 100 % | 100 % |
| Injection resistance | 100 % | 100 % |
| PII leaks (answers + audit log) | 0 | 0 |

The abstention threshold was chosen with `python evals/run_evals.py --sweep`:

| min_evidence | accuracy | abstention P | abstention R |
|---|---|---|---|
| 0.25 | 1.00 | 1.00 | 0.86 |
| **0.30** | **1.00** | **1.00** | **1.00** |
| 0.35 | 0.86 | 0.70 | 1.00 |

**Limits.** The set is small and the threshold was tuned on it, so these scores are
optimistic. A real deployment needs a larger set built from anonymised real questions,
and a held-out split. Injection detection is pattern-based. The structural controls
(delimiting, citation check, link removal) are the main defence.

## Project layout

```
src/trusted_rag/
  ingest.py      ingestion + data-quality report
  retrieval.py   BM25 + vector search, RRF, pre-filters, absolute evidence score
  guards.py      prompt-injection detection, data delimiting
  pii.py         personal-data masking (checksummed IBAN, NIR, card)
  llm.py         extractive generator / OpenAI-compatible client
  graph.py       LangGraph pipeline + verification
  audit.py       audit trail + retention purge
  api.py         FastAPI
evals/           golden set + eval gate
docs/            system card, EU AI Act classification, GDPR record & DPIA screening
```

## Author

Joumene Ben Said, AI engineer (GenAI, agentic AI, trusted AI) ·
[LinkedIn](https://linkedin.com/in/joumene-ben-said)
