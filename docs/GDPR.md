# GDPR – processing record and DPIA screening

*Template filled for this demo project. In a real deployment, the controller's
DPO validates the lawful basis, the retention periods and the DPIA decision.*

## Record of processing (Art. 30)

| Item | This project |
|---|---|
| Purpose | Answer questions about insurance contract conditions. |
| Data subjects | Users of the assistant (policyholders, advisors). |
| Personal data | Only what a user types into a question (e.g. email, phone, IBAN). It is not needed for the purpose. |
| Minimisation | Personal data is masked before logging, search or any model call (`pii.py`). The raw question is dropped from the pipeline state right after masking. |
| Recipients | None by default (offline generator). With `LLM_PROVIDER=openai`, the **masked** question and the retrieved contract text are sent to the configured endpoint (`LLM_BASE_URL`), which can point to an EU-hosted or self-hosted model. |
| Transfers outside the EU | None by default. To assess per provider if an external model is used. |
| Retention | Audit records: 30 days, then deleted (`purge-audit`). |
| Security | Masking, input validation, injection guards, non-root container, no secrets in code (`LLM_API_KEY` from the environment). |

## DPIA screening (Art. 35)

Checked against the usual DPIA criteria (evaluation or scoring, automated
decisions with legal effect, systematic monitoring, sensitive data, large scale,
data matching, vulnerable people, innovative technology, blocking a right or
contract):

| Criterion | Present? |
|---|---|
| Evaluation or scoring of people | No |
| Automated decision with legal or similar effect | No |
| Systematic monitoring | No |
| Sensitive data (health...) | No (out of scope; not collected) |
| Large scale | No (demo) |
| Matching or combining datasets | No |
| Vulnerable data subjects | No |
| Innovative technology (generative AI) | Yes |
| Prevents people from exercising a right or using a service | No |

One criterion out of nine: a full DPIA is not required for this demo. It should
be reconsidered with the DPO before production use with real customers,
especially if an external model provider receives the questions.
