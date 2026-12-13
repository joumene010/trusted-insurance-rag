# EU AI Act – use-case classification

*Engineering analysis for this demo project, not legal advice. In a real
deployment, the classification is confirmed with the legal team and the DPO.*

## The system

A conversational assistant that answers questions about the general conditions
of home and car insurance contracts, citing the contract text. It does not
assess risk, set prices, accept or refuse anyone, or decide on claims.

## Classification

| Question | Answer |
|---|---|
| Prohibited practice (Art. 5)? | No. No manipulation, social scoring or biometric use. |
| High-risk under Annex III, point 5(c)? | No. Point 5(c) covers AI used for **risk assessment and pricing of natural persons in life and health insurance**. This system covers home and car insurance and only explains contract terms. |
| Other Annex III areas (credit scoring, employment...)? | No. |
| Safety component of a regulated product (Annex I)? | No. |
| Interacts directly with people (Art. 50)? | **Yes.** Transparency obligation: users must know they are talking to an AI system. |

**Result: limited (transparency) risk.**

## What this means in practice

* **Transparency (Art. 50).** Every answer carries an AI disclosure
  (`DISCLOSURE` in `config.py`), shown by the API and the CLI. These obligations
  apply from 2 August 2026.
* **AI literacy (Art. 4).** Advisors using the tool should be told what it can
  and cannot do (see the system card).
* **Voluntary good practice** taken from the high-risk requirements even though
  they do not apply here: data governance (Art. 10, ingestion controls), record
  keeping (Art. 12, audit log), human oversight (Art. 14), accuracy and
  robustness testing (Art. 15, eval gate).

## When the classification would change

The system would need a new assessment if it were used to:

* assess risk or set prices for life or health insurance (Annex III 5(c), high-risk),
* evaluate creditworthiness (Annex III 5(b), high-risk),
* decide on claims or on accepting a customer.

Note: the application date of the Annex III high-risk obligations was postponed
to 2 December 2027 by the AI Act "Omnibus" amendments.
