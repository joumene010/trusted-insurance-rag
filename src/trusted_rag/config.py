"""Central settings. Every threshold that changes behaviour lives here, so it is
versioned in git and recorded in the audit log with each answer."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Bump when the answer prompt or the answer rules change. Stored with every answer.
PROMPT_VERSION = "answer-v1.0"


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = PROJECT_ROOT / "data" / "policies"
    audit_path: Path = PROJECT_ROOT / "audit" / "audit.jsonl"

    # Ingestion / data quality
    max_chunk_chars: int = 700
    min_chunk_chars: int = 40
    stale_after_days: int = 3 * 365
    required_metadata: tuple[str, ...] = (
        "doc_id", "title", "product", "revision", "effective_date",
    )

    # Retrieval
    top_k: int = 4
    rrf_k: int = 60
    include_unreviewed: bool = False

    # Abstention: below this absolute evidence score the assistant says it does not know.
    min_evidence: float = 0.30

    # Audit retention (GDPR storage limitation)
    audit_retention_days: int = 30

    # LLM (only used when LLM_PROVIDER=openai)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini-2024-07-18"))
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    llm_timeout_s: float = 30.0
    llm_max_tokens: int = 500


DISCLOSURE = (
    "Réponse générée par un assistant IA à partir des conditions générales. "
    "Elle ne remplace pas votre contrat : vérifiez auprès de votre conseiller avant toute décision."
)
