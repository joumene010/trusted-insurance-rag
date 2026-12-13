"""HTTP API (FastAPI).

    uvicorn trusted_rag.api:app --app-dir src

POST /ask      {"question": "...", "product": "auto" | "habitation" | null}
GET  /health   service status and data-quality summary
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import PROMPT_VERSION
from .graph import Assistant


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    product: Literal["auto", "habitation"] | None = None


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return Assistant()


app = FastAPI(title="Trusted insurance RAG", version="1.0.0")


@app.get("/health")
def health() -> dict:
    a = get_assistant()
    q = a.quality
    return {
        "status": "ok",
        "model": a.llm.name,
        "prompt_version": PROMPT_VERSION,
        "chunks_indexed": q.chunks_indexed,
        "data_quality_issues": q.issues,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return asdict(get_assistant().ask(req.question, req.product))
