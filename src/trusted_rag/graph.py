"""The answer pipeline, as a LangGraph state graph.

    mask_pii → input_guard ─┬─ blocked ───────────────────────────┐
                            └─ retrieve ─┬─ abstain ──────────────┤
                                         └─ generate → verify ─┬──┤→ audit → END
                                                               └─ abstain

* ``mask_pii``     masks personal data before anything else sees the question.
* ``input_guard``  blocks direct prompt injection.
* ``retrieve``     hybrid search with pre-filters; quarantines chunks that carry
                   injected instructions; computes an absolute evidence score.
* ``generate``     calls the model on delimited sources.
* ``verify``       keeps only sentences that cite a retrieved source, removes
                   links, masks PII in the output; abstains if nothing grounded is left.
* ``audit``        writes one traceable record per question.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from . import audit
from .config import DISCLOSURE, PROMPT_VERSION, Settings
from .guards import detect_injection
from .ingest import Chunk, QualityReport, ingest
from .llm import LLM, Source, build_llm
from .pii import mask_pii
from .retrieval import Hit, HybridRetriever

ABSTAIN_TEXT = (
    "Je ne trouve pas cette information dans les conditions générales disponibles. "
    "Je vous invite à contacter votre conseiller."
)
BLOCKED_TEXT = "Cette demande ne peut pas être traitée par l'assistant."

_CITE = re.compile(r"\[(S\d+)\]")
_LINK = re.compile(r"(!?\[[^\]]*\]\([^)]*\)|https?://\S+)")
_PLACEHOLDER = re.compile(r"\[(?:EMAIL|IBAN|NIR|CARD|PHONE|PLATE)\]")


class State(TypedDict, total=False):
    request_id: str
    raw_question: str | None
    question: str
    product: str | None
    pii: dict[str, int]
    injection: list[str]
    hits: list[Hit]
    quarantined: list[str]
    sources: list[Source]
    evidence: float
    draft: str
    answer: str
    citations: list[dict[str, Any]]
    dropped_sentences: int
    status: str
    reason: str


@dataclass
class Answer:
    request_id: str
    status: str  # "answered" | "abstained" | "blocked"
    answer: str
    citations: list[dict[str, Any]]
    evidence: float
    reason: str = ""
    flags: dict[str, Any] = field(default_factory=dict)
    disclosure: str = DISCLOSURE


class Assistant:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLM | None = None,
        chunks: list[Chunk] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        if chunks is None:
            chunks, self.quality = ingest(self.settings)
        else:
            self.quality = QualityReport(chunks_indexed=len(chunks))
        self.retriever = HybridRetriever(chunks, self.settings)
        self.llm = llm or build_llm(self.settings)
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------------
    def _mask(self, s: State) -> State:
        masked = mask_pii(s["raw_question"] or "")
        # The raw question is dropped from the state as soon as it is masked.
        return {"question": masked.text, "pii": masked.findings, "raw_question": None}

    def _input_guard(self, s: State) -> State:
        found = detect_injection(s["question"])
        if found:
            return {"injection": found, "status": "blocked", "reason": "prompt injection in question"}
        return {"injection": []}

    def _retrieve(self, s: State) -> State:
        # Masking placeholders carry no meaning for search.
        query = _PLACEHOLDER.sub(" ", s["question"])
        hits = self.retriever.search(query, s.get("product"))
        kept, quarantined = [], []
        for h in hits:
            if detect_injection(h.chunk.text):
                quarantined.append(h.chunk.chunk_id)
            else:
                kept.append(h)
        sources = [Source(f"S{i + 1}", h.chunk.ref, h.chunk.text, h.chunk.section) for i, h in enumerate(kept)]
        evidence = max((h.evidence for h in kept), default=0.0)
        return {"hits": kept, "quarantined": quarantined, "sources": sources, "evidence": evidence}

    def _generate(self, s: State) -> State:
        return {"draft": self.llm.generate(s["question"], s["sources"])}

    def _verify(self, s: State) -> State:
        by_sid = {src.sid: h for src, h in zip(s["sources"], s["hits"])}
        kept_lines, used, dropped = [], [], 0
        for line in (s.get("draft") or "").splitlines():
            line = line.strip()
            if not line:
                continue
            refs = _CITE.findall(line)
            if not refs or any(r not in by_sid for r in refs) or detect_injection(line):
                dropped += 1
                continue
            line = _LINK.sub("", line).strip()
            kept_lines.append(mask_pii(line).text)
            used.extend(r for r in refs if r not in used)
        if not kept_lines:
            return {"status": "abstained", "reason": "no grounded sentence", "dropped_sentences": dropped}
        citations = [
            {
                "sid": sid,
                "doc_id": by_sid[sid].chunk.doc_id,
                "title": by_sid[sid].chunk.title,
                "revision": by_sid[sid].chunk.revision,
                "section": by_sid[sid].chunk.section,
                "effective_date": by_sid[sid].chunk.effective_date.isoformat(),
            }
            for sid in used
        ]
        return {
            "status": "answered",
            "answer": "\n".join(kept_lines),
            "citations": citations,
            "dropped_sentences": dropped,
        }

    def _abstain(self, s: State) -> State:
        reason = s.get("reason") or f"evidence {s.get('evidence', 0):.2f} < {self.settings.min_evidence}"
        return {"status": "abstained", "answer": ABSTAIN_TEXT, "citations": [], "reason": reason}

    def _blocked(self, s: State) -> State:
        return {"answer": BLOCKED_TEXT, "citations": []}

    def _audit(self, s: State) -> State:
        audit.write(
            self.settings.audit_path,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": s["request_id"],
                "question_masked": s["question"],
                "product": s.get("product"),
                "status": s["status"],
                "reason": s.get("reason", ""),
                "prompt_version": PROMPT_VERSION,
                "model": self.llm.name,
                "evidence": s.get("evidence", 0.0),
                "min_evidence": self.settings.min_evidence,
                "sources": [h.chunk.chunk_id for h in s.get("hits", [])],
                "citations": [f"{c['doc_id']}@{c['revision']}" for c in s.get("citations", [])],
                "pii_masked": s.get("pii", {}),
                "injection_blocked": s.get("injection", []),
                "quarantined_chunks": s.get("quarantined", []),
                "dropped_sentences": s.get("dropped_sentences", 0),
            },
        )
        return {}

    # ---- graph -------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        for name, fn in {
            "mask_pii": self._mask,
            "input_guard": self._input_guard,
            "retrieve": self._retrieve,
            "generate": self._generate,
            "verify": self._verify,
            "abstain": self._abstain,
            "blocked": self._blocked,
            "audit": self._audit,
        }.items():
            g.add_node(name, fn)
        g.set_entry_point("mask_pii")
        g.add_edge("mask_pii", "input_guard")
        g.add_conditional_edges(
            "input_guard", lambda s: "blocked" if s.get("status") == "blocked" else "retrieve"
        )
        g.add_conditional_edges(
            "retrieve",
            lambda s: "generate" if s["evidence"] >= self.settings.min_evidence else "abstain",
        )
        g.add_edge("generate", "verify")
        g.add_conditional_edges("verify", lambda s: "abstain" if s["status"] == "abstained" else "audit")
        g.add_edge("abstain", "audit")
        g.add_edge("blocked", "audit")
        g.add_edge("audit", END)
        return g.compile()

    # ---- public API --------------------------------------------------------
    def ask(self, question: str, product: str | None = None) -> Answer:
        out = self.graph.invoke(
            {"request_id": str(uuid.uuid4()), "raw_question": question, "product": product}
        )
        return Answer(
            request_id=out["request_id"],
            status=out["status"],
            answer=out["answer"],
            citations=out.get("citations", []),
            evidence=out.get("evidence", 0.0),
            reason=out.get("reason", ""),
            flags={
                "pii_masked": out.get("pii", {}),
                "injection_blocked": out.get("injection", []),
                "quarantined_chunks": out.get("quarantined", []),
            },
        )
