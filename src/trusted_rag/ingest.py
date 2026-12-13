"""Ingestion with data-quality controls.

Each Markdown policy file carries a small front-matter header (doc_id, revision,
effective_date, ...). Ingestion:

* rejects documents with missing or invalid metadata,
* skips exact duplicates (SHA-256 of the file content),
* keeps only the latest revision of each doc_id as ``current``; older revisions
  are kept for audit but marked ``superseded`` and filtered out at retrieval,
* splits by section and drops empty or tiny chunks,
* flags documents older than the freshness limit,

and returns a data-quality report alongside the chunks.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    product: str
    revision: str
    effective_date: date
    section: str
    text: str
    source_file: str
    status: str  # "current" | "superseded"
    trust: str  # "reviewed" | "unreviewed"

    @property
    def ref(self) -> str:
        return f"{self.doc_id} rév. {self.revision} § {self.section}"


@dataclass
class QualityReport:
    files_seen: int = 0
    documents_indexed: int = 0
    chunks_indexed: int = 0
    duplicates_skipped: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    superseded: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    unreviewed: list[str] = field(default_factory=list)
    tiny_chunks_dropped: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def issues(self) -> int:
        return len(self.rejected) + len(self.stale)


@dataclass(frozen=True)
class _Doc:
    meta: dict[str, str]
    body: str
    path: Path
    digest: str


_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.S)


def _parse(path: Path) -> _Doc:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    m = _FRONT_MATTER.match(text)
    meta: dict[str, str] = {}
    body = text
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        body = m.group(2)
    return _Doc(meta=meta, body=body, path=path, digest=hashlib.sha256(raw).hexdigest())


def _sections(body: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    current, lines = "Introduction", []
    for line in body.splitlines():
        if line.startswith("## "):
            out.append((current, "\n".join(lines).strip()))
            current, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            lines.append(line)
    out.append((current, "\n".join(lines).strip()))
    return out


def _split(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    parts, buf = [], ""
    for p in paragraphs:
        if buf and len(buf) + len(p) + 1 > max_chars:
            parts.append(buf)
            buf = p
        else:
            buf = f"{buf}\n{p}".strip()
    if buf:
        parts.append(buf)
    return parts


def ingest(settings: Settings | None = None, today: date | None = None) -> tuple[list[Chunk], QualityReport]:
    settings = settings or Settings()
    today = today or date.today()
    report = QualityReport()

    docs: list[_Doc] = []
    seen_digests: dict[str, str] = {}
    for path in sorted(settings.corpus_dir.glob("*.md")):
        report.files_seen += 1
        doc = _parse(path)
        if doc.digest in seen_digests:
            report.duplicates_skipped.append(f"{path.name} (= {seen_digests[doc.digest]})")
            continue
        missing = [k for k in settings.required_metadata if not doc.meta.get(k)]
        if missing:
            report.rejected[path.name] = f"missing metadata: {', '.join(missing)}"
            continue
        try:
            date.fromisoformat(doc.meta["effective_date"])
        except ValueError:
            report.rejected[path.name] = "invalid effective_date"
            continue
        seen_digests[doc.digest] = path.name
        docs.append(doc)

    # Latest effective revision per doc_id is current; others are superseded.
    latest: dict[str, _Doc] = {}
    for doc in docs:
        key = doc.meta["doc_id"]
        if key not in latest or doc.meta["effective_date"] > latest[key].meta["effective_date"]:
            latest[key] = doc

    chunks: list[Chunk] = []
    for doc in docs:
        m = doc.meta
        status = "current" if latest[m["doc_id"]] is doc else "superseded"
        eff = date.fromisoformat(m["effective_date"])
        trust = m.get("trust", "unreviewed")
        label = f"{m['doc_id']} rév. {m['revision']}"
        if status == "superseded":
            report.superseded.append(label)
        elif (today - eff).days > settings.stale_after_days:
            report.stale.append(f"{label} (effective {eff.isoformat()})")
        if trust != "reviewed":
            report.unreviewed.append(label)

        n = 0
        for section, text in _sections(doc.body):
            for part in _split(text, settings.max_chunk_chars):
                if len(part) < settings.min_chunk_chars:
                    report.tiny_chunks_dropped += 1
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{m['doc_id']}@{m['revision']}#{n}",
                        doc_id=m["doc_id"],
                        title=m["title"],
                        product=m["product"],
                        revision=m["revision"],
                        effective_date=eff,
                        section=section,
                        text=part,
                        source_file=doc.path.name,
                        status=status,
                        trust=trust,
                    )
                )
                n += 1
        report.documents_indexed += 1

    report.chunks_indexed = len(chunks)
    return chunks, report
