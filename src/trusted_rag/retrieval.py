"""Hybrid retrieval: BM25 (keywords) + vector similarity, fused with RRF.

* Pre-filters run *before* scoring: only ``current`` revisions, and only
  ``reviewed`` sources unless explicitly allowed. An optional product filter
  narrows the search further.
* Fusion uses Reciprocal Rank Fusion, so the two scores never need calibrating
  against each other.
* Each hit also gets an **absolute** evidence score (vector similarity plus
  query-term coverage), used to decide whether to answer or abstain. A relative
  score would always rate the best hit as 100 %, even when nothing is relevant.

The default embedder is a character n-gram TF-IDF model, so the project runs
offline with no model download. Any model with an ``encode`` method (for
example sentence-transformers) can be plugged in through ``Embedder``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Settings
from .ingest import Chunk

_STOPWORDS = set(
    """a au aux avec ce ces cette d dans de des du elle en est et il je l la le les leur
    lui ma mais me mes mon ne nos notre nous on ou par pas pour qu que qui sa se ses son
    sur ta te tes ton tu un une vos votre vous y est-ce quel quelle quels quelles combien
    comment quoi suis ai a-t-il t il-y-a ya mon ma faut dois doit peut peux puis-je je
    etre avoir fait the of and or to is what how""".split()
)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


_SUFFIXES = ("issement", "ements", "ement", "ations", "ation", "atrice", "ateur", "ees", "ee", "es", "er", "e")


def stem(token: str) -> str:
    """Very light French stemmer: 'indemnisé' and 'indemnisation' -> 'indemnis'."""
    if len(token) > 4 and token.endswith(("s", "x")):
        token = token[:-1]
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


# Small domain synonym map, applied after stemming (question wording -> policy wording).
SYNONYMS = {"temp": "delai", "dure": "delai", "joyau": "bijou"}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalise(text))
    out = []
    for t in tokens:
        if t in _STOPWORDS or len(t) < 2:
            continue
        st = stem(t)
        out.append(SYNONYMS.get(st, st))
    return out


class Embedder(Protocol):
    def fit(self, texts: Sequence[str]) -> None: ...
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Offline default: character n-grams, robust to French accents and plurals."""

    def __init__(self) -> None:
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalise, sublinear_tf=True)

    def fit(self, texts: Sequence[str]) -> None:
        self._vec.fit(texts)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        m = self._vec.transform(texts).toarray()
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in docs) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]
        # Terms never seen in the corpus get the highest weight: if the question
        # hinges on a word the policies never use, coverage must stay low.
        self.unseen_idf = max(self.idf.values(), default=1.0) + 1.0

    def weight(self, term: str) -> float:
        return self.idf.get(term, self.unseen_idf)

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            denom_base = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            for t in query:
                if t in tf:
                    f = tf[t]
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + denom_base)
        return out


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rrf: float
    bm25: float
    similarity: float
    coverage: float

    @property
    def evidence(self) -> float:
        """Absolute score in [0, 1]: vector similarity and IDF-weighted term coverage."""
        return round(0.5 * self.similarity + 0.5 * self.coverage, 4)


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self.settings = settings or Settings()
        self.chunks = list(chunks)
        self.embedder = embedder or TfidfEmbedder()
        texts = [self._index_text(c) for c in self.chunks]
        self.tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25(self.tokens)
        self.embedder.fit(texts)
        self.vectors = self.embedder.encode(texts)

    @staticmethod
    def _index_text(c: Chunk) -> str:
        return f"{c.title}. {c.section}. {c.text}"

    def _allowed(self, c: Chunk, product: str | None) -> bool:
        if c.status != "current":
            return False
        if c.trust != "reviewed" and not self.settings.include_unreviewed:
            return False
        if product and c.product not in (product, "general"):
            return False
        return True

    def search(self, query: str, product: str | None = None, top_k: int | None = None) -> list[Hit]:
        top_k = top_k or self.settings.top_k
        idx = [i for i, c in enumerate(self.chunks) if self._allowed(c, product)]
        if not idx:
            return []
        q_tokens = tokenize(query)
        bm = self.bm25.scores(q_tokens)[idx]
        sim = (self.vectors[idx] @ self.embedder.encode([query])[0]).astype(float)

        k = self.settings.rrf_k
        rank_bm = {i: r for r, i in enumerate(np.argsort(-bm))}
        rank_sim = {i: r for r, i in enumerate(np.argsort(-sim))}
        q_set = set(q_tokens)
        q_weight = sum(self.bm25.weight(t) for t in q_set) or 1.0

        hits = []
        for j, i in enumerate(idx):
            rrf = 1 / (k + rank_bm[j] + 1) + 1 / (k + rank_sim[j] + 1)
            matched = q_set & set(self.tokens[i])
            coverage = sum(self.bm25.weight(t) for t in matched) / q_weight if q_set else 0.0
            hits.append(Hit(self.chunks[i], rrf, float(bm[j]), float(sim[j]), coverage))
        hits.sort(key=lambda h: h.rrf, reverse=True)
        return hits[:top_k]
