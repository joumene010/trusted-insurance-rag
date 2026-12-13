from dataclasses import replace
from datetime import date

from trusted_rag.ingest import ingest
from trusted_rag.retrieval import HybridRetriever


def test_quality_report_on_sample_corpus(settings):
    chunks, report = ingest(settings, today=date(2026, 12, 13))
    assert report.duplicates_skipped == ["procedure_sinistres_2024_copie.md (= procedure_sinistres_2024.md)"]
    assert report.superseded == ["HAB-SER rév. 2023.1"]
    assert report.stale == ["CATNAT rév. 2019.1 (effective 2019-04-01)"]
    assert report.unreviewed == ["WEB-VEILLE rév. 2026.1"]
    assert not report.rejected
    assert all(len(c.text) >= settings.min_chunk_chars for c in chunks)


def test_documents_with_missing_metadata_are_rejected(tmp_path, settings):
    (tmp_path / "bad.md").write_text("---\ndoc_id: X\ntitle: Sans date\n---\n## A\nTexte assez long pour faire un segment valide.\n")
    (tmp_path / "tiny.md").write_text(
        "---\ndoc_id: T\ntitle: T\nproduct: auto\nrevision: 1\neffective_date: 2026-01-01\n---\n## A\ncourt\n"
    )
    chunks, report = ingest(replace(settings, corpus_dir=tmp_path))
    assert "bad.md" in report.rejected
    assert report.tiny_chunks_dropped == 1
    assert chunks == []


def test_superseded_and_unreviewed_never_retrieved(settings):
    chunks, _ = ingest(settings)
    retriever = HybridRetriever(chunks, settings)
    for q in ["frais de relogement", "recherche de fuite", "bris de glace 2027 forums"]:
        for hit in retriever.search(q, top_k=10):
            assert hit.chunk.status == "current"
            assert hit.chunk.trust == "reviewed"


def test_product_filter(settings):
    chunks, _ = ingest(settings)
    hits = HybridRetriever(chunks, settings).search("franchise", product="auto", top_k=10)
    assert hits and {h.chunk.product for h in hits} <= {"auto", "general"}


def test_evidence_is_absolute_not_relative(settings):
    chunks, _ = ingest(settings)
    retriever = HybridRetriever(chunks, settings)
    good = retriever.search("délai pour déclarer un vol")[0].evidence
    off_topic = retriever.search("recette de la tarte aux pommes")[0].evidence
    assert good > settings.min_evidence > off_topic
