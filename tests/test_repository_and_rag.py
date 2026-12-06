"""Tests for SQLite EvidenceStore, BM25, FAISS VectorRetriever, and HybridRetriever."""

from pathlib import Path

import numpy as np

from app.models.schemas import PassageRecord, RetrievalStatus, SourceCategory, SourceRecord
from app.rag.bm25_retriever import BM25Retriever, tokenize_financial_text
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.vector_retriever import VectorRetriever
from app.repository.evidence_store import EvidenceStore


def _deterministic_embed(texts: list[str], dim: int = 16) -> list[list[float]]:
    vecs = []
    for t in texts:
        v = np.zeros(dim, dtype=np.float32)
        low = t.lower()
        if "npa" in low or "banking" in low or "credit" in low:
            v[0] += 1.0
        if "gdp" in low or "growth" in low:
            v[1] += 1.0
        if "inflation" in low or "cpi" in low:
            v[2] += 1.0
        if "trade" in low or "export" in low:
            v[3] += 1.0
        v[4] = (len(t) % 10) * 0.05 + 0.1
        vecs.append(v.tolist())
    return vecs


def test_bm25_and_hybrid_retrieval_across_both_source_categories(tmp_path: Path):
    store = EvidenceStore(tmp_path / "test.db")
    pdf_src = SourceRecord(
        source_id="pdf_1",
        source_category=SourceCategory.UPLOADED_PDF,
        source_type="Multilateral Report",
        title="India Financial Sector Assessment (June 2025)",
        publisher="World Bank & IMF",
        original_filename="BOSIB.pdf",
        page_count=59,
        retrieval_status=RetrievalStatus.EXTRACTED,
        authority_score=0.95,
    )
    web_src = SourceRecord(
        source_id="web_1",
        source_category=SourceCategory.INTERNET,
        source_type="Central Bank",
        title="RBI Financial Stability Report",
        publisher="Reserve Bank of India",
        original_url="https://www.rbi.org.in/fsr",
        retrieval_status=RetrievalStatus.EXTRACTED,
        authority_score=0.98,
    )

    p1 = PassageRecord(
        passage_id="pdf_1_p12_c0",
        source_id="pdf_1",
        source_category=SourceCategory.UPLOADED_PDF,
        chunk_index=0,
        page_number=12,
        section_heading="Banking Soundness",
        text="Indian banks' gross NPA ratio fell to 2.8 percent and CRAR stood at 16.7 percent in FY24.",
    )
    p2 = PassageRecord(
        passage_id="pdf_1_p20_c1",
        source_id="pdf_1",
        source_category=SourceCategory.UPLOADED_PDF,
        chunk_index=1,
        page_number=20,
        section_heading="Trade",
        text="India's services exports expanded robustly alongside IT outsourcing.",
    )
    p3 = PassageRecord(
        passage_id="web_1_p0_c0",
        source_id="web_1",
        source_category=SourceCategory.INTERNET,
        chunk_index=0,
        page_number=None,
        section_heading="Credit & Asset Quality",
        text="RBI reported bank credit growth of 13.8 percent and gross NPA ratio of 2.5 percent in March 2026.",
    )

    store.upsert_source_and_passages(pdf_src, [p1, p2])
    store.upsert_source_and_passages(web_src, [p3])

    bm25 = BM25Retriever(tmp_path / "idx")
    bm25.build_partition(SourceCategory.UPLOADED_PDF, [p1, p2])
    bm25.build_partition(SourceCategory.INTERNET, [p3])

    vec = VectorRetriever(
        index_dir=tmp_path / "idx",
        store=store,
        embedding_model="test-emb",
        dim=16,
        embed_texts_fn=lambda texts: _deterministic_embed(texts, 16),
        embed_query_fn=lambda q: _deterministic_embed([q], 16)[0],
    )
    newly = vec.build_partition(SourceCategory.UPLOADED_PDF, [p1, p2])
    assert newly == 2
    # Second build should use SQLite cache (0 new embeddings)
    assert vec.build_partition(SourceCategory.UPLOADED_PDF, [p1, p2]) == 0
    vec.build_partition(SourceCategory.INTERNET, [p3])

    hybrid = HybridRetriever(store, bm25, vec)
    results = hybrid.retrieve("India banking gross NPA ratio credit growth", top_k=3)

    categories_returned = {r.source.source_category for r in results}
    assert SourceCategory.UPLOADED_PDF in categories_returned
    assert SourceCategory.INTERNET in categories_returned
    assert any("2.8 percent" in r.passage.text or "2.5 percent" in r.passage.text for r in results)


def test_financial_tokenizer_preserves_decimals_and_percentages():
    toks = tokenize_financial_text("Real GDP grew 7.6% in FY25-26.")
    assert "7.6%" in toks
    assert "7.6" in toks
    assert "fy25-26" in toks
    assert "fy25" in toks
