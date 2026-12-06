"""Hybrid RAG retriever combining BM25 keyword search and FAISS semantic search via Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
from typing import Optional

from app.models.schemas import RetrievedPassage, SourceCategory
from app.rag.bm25_retriever import BM25Retriever, tokenize_financial_text
from app.rag.vector_retriever import VectorRetriever
from app.repository.evidence_store import EvidenceStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines BM25 keyword retrieval and FAISS semantic retrieval across BOTH
    uploaded-PDF and internet-source partitions using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        store: EvidenceStore,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> None:
        self.store = store
        self.bm25 = bm25
        self.vector = vector
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def _retrieve_partition(
        self,
        query: str,
        category: SourceCategory,
        candidate_k: int = 18,
        allowed_source_ids: Optional[set[str]] = None,
    ) -> list[RetrievedPassage]:
        bm25_hits = self.bm25.search(query, category=category, top_k=candidate_k)
        vec_hits: list[tuple[str, float]] = []
        if self.vector.partitions[category].passage_ids:
            try:
                vec_hits = self.vector.search(query, category=category, top_k=candidate_k)
            except Exception as exc:
                logger.warning("Vector search skipped for %s (%s); using BM25.", category.value, exc)

        bm25_map = {pid: (rank + 1, score) for rank, (pid, score) in enumerate(bm25_hits)}
        vec_map = {pid: (rank + 1, score) for rank, (pid, score) in enumerate(vec_hits)}
        all_pids = list(dict.fromkeys([pid for pid, _ in bm25_hits] + [pid for pid, _ in vec_hits]))

        q_tokens = set(tokenize_financial_text(query))
        results: list[RetrievedPassage] = []
        source_cache = {}

        for pid in all_pids:
            passage = self.store.get_passage(pid)
            if not passage:
                continue
            if allowed_source_ids is not None and passage.source_id not in allowed_source_ids:
                continue
            if passage.source_id not in source_cache:
                source_cache[passage.source_id] = self.store.get_source(passage.source_id)
            source = source_cache[passage.source_id]
            if not source:
                continue

            b_rank, b_score = bm25_map.get(pid, (None, 0.0))
            v_rank, v_score = vec_map.get(pid, (None, 0.0))

            rrf = 0.0
            if b_rank is not None:
                rrf += self.bm25_weight / (self.rrf_k + b_rank)
            if v_rank is not None:
                rrf += self.vector_weight / (self.rrf_k + v_rank)

            # Small exact-token / numeric overlap boost + authority tie-breaker
            p_tokens = set(tokenize_financial_text(passage.text))
            overlap_ratio = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
            hybrid_score = rrf * (1.0 + 0.25 * overlap_ratio) + 0.002 * source.authority_score

            results.append(
                RetrievedPassage(
                    passage=passage,
                    source=source,
                    bm25_score=b_score,
                    vector_score=v_score,
                    hybrid_score=round(hybrid_score, 6),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        results.sort(key=lambda r: r.hybrid_score, reverse=True)
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        pdf_source_ids: Optional[set[str]] = None,
        internet_source_ids: Optional[set[str]] = None,
    ) -> list[RetrievedPassage]:
        """
        Retrieve top-k passages across uploaded PDFs and internet sources,
        preserving balanced representation from both categories when both have evidence.
        """
        pdf_results = self._retrieve_partition(
            query,
            SourceCategory.UPLOADED_PDF,
            candidate_k=max(top_k * 2, 16),
            allowed_source_ids=pdf_source_ids,
        )
        web_results = self._retrieve_partition(
            query,
            SourceCategory.INTERNET,
            candidate_k=max(top_k * 2, 16),
            allowed_source_ids=internet_source_ids,
        )

        if not web_results:
            return pdf_results[:top_k]
        if not pdf_results:
            return web_results[:top_k]

        # Guarantee balanced representation (at least 2 from each if available) then rank by hybrid_score
        min_each = min(2, top_k // 2)
        selected: list[RetrievedPassage] = []
        seen_pids: set[str] = set()

        for item in pdf_results[:min_each] + web_results[:min_each]:
            if item.passage.passage_id not in seen_pids:
                selected.append(item)
                seen_pids.add(item.passage.passage_id)

        remaining_pool = sorted(
            [r for r in (pdf_results + web_results) if r.passage.passage_id not in seen_pids],
            key=lambda r: r.hybrid_score,
            reverse=True,
        )
        for item in remaining_pool:
            if len(selected) >= top_k:
                break
            selected.append(item)
            seen_pids.add(item.passage.passage_id)

        selected.sort(key=lambda r: r.hybrid_score, reverse=True)
        return selected[:top_k]
