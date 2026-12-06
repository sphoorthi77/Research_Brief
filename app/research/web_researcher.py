"""Internet source discovery using Groq Compound web search and URL extraction."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.ingestion.pdf_processor import chunk_text_blocks
from app.ingestion.web_extractor import classify_domain_authority, fetch_and_extract_url, resolve_redirect_url
from app.models.schemas import (
    PassageRecord,
    ResearchQuestion,
    ResearchRequest,
    RetrievalStatus,
    SourceCategory,
    SourceRecord,
)
from app.repository.evidence_store import EvidenceStore
from app.services.groq_client import GroqClient

logger = logging.getLogger(__name__)


def discover_and_retrieve_web_sources(
    request: ResearchRequest,
    questions: list[ResearchQuestion],
    llm: GroqClient,
    store: EvidenceStore,
    cache_dir: Path,
    max_sources: int = 10,
    timeout: int = 20,
) -> tuple[list[SourceRecord], list[PassageRecord], dict[str, Any]]:
    """
    Discover authoritative internet sources via Groq Compound web search,
    retrieve and extract actual webpage/PDF content, and persist into EvidenceStore.
    Never treats a search snippet as full report verification.
    """
    discovered_candidates: dict[str, dict[str, str]] = {}
    seen_queries: set[str] = set()
    discovery_errors: list[str] = []

    # Build deduplicated search queries grouped to avoid unnecessary repeated searches
    query_batches: list[tuple[str, str]] = []
    for q in questions:
        raw_q = q.search_queries[0] if q.search_queries else f"{request.topic} {request.geography} {q.area} {request.period}"
        norm_q = " ".join(raw_q.lower().split())
        if norm_q not in seen_queries:
            seen_queries.add(norm_q)
            query_batches.append((q.question_id, raw_q))

    # Cap search calls to keep latency & API usage efficient while covering all questions
    for qid, search_query in query_batches[: min(len(query_batches), 5)]:
        grounded_prompt = (
            f"Find authoritative, primary, and recent sources (central banks, government ministries, "
            f"regulatory authorities, multilateral institutions, official statistics, or reputable industry/financial "
            f"research) for: {search_query}. "
            f"Focus strictly on {request.geography} and {request.period}."
        )
        try:
            res = llm.search_with_grounding(grounded_prompt)
            for src in res.get("sources", []):
                raw_url = src.get("url", "").strip()
                if not raw_url:
                    continue
                resolved = resolve_redirect_url(raw_url, timeout=min(timeout, 10))
                if resolved not in discovered_candidates:
                    _, auth = classify_domain_authority(resolved)
                    discovered_candidates[resolved] = {
                        "url": resolved,
                        "title": src.get("title") or resolved,
                        "publisher": src.get("domain") or "",
                        "authority": str(auth),
                        "question_id": qid,
                    }
        except Exception as exc:
            logger.warning("Google Search grounding failed for %s: %s", qid, exc)
            discovery_errors.append(f"{qid}: {exc}")

    # Rank discovered URLs by authority score descending
    ranked_urls = sorted(
        discovered_candidates.values(),
        key=lambda d: float(d.get("authority", "0.5")),
        reverse=True,
    )[:max_sources]

    extracted_sources: list[SourceRecord] = []
    extracted_passages: list[PassageRecord] = []

    for item in ranked_urls:
        url = item["url"]
        existing = store.get_source_by_url(url)
        if existing and existing.retrieval_status == RetrievalStatus.EXTRACTED:
            passages = store.list_passages(source_ids=[existing.source_id])
            if passages:
                extracted_sources.append(existing)
                extracted_passages.extend(passages)
                continue

        src, passages = fetch_and_extract_url(
            url=url,
            cache_dir=cache_dir,
            hint_title=item.get("title"),
            hint_publisher=item.get("publisher") or None,
            timeout=timeout,
        )

        # If direct HTTP/Trafilatura extraction was blocked/thin, attempt Groq Compound browser fallback
        if src.retrieval_status in {RetrievalStatus.PAYWALLED_OR_BLOCKED, RetrievalStatus.INACCESSIBLE} and not passages:
            try:
                uc = llm.read_url_with_context(
                    url=url,
                    prompt=(
                        f"Extract factual text, key statistics, dates, and sections relevant to "
                        f"'{request.topic}' ({request.geography}, {request.period}) from this source verbatim. "
                        f"If the page is paywalled or inaccessible, state INACCESSIBLE."
                    ),
                )
                if uc.get("retrieved_ok") and len(uc.get("text", "")) >= 180 and "INACCESSIBLE" not in uc["text"][:40].upper():
                    uc_text = uc["text"]
                    uc_passages, _ = chunk_text_blocks(
                        text=uc_text,
                        source_id=src.source_id,
                        source_category=SourceCategory.INTERNET,
                    )
                    if uc_passages:
                        src.retrieval_status = RetrievalStatus.EXTRACTED
                        src.retrieval_note = f"Extracted {len(uc_passages)} passages via Groq Compound browser (direct HTTP status: {src.retrieval_status.value})."
                        src.file_hash = hashlib.sha256(uc_text.encode("utf-8")).hexdigest()
                        passages = uc_passages
            except Exception as exc:
                logger.info("URL Context fallback unavailable for %s: %s", url, exc)

        store.upsert_source_and_passages(src, passages)
        extracted_sources.append(src)
        extracted_passages.extend(passages)

    diagnostics = {
        "queries_executed": len(query_batches[: min(len(query_batches), 5)]),
        "candidate_urls_found": len(discovered_candidates),
        "urls_attempted": len(ranked_urls),
        "urls_extracted": sum(1 for s in extracted_sources if s.retrieval_status == RetrievalStatus.EXTRACTED),
        "urls_inaccessible_or_blocked": sum(1 for s in extracted_sources if s.retrieval_status != RetrievalStatus.EXTRACTED),
        "discovery_errors": discovery_errors,
    }
    return extracted_sources, extracted_passages, diagnostics
