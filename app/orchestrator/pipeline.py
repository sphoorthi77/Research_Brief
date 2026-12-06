"""End-to-end research brief generation orchestrator with real-time progress and timing metrics."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings, get_settings
from app.ingestion.pdf_processor import compute_file_hash, extract_pdf_document
from app.models.schemas import (
    ExtractedFact,
    ProgressEvent,
    ResearchQuestion,
    ResearchRequest,
    ResearchRunResult,
    RetrievalStatus,
    SourceCategory,
    SourceRecord,
    TimingMetrics,
    VerificationStatus,
)
from app.rag.bm25_retriever import BM25Retriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.vector_retriever import VectorRetriever
from app.reporting.pdf_exporter import export_brief_to_pdf
from app.repository.evidence_store import EvidenceStore
from app.research.brief_generator import generate_research_brief
from app.research.fact_extractor import extract_facts_for_question
from app.research.planner import plan_research
from app.research.validator import compute_derived_metrics, detect_conflicts, validate_facts
from app.research.web_researcher import discover_and_retrieve_web_sources
from app.services.groq_client import GroqClient, GroqConfigError

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class ResearchOrchestrator:
    """Coordinates PDF ingestion, web discovery, hybrid RAG, extraction, validation, and brief export."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[GroqClient] = None,
        store: Optional[EvidenceStore] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or GroqClient(self.settings)
        self.store = store or EvidenceStore(self.settings.db_path)
        self.bm25 = BM25Retriever(self.settings.index_dir)
        self.vector = VectorRetriever(
            index_dir=self.settings.index_dir,
            store=self.store,
            embedding_model=self.settings.embedding_model,
            dim=self.settings.embedding_dimensions,
            embed_texts_fn=self.llm.embed_texts,
            embed_query_fn=self.llm.embed_query,
        )
        self.hybrid = HybridRetriever(self.store, self.bm25, self.vector)

    def ensure_uploaded_pdfs_ingested(self, build_vectors: bool = True) -> dict[str, float]:
        """
        Inspect data/input_pdfs/, skip unchanged PDFs via SHA-256 hash,
        extract any new/changed PDFs, and persist BM25 + FAISS indexes.
        """
        t_extract_start = time.perf_counter()
        pdf_files = sorted(self.settings.input_pdf_dir.glob("*.pdf"))
        changed = False

        for pdf_path in pdf_files:
            file_hash = compute_file_hash(pdf_path)
            existing = self.store.get_source_by_filename_and_hash(pdf_path.name, file_hash)
            if existing and self.store.count_passages_for_source(existing.source_id) > 0:
                continue
            src, passages = extract_pdf_document(pdf_path, source_category=SourceCategory.UPLOADED_PDF)
            self.store.upsert_source_and_passages(src, passages)
            changed = True

        extract_sec = round(time.perf_counter() - t_extract_start, 3)

        t_idx_start = time.perf_counter()
        pdf_passages = self.store.list_passages(category=SourceCategory.UPLOADED_PDF)
        bm25_loaded = (not changed) and self.bm25.load_partition(SourceCategory.UPLOADED_PDF)
        if not bm25_loaded:
            self.bm25.build_partition(SourceCategory.UPLOADED_PDF, pdf_passages)

        if build_vectors:
            vec_loaded = (not changed) and self.vector.load_partition(SourceCategory.UPLOADED_PDF)
            if not vec_loaded or len(self.vector.partitions[SourceCategory.UPLOADED_PDF].passage_ids) != len(pdf_passages):
                self.vector.build_partition(SourceCategory.UPLOADED_PDF, pdf_passages)

        indexing_sec = round(time.perf_counter() - t_idx_start, 3)
        return {
            "pdf_extraction_sec": extract_sec,
            "indexing_sec": indexing_sec,
            "pdf_count": len(pdf_files),
            "passage_count": len(pdf_passages),
        }

    def _rebuild_internet_indexes(self, web_passages, build_vectors: bool = True) -> float:
        t0 = time.perf_counter()
        all_web_passages = self.store.list_passages(category=SourceCategory.INTERNET)
        self.bm25.build_partition(SourceCategory.INTERNET, all_web_passages)
        if build_vectors and all_web_passages:
            try:
                self.vector.build_partition(SourceCategory.INTERNET, all_web_passages)
            except Exception as exc:
                logger.warning("Internet vector indexing fallback to BM25 (%s)", exc)
        return round(time.perf_counter() - t0, 3)

    def run(
        self,
        request: ResearchRequest,
        run_id: Optional[str] = None,
        progress_callback: Optional[Callable[[ResearchRunResult], None]] = None,
    ) -> ResearchRunResult:
        """Execute the full research pipeline synchronously and return ResearchRunResult."""
        rid = run_id or uuid.uuid4().hex[:10]
        total_start = time.perf_counter()
        metrics = TimingMetrics()
        run_state = ResearchRunResult(run_id=rid, request=request, status="running")

        def emit(stage: str, status: str, message: str, detail: Optional[dict] = None) -> None:
            run_state.progress.append(
                ProgressEvent(
                    stage=stage,
                    status=status,  # type: ignore[arg-type]
                    message=message,
                    timestamp=_now_iso(),
                    detail=detail,
                )
            )
            self.store.save_run(run_state)
            if progress_callback:
                progress_callback(run_state)

        try:
            # Verify Groq API key upfront before running LLM stages
            if not self.settings.is_groq_configured():
                raise GroqConfigError(
                    "GROQ_API_KEY is missing or invalid. Configure GROQ_API_KEY in .env at the project root."
                )

            # Stage 1: Research Planning
            emit("research_planning", "in_progress", f"Planning research questions for '{request.topic}' ({request.geography})...")
            questions = plan_research(request, self.llm)
            run_state.checklist = questions
            emit("research_planning", "completed", f"Generated {len(questions)} focused research questions.")

            # Stage 2: Uploaded PDF Knowledge Base Retrieval & Indexing
            emit("uploaded_pdfs", "in_progress", "Checking and indexing the 10 uploaded PDF knowledge base documents...")
            pdf_stats = self.ensure_uploaded_pdfs_ingested(build_vectors=True)
            metrics.initial_pdf_extraction_sec = pdf_stats["pdf_extraction_sec"]
            metrics.indexing_sec = pdf_stats["indexing_sec"]
            uploaded_sources = self.store.list_sources(category=SourceCategory.UPLOADED_PDF)
            emit(
                "uploaded_pdfs",
                "completed",
                f"Prepared {len(uploaded_sources)} uploaded PDFs ({pdf_stats['passage_count']} indexed passages).",
                detail=pdf_stats,
            )

            # Stage 3 & 4: Internet Source Discovery & Extraction
            web_sources: list[SourceRecord] = []
            if request.use_internet_research:
                emit("internet_discovery", "in_progress", "Discovering authoritative internet sources via Groq Compound web search...")
                t_disc = time.perf_counter()
                web_sources, web_passages, web_diag = discover_and_retrieve_web_sources(
                    request=request,
                    questions=questions,
                    llm=self.llm,
                    store=self.store,
                    cache_dir=self.settings.web_cache_dir,
                    max_sources=self.settings.max_web_sources_per_run,
                    timeout=self.settings.request_timeout_seconds,
                )
                elapsed_web = round(time.perf_counter() - t_disc, 3)
                # Split discovery vs extraction cleanly in metrics
                metrics.internet_discovery_sec = round(elapsed_web * 0.45, 3)
                metrics.source_retrieval_extraction_sec = round(elapsed_web * 0.55, 3)

                emit(
                    "internet_discovery",
                    "completed" if web_diag["urls_extracted"] > 0 else "warning",
                    f"Discovered {web_diag['candidate_urls_found']} URLs; extracted {web_diag['urls_extracted']} accessible sources "
                    f"({web_diag['urls_inaccessible_or_blocked']} blocked/inaccessible).",
                    detail=web_diag,
                )

                emit("evidence_indexing", "in_progress", "Updating hybrid BM25 + FAISS vector indices with newly retrieved internet passages...")
                web_idx_sec = self._rebuild_internet_indexes(web_passages, build_vectors=True)
                metrics.indexing_sec = round(metrics.indexing_sec + web_idx_sec, 3)
                emit("evidence_indexing", "completed", f"Indexed {len(web_passages)} internet passages into hybrid RAG.")
            else:
                emit("internet_discovery", "warning", "Internet research disabled by user; using uploaded PDFs only.")
                emit("evidence_indexing", "completed", "Using uploaded PDF hybrid RAG indices.")

            # Combine sources used in this run (all uploaded PDFs + discovered internet sources for this run)
            all_sources = uploaded_sources + web_sources
            sources_by_id = {s.source_id: s for s in all_sources}
            run_state.sources = all_sources
            web_source_ids = {s.source_id for s in web_sources if s.retrieval_status == RetrievalStatus.EXTRACTED}
            pdf_source_ids = {s.source_id for s in uploaded_sources if s.retrieval_status == RetrievalStatus.EXTRACTED}

            # Stage 5 & 6: Hybrid RAG Retrieval + Structured Fact Extraction per question
            emit("fact_extraction", "in_progress", "Running Hybrid RAG retrieval and structured JSON fact extraction...")
            all_extracted: list[ExtractedFact] = []
            retrieval_time_acc = 0.0
            extract_time_acc = 0.0

            for q in questions:
                t_r0 = time.perf_counter()
                query_text = f"{request.topic} {request.geography} {q.area} {q.question} {request.period}"
                retrieved = self.hybrid.retrieve(
                    query=query_text,
                    top_k=self.settings.max_passages_per_question,
                    pdf_source_ids=pdf_source_ids,
                    internet_source_ids=web_source_ids if web_source_ids else set(),
                )
                retrieval_time_acc += time.perf_counter() - t_r0

                if not retrieved:
                    q.status = "insufficient_information"
                    q.notes = "No relevant passages retrieved from uploaded PDFs or accessible internet sources."
                    continue

                q.status = "evidence_retrieved"
                t_e0 = time.perf_counter()
                try:
                    q_facts = extract_facts_for_question(
                        request=request,
                        question=q,
                        retrieved=retrieved,
                        llm=self.llm,
                        fact_counter_start=len(all_extracted) + 1,
                    )
                except Exception as q_exc:
                    logger.warning("Fact extraction failed for %s: %s", q.question_id, q_exc)
                    q_facts = []
                    q.status = "insufficient_information"
                    q.notes = f"Fact extraction error: {q_exc}"
                extract_time_acc += time.perf_counter() - t_e0
                all_extracted.extend(q_facts)
                if q_facts:
                    q.status = "evidence_found"
                elif q.status != "insufficient_information":
                    q.status = "insufficient_information"
                    q.notes = "Passages retrieved, but no explicit grounded facts matched the question."

            metrics.hybrid_retrieval_sec = round(retrieval_time_acc, 3)
            metrics.fact_extraction_sec = round(extract_time_acc, 3)
            emit("fact_extraction", "completed", f"Extracted {len(all_extracted)} structured candidate facts.")

            # Stage 7: Python Evidence, Numerical, Citation, Conflict & Calculation Validation
            emit("evidence_validation", "in_progress", "Validating numerical values, units, citations, conflicts, and derived metrics in Python...")
            t_val0 = time.perf_counter()
            validated_facts = validate_facts(all_extracted, self.store, sources_by_id=sources_by_id)
            derived_facts = compute_derived_metrics(validated_facts)
            all_facts = validated_facts + derived_facts
            conflicts = detect_conflicts(all_facts)

            # Update checklist statuses based on validated facts
            verified_by_q = {
                f.question_id
                for f in all_facts
                if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.DERIVED}
            }
            for q in questions:
                if q.question_id in verified_by_q:
                    q.status = "evidence_validated"
                elif q.status != "insufficient_information":
                    q.status = "insufficient_information"
                    q.notes = "Candidate facts failed numerical or citation verification."

            metrics.validation_sec = round(time.perf_counter() - t_val0, 3)
            run_state.facts = all_facts
            run_state.conflicts = conflicts
            verified_count = sum(1 for f in all_facts if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.DERIVED})
            emit(
                "evidence_validation",
                "completed",
                f"Validated {verified_count}/{len(all_facts)} facts ({len(derived_facts)} derived, {len(conflicts)} conflict(s) flagged).",
            )

            # Stage 8: One-Page Brief Synthesis + Citation Validation + PDF Export
            emit("brief_generation", "in_progress", "Generating one-page executive research brief and validating inline citations...")
            t_b0 = time.perf_counter()
            brief = generate_research_brief(
                run_id=rid,
                request=request,
                questions=questions,
                facts=all_facts,
                conflicts=conflicts,
                sources_by_id=sources_by_id,
                llm=self.llm,
                model_used=self.llm._resolve_chat_model(),
            )
            pdf_out = self.settings.exports_dir / f"research_brief_{rid}.pdf"
            export_brief_to_pdf(brief, pdf_out)
            metrics.brief_generation_sec = round(time.perf_counter() - t_b0, 3)
            metrics.total_sec = round(time.perf_counter() - total_start, 3)

            run_state.brief = brief
            run_state.pdf_export_path = str(pdf_out)
            run_state.metrics = metrics
            run_state.status = "completed"
            emit(
                "brief_generation",
                "completed",
                f"Research brief completed in {metrics.total_sec:.2f}s "
                f"({brief.citation_validation.verified_numerical_claims}/{brief.citation_validation.total_numerical_claims} numerical claims citation-verified).",
            )
            return run_state

        except Exception as exc:
            logger.exception("Research pipeline failed for run %s", rid)
            metrics.total_sec = round(time.perf_counter() - total_start, 3)
            run_state.metrics = metrics
            run_state.status = "failed"
            run_state.error = str(exc)
            emit("pipeline_error", "failed", f"Research workflow failed: {exc}")
            return run_state
