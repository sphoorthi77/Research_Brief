"""Pydantic schemas for requests, sources, passages, facts, validation, briefs, and metrics."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class SourceCategory(str, Enum):
    UPLOADED_PDF = "uploaded_pdf"
    INTERNET = "internet"


class RetrievalStatus(str, Enum):
    EXTRACTED = "extracted"
    PARTIAL = "partial"
    INACCESSIBLE = "inaccessible"
    PAYWALLED_OR_BLOCKED = "paywalled_or_blocked"
    METADATA_ONLY = "metadata_only"
    FAILED = "failed"


class TemporalType(str, Enum):
    HISTORICAL = "historical"
    CURRENT = "current"
    ESTIMATED = "estimated"
    FORECAST = "forecast"
    UNKNOWN = "unknown"


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    FLAGGED = "flagged"
    REJECTED = "rejected"
    DERIVED = "derived"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    geography: str = Field(default="India", min_length=2, max_length=120)
    period: str = Field(default="Latest available information", min_length=2, max_length=120)
    areas_to_cover: list[str] = Field(default_factory=list)
    use_internet_research: bool = Field(default=True)
    max_questions: int = Field(default=6, ge=2, le=12)


class SourceRecord(BaseModel):
    source_id: str
    source_category: SourceCategory
    source_type: str  # e.g., "Multilateral Report", "Central Bank Report", "Government Publication", "News"
    title: str
    publisher: str
    publication_date: Optional[str] = None
    reporting_period: Optional[str] = None
    access_date: Optional[str] = None
    original_filename: Optional[str] = None
    local_file_path: Optional[str] = None
    original_url: Optional[str] = None
    page_count: Optional[int] = None
    low_text_pages: list[int] = Field(default_factory=list)
    retrieval_status: RetrievalStatus = RetrievalStatus.EXTRACTED
    retrieval_note: Optional[str] = None
    file_hash: Optional[str] = None
    authority_score: float = 0.5


class PassageRecord(BaseModel):
    passage_id: str
    source_id: str
    source_category: SourceCategory
    chunk_index: int
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    text: str
    char_count: int = 0


class RetrievedPassage(BaseModel):
    passage: PassageRecord
    source: SourceRecord
    bm25_score: float = 0.0
    vector_score: float = 0.0
    hybrid_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None


class ResearchQuestion(BaseModel):
    question_id: str
    area: str
    question: str
    information_needed: str
    search_queries: list[str] = Field(default_factory=list)
    status: Literal[
        "identified",
        "evidence_found",
        "evidence_retrieved",
        "evidence_validated",
        "insufficient_information",
    ] = "identified"
    notes: Optional[str] = None


class ExtractedFact(BaseModel):
    fact_id: str
    research_topic: str
    question_id: Optional[str] = None
    claim_or_indicator: str
    is_numerical: bool = False
    numerical_value: Optional[float] = None
    raw_value_text: Optional[str] = None
    unit: Optional[str] = None
    currency: Optional[str] = None
    geography: Optional[str] = None
    reporting_period: Optional[str] = None
    reference_date: Optional[str] = None
    temporal_type: TemporalType = TemporalType.UNKNOWN
    source_id: str
    source_category: SourceCategory
    source_title: str
    publisher: str
    original_url: Optional[str] = None
    local_file_reference: Optional[str] = None
    pdf_page_number: Optional[int] = None
    passage_id: str
    supporting_passage: str
    verification_status: VerificationStatus = VerificationStatus.FLAGGED
    validation_notes: list[str] = Field(default_factory=list)
    is_derived: bool = False
    formula: Optional[str] = None
    input_fact_ids: list[str] = Field(default_factory=list)


class ConflictRecord(BaseModel):
    conflict_id: str
    indicator: str
    geography: Optional[str] = None
    fact_ids: list[str]
    values_summary: list[dict[str, Any]]
    reason: str
    reconcilable: bool = False


class CitationEntry(BaseModel):
    citation_number: int
    citation_id: str
    source_id: str
    source_title: str
    publisher: str
    publication_date: Optional[str] = None
    source_category: SourceCategory
    page_number: Optional[int] = None
    original_url: Optional[str] = None
    original_filename: Optional[str] = None
    supporting_claims: list[str] = Field(default_factory=list)
    clickable_link: Optional[str] = None
    limitations: Optional[str] = None


class BriefSection(BaseModel):
    heading: str
    bullets: list[str] = Field(default_factory=list)
    narrative: Optional[str] = None


class CitationCheckResult(BaseModel):
    total_numerical_claims: int = 0
    verified_numerical_claims: int = 0
    uncited_claims: list[str] = Field(default_factory=list)
    invalid_citation_refs: list[str] = Field(default_factory=list)
    unmatched_numbers: list[str] = Field(default_factory=list)
    passed: bool = False


class ResearchBrief(BaseModel):
    brief_id: str
    title: str
    subtitle: str
    geography: str
    research_period: str
    generated_at: str
    model_used: str
    executive_summary: str
    key_metrics: list[dict[str, str]] = Field(default_factory=list)
    sections: list[BriefSection] = Field(default_factory=list)
    conflicts_and_gaps: list[str] = Field(default_factory=list)
    citations: list[CitationEntry] = Field(default_factory=list)
    citation_validation: CitationCheckResult = Field(default_factory=CitationCheckResult)


class TimingMetrics(BaseModel):
    initial_pdf_extraction_sec: float = 0.0
    indexing_sec: float = 0.0
    internet_discovery_sec: float = 0.0
    source_retrieval_extraction_sec: float = 0.0
    hybrid_retrieval_sec: float = 0.0
    fact_extraction_sec: float = 0.0
    validation_sec: float = 0.0
    brief_generation_sec: float = 0.0
    total_sec: float = 0.0


class ProgressEvent(BaseModel):
    stage: str
    status: Literal["pending", "in_progress", "completed", "warning", "failed"]
    message: str
    timestamp: str
    detail: Optional[dict[str, Any]] = None


class ResearchRunResult(BaseModel):
    run_id: str
    request: ResearchRequest
    status: Literal["queued", "running", "completed", "failed"]
    error: Optional[str] = None
    progress: list[ProgressEvent] = Field(default_factory=list)
    checklist: list[ResearchQuestion] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    brief: Optional[ResearchBrief] = None
    metrics: TimingMetrics = Field(default_factory=TimingMetrics)
    pdf_export_path: Optional[str] = None
