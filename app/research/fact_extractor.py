"""Structured fact extraction from retrieved passages with strict repository reference validation."""

from __future__ import annotations

import logging
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator

from app.models.schemas import (
    ExtractedFact,
    ResearchQuestion,
    ResearchRequest,
    RetrievedPassage,
    TemporalType,
    VerificationStatus,
)
from app.services.groq_client import GroqClient

logger = logging.getLogger(__name__)


class _RawFactItem(BaseModel):
    claim_or_indicator: str
    is_numerical: bool = False
    numerical_value: Optional[float] = None
    raw_value_text: Optional[str] = None
    unit: Optional[str] = None
    currency: Optional[str] = None
    geography: Optional[str] = None
    reporting_period: Optional[str] = None
    reference_date: Optional[str] = None
    temporal_type: str = "unknown"
    source_id: str
    passage_id: str
    exact_quote: str


class _FactExtractionOutput(BaseModel):
    facts: list[_RawFactItem] = Field(default_factory=list)

    @field_validator("facts", mode="before")
    @classmethod
    def _filter_non_dict_items(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [item for item in value if isinstance(item, (dict, _RawFactItem))]
        return value


_EXTRACTOR_SYSTEM = (
    "You are a strict financial and economic fact extraction engine. "
    "Extract ONLY factual claims and numerical indicators that are EXPLICITLY stated in the provided evidence passages. "
    "Rules:\n"
    "1. Every fact MUST reference an exact source_id and passage_id from the provided list.\n"
    "2. Copy a verbatim supporting excerpt into exact_quote containing any numerical figure.\n"
    "3. Do NOT extrapolate, invent numbers, combine numbers across passages, or fill gaps from memory.\n"
    "4. Classify temporal_type accurately as one of: historical, current, estimated, forecast, unknown.\n"
    "5. Include exact unit (e.g., %, percent, bps, USD billion, INR lakh crore) and currency if present."
)


def _format_passages_prompt(passages: list[RetrievedPassage]) -> str:
    blocks: list[str] = []
    for rp in passages:
        src = rp.source
        p = rp.passage
        loc = f"Page {p.page_number}" if p.page_number else (src.original_url or "Web")
        blocks.append(
            f"--- PASSAGE ---\n"
            f"source_id: {src.source_id}\n"
            f"passage_id: {p.passage_id}\n"
            f"source_category: {src.source_category.value}\n"
            f"source_title: {src.title}\n"
            f"publisher: {src.publisher}\n"
            f"publication_date: {src.publication_date or 'Unknown'}\n"
            f"location: {loc}\n"
            f"section: {p.section_heading or 'N/A'}\n"
            f"text:\n{p.text[:950]}\n"
        )
    return "\n".join(blocks)


def _parse_temporal_type(val: str) -> TemporalType:
    cleaned = (val or "").strip().lower()
    for t in TemporalType:
        if t.value == cleaned:
            return t
    if "proj" in cleaned or "forecast" in cleaned or "outlook" in cleaned:
        return TemporalType.FORECAST
    if "est" in cleaned:
        return TemporalType.ESTIMATED
    return TemporalType.UNKNOWN


def extract_facts_for_question(
    request: ResearchRequest,
    question: ResearchQuestion,
    retrieved: list[RetrievedPassage],
    llm: GroqClient,
    fact_counter_start: int = 1,
) -> list[ExtractedFact]:
    """
    Extract structured facts from retrieved passages for a research question.
    Validates in Python that source_id and passage_id actually exist in the supplied pool.
    """
    if not retrieved:
        return []

    passage_map: dict[str, RetrievedPassage] = {rp.passage.passage_id: rp for rp in retrieved}
    prompt = (
        f"Research Topic: {request.topic}\n"
        f"Geography: {request.geography}\n"
        f"Target Timeframe: {request.period}\n"
        f"Research Question ({question.question_id} - {question.area}): {question.question}\n"
        f"Information Needed: {question.information_needed}\n\n"
        f"Extract up to 8 key facts (prioritizing quantitative figures, indicators, policy actions, and dated evidence) "
        f"from the passages below:\n\n"
        f"{_format_passages_prompt(retrieved)}"
    )

    output = llm.generate_json(
        prompt=prompt,
        schema_model=_FactExtractionOutput,
        system_instruction=_EXTRACTOR_SYSTEM,
    )

    extracted: list[ExtractedFact] = []
    idx = fact_counter_start
    for raw in output.facts:
        rp = passage_map.get(raw.passage_id)
        notes: list[str] = []
        if rp is None or rp.source.source_id != raw.source_id:
            # Reject/flag hallucinated or mismatched repository references immediately
            logger.warning(
                "Rejected extracted fact with invalid repository reference: source_id=%s, passage_id=%s",
                raw.source_id,
                raw.passage_id,
            )
            continue

        src = rp.source
        p = rp.passage
        supporting_text = p.text
        if raw.exact_quote and len(raw.exact_quote.strip()) > 15:
            # Prefer exact supporting passage from repository, recording quote match note
            if raw.exact_quote.strip()[:40].lower() not in supporting_text.lower():
                notes.append("Model quote excerpt did not match verbatim; anchored to full repository passage.")

        extracted.append(
            ExtractedFact(
                fact_id=f"F{idx:03d}",
                research_topic=request.topic,
                question_id=question.question_id,
                claim_or_indicator=raw.claim_or_indicator.strip(),
                is_numerical=bool(raw.is_numerical or raw.numerical_value is not None),
                numerical_value=raw.numerical_value,
                raw_value_text=raw.raw_value_text,
                unit=raw.unit,
                currency=raw.currency,
                geography=raw.geography or request.geography,
                reporting_period=raw.reporting_period,
                reference_date=raw.reference_date or src.publication_date,
                temporal_type=_parse_temporal_type(raw.temporal_type),
                source_id=src.source_id,
                source_category=src.source_category,
                source_title=src.title,
                publisher=src.publisher,
                original_url=src.original_url,
                local_file_reference=src.original_filename,
                pdf_page_number=p.page_number,
                passage_id=p.passage_id,
                supporting_passage=supporting_text,
                verification_status=VerificationStatus.FLAGGED,
                validation_notes=notes,
            )
        )
        idx += 1

    return extracted
