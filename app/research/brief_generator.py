"""One-page research brief synthesis and Python citation validation."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote
from pydantic import BaseModel, Field

from app.models.schemas import (
    BriefSection,
    CitationCheckResult,
    CitationEntry,
    ConflictRecord,
    ExtractedFact,
    ResearchBrief,
    ResearchQuestion,
    ResearchRequest,
    SourceCategory,
    SourceRecord,
    VerificationStatus,
)
from app.services.groq_client import GroqClient


class _KeyMetricOut(BaseModel):
    label: str
    value: str
    period: str
    citation_ref: str


class _SectionOut(BaseModel):
    heading: str
    bullets: list[str] = Field(default_factory=list)


class _BriefDraftOutput(BaseModel):
    title: str
    subtitle: str
    executive_summary: str
    key_metrics: list[_KeyMetricOut] = Field(default_factory=list)
    sections: list[_SectionOut] = Field(default_factory=list)
    conflicts_and_gaps: list[str] = Field(default_factory=list)


_BRIEF_SYSTEM = (
    "You are a senior market and economic research analyst writing a concise, executive ONE-PAGE research brief.\n"
    "Strict evidence rules:\n"
    "1. Use ONLY the validated facts and conflict/gap notes supplied in the prompt. NEVER invent numbers, trends, or forecasts.\n"
    "2. Attach inline numeric citations like [1] or [1, 2] directly next to EVERY numerical figure and material factual claim.\n"
    "3. Distinguish clearly between historical figures, current data, estimates, and forecasts.\n"
    "4. If a figure is marked Application-Derived, label it '(calculated)' and cite the underlying source numbers.\n"
    "5. Keep the brief crisp enough to fit comfortably on a single printed page: "
    "executive_summary <= 65 words; 3-4 key_metrics; 3-4 sections with 2-3 tight bullets each (each bullet <= 32 words)."
)


def build_citation_register(
    facts: list[ExtractedFact],
    sources_by_id: dict[str, SourceRecord],
) -> tuple[list[CitationEntry], dict[str, int]]:
    """
    Assign deterministic citation numbers [1], [2], ... to unique (source_id, page_number) references
    used by verified/derived facts. Returns (citations_list, fact_id_to_citation_num).
    """
    usable_facts = [
        f for f in facts
        if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.DERIVED}
    ]
    key_to_num: dict[tuple[str, Optional[int]], int] = {}
    entries_by_key: dict[tuple[str, Optional[int]], CitationEntry] = {}
    fact_to_cite: dict[str, int] = {}

    for fact in usable_facts:
        key = (fact.source_id, fact.pdf_page_number)
        if key not in key_to_num:
            num = len(key_to_num) + 1
            key_to_num[key] = num
            src = sources_by_id.get(fact.source_id)
            pub_date = src.publication_date if src else fact.reference_date
            filename = src.original_filename if src else fact.local_file_reference
            url = src.original_url if src else fact.original_url
            limitations = None
            clickable = None
            if fact.source_category == SourceCategory.INTERNET and url:
                clickable = url
            elif fact.source_category == SourceCategory.UPLOADED_PDF and filename:
                page_suffix = f"#page={fact.pdf_page_number}" if fact.pdf_page_number else ""
                clickable = f"/api/pdfs/{quote(filename)}{page_suffix}"
                if fact.pdf_page_number is None:
                    limitations = "Page reference could not be established."

            entries_by_key[key] = CitationEntry(
                citation_number=num,
                citation_id=f"CIT-{num:02d}",
                source_id=fact.source_id,
                source_title=src.title if src else fact.source_title,
                publisher=src.publisher if src else fact.publisher,
                publication_date=pub_date,
                source_category=fact.source_category,
                page_number=fact.pdf_page_number,
                original_url=url,
                original_filename=filename,
                supporting_claims=[fact.claim_or_indicator],
                clickable_link=clickable,
                limitations=limitations,
            )
        else:
            num = key_to_num[key]
            if fact.claim_or_indicator not in entries_by_key[key].supporting_claims:
                entries_by_key[key].supporting_claims.append(fact.claim_or_indicator)

        fact_to_cite[fact.fact_id] = num

    citations = sorted(entries_by_key.values(), key=lambda c: c.citation_number)
    return citations, fact_to_cite


def _extract_numeric_tokens(text: str) -> list[str]:
    """
    Extract substantive numerical figures from a sentence while ignoring citation tags [1],
    dates/years (2020-2035), and fiscal-year labels (FY25, FY2025-26, Q1).
    """
    # Strip bracketed citations like [1], [1, 2], [S1]
    cleaned = re.sub(r"\[[^\]]*\]", " ", text)
    # Strip FYxx / FYxxxx-xx / Q1-Q4 / 202x years when standalone
    cleaned = re.sub(r"\bFY\s?\d{2,4}(?:[-/]\d{2,4})?\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bQ[1-4]\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:19|20)\d{2}(?:[-/]\d{2,4})?\b", " ", cleaned)
    # Find remaining numbers
    nums = re.findall(r"(?<![A-Za-z])-?\d[\d,]*(?:\.\d+)?", cleaned)
    return [n.replace(",", "") for n in nums]


def _extract_citation_numbers(text: str) -> list[int]:
    nums: list[int] = []
    for grp in re.findall(r"\[([0-9,\s]+)\]", text):
        for part in grp.split(","):
            part = part.strip()
            if part.isdigit():
                nums.append(int(part))
    return nums


def validate_brief_citations(
    brief: ResearchBrief,
    facts: list[ExtractedFact],
) -> CitationCheckResult:
    """
    Verify that every numerical claim in the brief has a valid citation [N],
    that every [N] exists in the Citation Register, and that cited numbers appear
    in the supporting evidence of the cited sources.
    """
    valid_cite_nums = {c.citation_number for c in brief.citations}
    source_ids_by_cite = {c.citation_number: c.source_id for c in brief.citations}
    passages_by_source: dict[str, str] = {}
    for f in facts:
        if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.DERIVED}:
            passages_by_source[f.source_id] = (
                passages_by_source.get(f.source_id, "")
                + " "
                + f.supporting_passage
                + " "
                + (str(f.numerical_value) if f.numerical_value is not None else "")
                + " "
                + (f.raw_value_text or "")
            )

    text_units: list[str] = []
    for s in re.split(r"(?<=[.!?])\s+", brief.executive_summary):
        if s.strip():
            text_units.append(s.strip())
    for km in brief.key_metrics:
        text_units.append(f"{km.get('label', '')}: {km.get('value', '')} ({km.get('period', '')}) {km.get('citation_ref', '')}")
    for sec in brief.sections:
        for b in sec.bullets:
            text_units.append(b)

    total_num_claims = 0
    verified_num_claims = 0
    uncited_claims: list[str] = []
    invalid_refs: list[str] = []
    unmatched_numbers: list[str] = []

    for unit in text_units:
        cites = _extract_citation_numbers(unit)
        for c in cites:
            if c not in valid_cite_nums:
                invalid_refs.append(f"[{c}] in: {unit[:80]}")

        nums = _extract_numeric_tokens(unit)
        if not nums:
            continue
        total_num_claims += 1
        valid_cites_here = [c for c in cites if c in valid_cite_nums]
        if not valid_cites_here:
            uncited_claims.append(unit[:120])
            continue

        # Check that each number appears in at least one cited source's verified passage/value pool
        combined_cited_evidence = " ".join(
            passages_by_source.get(source_ids_by_cite[c], "") for c in valid_cites_here
        )
        missing_here = []
        for n in nums:
            n_clean = n.lstrip("+")
            if not re.search(rf"(?<![\d.]){re.escape(n_clean)}(?![\d])", combined_cited_evidence.replace(",", "")):
                missing_here.append(n)
        if missing_here:
            unmatched_numbers.append(f"{missing_here} in '{unit[:90]}'")
        else:
            verified_num_claims += 1

    passed = (not uncited_claims) and (not invalid_refs) and (not unmatched_numbers) and total_num_claims > 0
    return CitationCheckResult(
        total_numerical_claims=total_num_claims,
        verified_numerical_claims=verified_num_claims,
        uncited_claims=uncited_claims,
        invalid_citation_refs=invalid_refs,
        unmatched_numbers=unmatched_numbers,
        passed=passed,
    )


def _recency_sort_key(fact: ExtractedFact) -> tuple[int, int, int]:
    """Sort facts so latest years/dates and direct primary observations appear first."""
    text_for_year = f"{fact.reporting_period or ''} {fact.reference_date or ''} {fact.source_title}"
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", text_for_year)]
    fy_years = [2000 + int(y) for y in re.findall(r"\bFY(\d{2})\b", text_for_year, re.IGNORECASE)]
    max_year = max(years + fy_years) if (years or fy_years) else 0
    derived_rank = 0 if not fact.is_derived else -1
    cat_rank = 1 if fact.source_category == SourceCategory.INTERNET else 0
    return (max_year, cat_rank, derived_rank)


def generate_research_brief(
    run_id: str,
    request: ResearchRequest,
    questions: list[ResearchQuestion],
    facts: list[ExtractedFact],
    conflicts: list[ConflictRecord],
    sources_by_id: dict[str, SourceRecord],
    llm: GroqClient,
    model_used: str,
) -> ResearchBrief:
    """Synthesize a concise, cited one-page ResearchBrief strictly from validated facts."""
    usable_facts = sorted(
        [
            f for f in facts
            if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.DERIVED}
        ],
        key=_recency_sort_key,
        reverse=True,
    )
    citations, fact_to_cite = build_citation_register(usable_facts, sources_by_id)

    insufficient_qs = [q for q in questions if q.status == "insufficient_information"]

    if not usable_facts:
        return ResearchBrief(
            brief_id=f"BRIEF-{run_id}",
            title=f"{request.topic} — {request.geography}",
            subtitle="Research Brief (Insufficient Validated Evidence)",
            geography=request.geography,
            research_period=request.period,
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            model_used=model_used,
            executive_summary=(
                "No adequately verified quantitative or factual evidence could be established from the "
                "available uploaded reports and accessible internet sources for the requested scope."
            ),
            conflicts_and_gaps=[
                f"Insufficient evidence for {q.question_id} ({q.area}): {q.question}"
                for q in questions
            ],
            citations=[],
            citation_validation=CitationCheckResult(passed=False),
        )

    fact_lines: list[str] = []
    for f in usable_facts[:40]:
        cnum = fact_to_cite[f.fact_id]
        val_str = f"{f.numerical_value} {f.unit or ''}".strip() if f.is_numerical else "Qualitative"
        derived_tag = " [CALCULATED BY APPLICATION]" if f.is_derived else ""
        fact_lines.append(
            f"- {f.fact_id} [Cite: [{cnum}]] | {f.claim_or_indicator} | Value: {val_str} | "
            f"Period: {f.reporting_period or 'N/A'} | Type: {f.temporal_type.value}{derived_tag} | "
            f"Source: {f.source_title}"
        )

    conflict_lines = [
        f"- {c.conflict_id}: {c.indicator} ({c.reason}) — values: {c.values_summary}"
        for c in conflicts
    ]
    gap_lines = [
        f"- {q.question_id} ({q.area}): Insufficient verified evidence found."
        for q in insufficient_qs
    ]

    areas_str = ", ".join(request.areas_to_cover) if request.areas_to_cover else "Key findings, trends, risks, outlook"
    prompt = (
        f"Topic: {request.topic}\n"
        f"Geography: {request.geography}\n"
        f"Research Period: {request.period}\n"
        f"Requested Areas: {areas_str}\n\n"
        f"VALIDATED FACTS (cite ONLY using the exact [N] numbers shown):\n"
        + "\n".join(fact_lines)
        + ("\n\nDETECTED CONFLICTS / DIFFERENCES ACROSS SOURCES:\n" + "\n".join(conflict_lines) if conflict_lines else "")
        + ("\n\nINSUFFICIENT EVIDENCE GAPS:\n" + "\n".join(gap_lines) if gap_lines else "")
        + "\n\nSynthesize a crisp ONE-PAGE executive research brief grounded strictly in the validated facts above. "
        "Every numerical figure MUST include its [N] citation inline (e.g., '7.6% in FY26 [1]')."
    )

    draft = llm.generate_json(
        prompt=prompt,
        schema_model=_BriefDraftOutput,
        system_instruction=_BRIEF_SYSTEM,
        temperature=0.1,
    )

    brief = ResearchBrief(
        brief_id=f"BRIEF-{run_id}",
        title=draft.title.strip(),
        subtitle=draft.subtitle.strip(),
        geography=request.geography,
        research_period=request.period,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        model_used=model_used,
        executive_summary=draft.executive_summary.strip(),
        key_metrics=[km.model_dump() for km in draft.key_metrics[:4]],
        sections=[BriefSection(heading=s.heading.strip(), bullets=[b.strip() for b in s.bullets[:3]]) for s in draft.sections[:4]],
        conflicts_and_gaps=[g.strip() for g in draft.conflicts_and_gaps[:3]],
        citations=citations,
    )

    check = validate_brief_citations(brief, usable_facts)
    # If any numerical claim failed citation validation, run one targeted repair pass
    if not check.passed and (check.uncited_claims or check.invalid_citation_refs or check.unmatched_numbers):
        repair_prompt = (
            f"Review and fix the citation issues in this research brief draft.\n"
            f"Issues detected:\n"
            f"- Uncited numerical claims: {check.uncited_claims}\n"
            f"- Invalid citation refs: {check.invalid_citation_refs}\n"
            f"- Unmatched numbers not found in cited source: {check.unmatched_numbers}\n\n"
            f"Re-output the corrected JSON brief using ONLY these validated facts and exact [N] citation numbers:\n"
            + "\n".join(fact_lines)
            + f"\n\nCurrent draft JSON:\n{brief.model_dump_json(include={'title','subtitle','executive_summary','key_metrics','sections','conflicts_and_gaps'})}"
        )
        try:
            repaired = llm.generate_json(
                prompt=repair_prompt,
                schema_model=_BriefDraftOutput,
                system_instruction=_BRIEF_SYSTEM,
                temperature=0.05,
            )
            brief.executive_summary = repaired.executive_summary.strip()
            brief.key_metrics = [km.model_dump() for km in repaired.key_metrics[:4]]
            brief.sections = [BriefSection(heading=s.heading.strip(), bullets=[b.strip() for b in s.bullets[:3]]) for s in repaired.sections[:4]]
            brief.conflicts_and_gaps = [g.strip() for g in repaired.conflicts_and_gaps[:3]]
            check = validate_brief_citations(brief, usable_facts)
        except Exception:
            pass

    brief.citation_validation = check
    return brief
