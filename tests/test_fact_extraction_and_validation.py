"""Tests for fact extraction validation, numerical checks, conflict detection, derived calculations, and citation checks."""

from pathlib import Path

from app.models.schemas import (
    BriefSection,
    CitationEntry,
    ExtractedFact,
    PassageRecord,
    ResearchBrief,
    RetrievalStatus,
    SourceCategory,
    SourceRecord,
    TemporalType,
    VerificationStatus,
)
from app.repository.evidence_store import EvidenceStore
from app.research.brief_generator import build_citation_register, validate_brief_citations
from app.research.validator import compute_derived_metrics, detect_conflicts, validate_facts


def _setup_store(tmp_path: Path) -> tuple[EvidenceStore, dict[str, SourceRecord]]:
    store = EvidenceStore(tmp_path / "val.db")
    s1 = SourceRecord(
        source_id="pdf_idu26",
        source_category=SourceCategory.UPLOADED_PDF,
        source_type="Multilateral Report",
        title="India Development Update (April 2026)",
        publisher="World Bank Group",
        publication_date="April 2026",
        original_filename="April-2026-India-Development-Update.pdf",
        page_count=54,
        retrieval_status=RetrievalStatus.EXTRACTED,
    )
    s2 = SourceRecord(
        source_id="web_rbi",
        source_category=SourceCategory.INTERNET,
        source_type="Central Bank",
        title="RBI Monetary Policy Report",
        publisher="Reserve Bank of India",
        publication_date="October 2026",
        original_url="https://www.rbi.org.in/mpr",
        retrieval_status=RetrievalStatus.EXTRACTED,
    )
    p1 = PassageRecord(
        passage_id="pdf_idu26_p7_c0",
        source_id="pdf_idu26",
        source_category=SourceCategory.UPLOADED_PDF,
        chunk_index=0,
        page_number=7,
        text="India's real GDP growth accelerated to 7.6 percent in FY26, up from 7.1 percent in FY25. Growth is projected at 6.8 percent in FY27.",
    )
    p2 = PassageRecord(
        passage_id="web_rbi_p0_c0",
        source_id="web_rbi",
        source_category=SourceCategory.INTERNET,
        chunk_index=0,
        page_number=None,
        text="RBI projects real GDP growth at 7.2 percent in FY26 based on high-frequency indicators.",
    )
    store.upsert_source_and_passages(s1, [p1])
    store.upsert_source_and_passages(s2, [p2])
    return store, {"pdf_idu26": s1, "web_rbi": s2}


def test_validation_rejects_hallucinated_numbers_and_reclassifies_forecasts(tmp_path: Path):
    store, sources = _setup_store(tmp_path)
    facts = [
        ExtractedFact(
            fact_id="F001",
            research_topic="Macro",
            claim_or_indicator="India real GDP growth FY26",
            is_numerical=True,
            numerical_value=7.6,
            unit="%",
            geography="India",
            reporting_period="FY26",
            temporal_type=TemporalType.CURRENT,
            source_id="pdf_idu26",
            source_category=SourceCategory.UPLOADED_PDF,
            source_title=sources["pdf_idu26"].title,
            publisher="World Bank Group",
            local_file_reference="April-2026-India-Development-Update.pdf",
            pdf_page_number=7,
            passage_id="pdf_idu26_p7_c0",
            supporting_passage="...",
        ),
        ExtractedFact(
            fact_id="F002",
            research_topic="Macro",
            claim_or_indicator="India real GDP growth FY27",
            is_numerical=True,
            numerical_value=6.8,
            unit="%",
            geography="India",
            reporting_period="FY27",
            temporal_type=TemporalType.HISTORICAL,  # Deliberately mislabeled; should flip to forecast
            source_id="pdf_idu26",
            source_category=SourceCategory.UPLOADED_PDF,
            source_title=sources["pdf_idu26"].title,
            publisher="World Bank Group",
            local_file_reference="April-2026-India-Development-Update.pdf",
            pdf_page_number=7,
            passage_id="pdf_idu26_p7_c0",
            supporting_passage="...",
        ),
        ExtractedFact(
            fact_id="F003",
            research_topic="Macro",
            claim_or_indicator="Hallucinated GDP figure",
            is_numerical=True,
            numerical_value=9.9,  # Not in passage
            unit="%",
            geography="India",
            reporting_period="FY26",
            temporal_type=TemporalType.CURRENT,
            source_id="pdf_idu26",
            source_category=SourceCategory.UPLOADED_PDF,
            source_title=sources["pdf_idu26"].title,
            publisher="World Bank Group",
            local_file_reference="April-2026-India-Development-Update.pdf",
            pdf_page_number=7,
            passage_id="pdf_idu26_p7_c0",
            supporting_passage="...",
        ),
    ]
    validated = validate_facts(facts, store, sources)
    assert validated[0].verification_status == VerificationStatus.VERIFIED
    assert validated[1].verification_status == VerificationStatus.VERIFIED
    assert validated[1].temporal_type == TemporalType.FORECAST
    assert validated[2].verification_status == VerificationStatus.REJECTED


def test_conflict_detection_and_derived_calculation(tmp_path: Path):
    store, sources = _setup_store(tmp_path)
    facts = [
        ExtractedFact(
            fact_id="F001",
            research_topic="Macro",
            claim_or_indicator="Real GDP growth FY25",
            is_numerical=True,
            numerical_value=7.1,
            unit="%",
            geography="India",
            reporting_period="FY25",
            temporal_type=TemporalType.HISTORICAL,
            source_id="pdf_idu26",
            source_category=SourceCategory.UPLOADED_PDF,
            source_title=sources["pdf_idu26"].title,
            publisher="World Bank Group",
            local_file_reference="April-2026-India-Development-Update.pdf",
            pdf_page_number=7,
            passage_id="pdf_idu26_p7_c0",
            supporting_passage="...",
        ),
        ExtractedFact(
            fact_id="F002",
            research_topic="Macro",
            claim_or_indicator="Real GDP growth FY26",
            is_numerical=True,
            numerical_value=7.6,
            unit="%",
            geography="India",
            reporting_period="FY26",
            temporal_type=TemporalType.CURRENT,
            source_id="pdf_idu26",
            source_category=SourceCategory.UPLOADED_PDF,
            source_title=sources["pdf_idu26"].title,
            publisher="World Bank Group",
            local_file_reference="April-2026-India-Development-Update.pdf",
            pdf_page_number=7,
            passage_id="pdf_idu26_p7_c0",
            supporting_passage="...",
        ),
        ExtractedFact(
            fact_id="F003",
            research_topic="Macro",
            claim_or_indicator="Real GDP growth FY26",
            is_numerical=True,
            numerical_value=7.2,
            unit="%",
            geography="India",
            reporting_period="FY26",
            temporal_type=TemporalType.FORECAST,
            source_id="web_rbi",
            source_category=SourceCategory.INTERNET,
            source_title=sources["web_rbi"].title,
            publisher="Reserve Bank of India",
            original_url="https://www.rbi.org.in/mpr",
            passage_id="web_rbi_p0_c0",
            supporting_passage="...",
        ),
    ]
    validated = validate_facts(facts, store, sources)
    derived = compute_derived_metrics(validated)
    conflicts = detect_conflicts(validated)

    assert len(derived) == 1
    assert derived[0].is_derived is True
    assert derived[0].numerical_value == 0.5
    assert derived[0].verification_status == VerificationStatus.DERIVED

    assert len(conflicts) == 1
    assert conflicts[0].indicator == "Real Gdp Growth"
    assert len(conflicts[0].fact_ids) == 3

    # Citation validation check
    citations, _ = build_citation_register(validated + derived, sources)
    brief_ok = ResearchBrief(
        brief_id="B1",
        title="India Macro",
        subtitle="Test",
        geography="India",
        research_period="FY25-FY26",
        generated_at="2026-12-06",
        model_used="test",
        executive_summary="India's real GDP growth reached 7.6% in FY26 [1], compared with 7.1% in FY25 [1].",
        key_metrics=[{"label": "FY26 GDP Growth", "value": "7.6%", "period": "FY26", "citation_ref": "[1]"}],
        sections=[BriefSection(heading="Overview", bullets=["RBI projected 7.2% growth for FY26 [2]."])],
        citations=citations,
    )
    res_ok = validate_brief_citations(brief_ok, validated + derived)
    assert res_ok.passed is True

    # Uncited number should fail citation validation
    brief_bad = brief_ok.model_copy(
        update={"executive_summary": "India's real GDP growth reached 7.6% in FY26 without citation."}
    )
    res_bad = validate_brief_citations(brief_bad, validated + derived)
    assert res_bad.passed is False
    assert len(res_bad.uncited_claims) == 1
