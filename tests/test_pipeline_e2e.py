"""End-to-end orchestrator pipeline test using real SQLite, real PDFs, real Hybrid RAG, real Validator, and ReportLab PDF export."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pymupdf

from app.config import Settings
from app.models.schemas import ResearchRequest, VerificationStatus
from app.orchestrator.pipeline import ResearchOrchestrator
from app.research.brief_generator import _BriefDraftOutput, _KeyMetricOut, _SectionOut
from app.research.fact_extractor import _FactExtractionOutput, _RawFactItem
from app.research.planner import _PlannedQuestionItem, _ResearchPlanOutput


def _fake_embed(texts: list[str], dim: int = 16) -> list[list[float]]:
    vecs = []
    for t in texts:
        v = np.zeros(dim, dtype=np.float32)
        low = t.lower()
        for idx, kw in enumerate(["npa", "credit", "gdp", "inflation", "stability", "capital", "trade", "fiscal"]):
            if kw in low:
                v[idx] += 1.0
        v[15] = 0.25
        vecs.append(v.tolist())
    return vecs


def test_end_to_end_pipeline_with_real_pdfs(tmp_path: Path):
    # Use 2 real PDFs copied/linked into temp input dir to keep test fast and isolated
    src_pdfs = Path(__file__).resolve().parent.parent / "data" / "input_pdfs"
    in_dir = tmp_path / "pdfs"
    in_dir.mkdir()
    for name in ("April-2026-India-Development-Update.pdf", "IDU-26df18db-fc2b-4e0b-91ed-be8ced3d9bce.pdf"):
        (in_dir / name).write_bytes((src_pdfs / name).read_bytes())

    settings = Settings(
        input_pdf_dir=in_dir,
        processed_dir=tmp_path / "processed",
        web_cache_dir=tmp_path / "web_cache",
        groq_model="mock-groq",
        embedding_model="mock-emb",
        embedding_dimensions=16,
    )
    settings.is_groq_configured = lambda: True  # type: ignore[method-assign]

    mock_llm = MagicMock()
    mock_llm._resolve_chat_model.return_value = "mock-groq"
    mock_llm.embed_texts.side_effect = lambda texts, **kwargs: _fake_embed(texts, 16)
    mock_llm.embed_query.side_effect = lambda q: _fake_embed([q], 16)[0]

    def _mock_generate_json(prompt, schema_model, **kwargs):
        if schema_model is _ResearchPlanOutput:
            return _ResearchPlanOutput(
                questions=[
                    _PlannedQuestionItem(
                        area="Asset quality and credit growth",
                        question="What are the recent trends in India's banking gross NPA ratio and credit growth?",
                        information_needed="Gross NPA ratio and bank credit growth figures",
                        search_queries=["India bank gross NPA ratio credit growth 2026"],
                    ),
                    _PlannedQuestionItem(
                        area="Macroeconomic growth",
                        question="What was India's real GDP growth in FY25 and FY26?",
                        information_needed="Real GDP growth rate FY25 FY26",
                        search_queries=["India real GDP growth FY26 World Bank"],
                    ),
                ]
            )
        if schema_model is _FactExtractionOutput:
            # Parse passage_ids and source_ids directly from the prompt so quotes are grounded
            import re
            pairs = re.findall(r"source_id:\s*(\S+)\s*\npassage_id:\s*(\S+)", prompt)
            items = []
            for sid, pid in pairs:
                if "1.7 percent" in prompt or "gross" in prompt.lower():
                    if "1.8 percent" in prompt and "1.7 percent" in prompt:
                        items.append(
                            _RawFactItem(
                                claim_or_indicator="Scheduled commercial banks gross NPA ratio (March 2026)",
                                is_numerical=True,
                                numerical_value=1.8,
                                unit="%",
                                geography="India",
                                reporting_period="March 2026",
                                temporal_type="historical",
                                source_id=sid,
                                passage_id=pid,
                                exact_quote="1.8 percent in March 2026",
                            )
                        )
                        break
                if "7.6 percent" in prompt and "7.1 percent" in prompt:
                    items.append(
                        _RawFactItem(
                            claim_or_indicator="India real GDP growth FY25",
                            is_numerical=True,
                            numerical_value=7.1,
                            unit="%",
                            geography="India",
                            reporting_period="FY25",
                            temporal_type="historical",
                            source_id=sid,
                            passage_id=pid,
                            exact_quote="up from 7.1 percent in FY25",
                        )
                    )
                    items.append(
                        _RawFactItem(
                            claim_or_indicator="India real GDP growth FY26",
                            is_numerical=True,
                            numerical_value=7.6,
                            unit="%",
                            geography="India",
                            reporting_period="FY26",
                            temporal_type="current",
                            source_id=sid,
                            passage_id=pid,
                            exact_quote="accelerating to 7.6 percent, up from 7.1 percent in FY25",
                        )
                    )
                    break
            return _FactExtractionOutput(facts=items)

        if schema_model is _BriefDraftOutput:
            import re
            gdp_cite = re.search(r"\[Cite: \[(\d+)\]\]\s*\|\s*India real GDP growth", prompt)
            npa_cite = re.search(r"\[Cite: \[(\d+)\]\]\s*\|\s*Scheduled commercial banks gross NPA", prompt)
            c_gdp = gdp_cite.group(1) if gdp_cite else "1"
            c_npa = npa_cite.group(1) if npa_cite else "2"
            return _BriefDraftOutput(
                title="Indian Banking and Macroeconomic Brief",
                subtitle="Evidence-Grounded Sector Assessment",
                executive_summary=f"India's real GDP growth accelerated to 7.6% in FY26 from 7.1% in FY25 [{c_gdp}], while banking gross NPA ratios remained low at 1.8% in March 2026 [{c_npa}].",
                key_metrics=[
                    _KeyMetricOut(label="FY26 Real GDP Growth", value="7.6%", period="FY26", citation_ref=f"[{c_gdp}]"),
                    _KeyMetricOut(label="FY25 Real GDP Growth", value="7.1%", period="FY25", citation_ref=f"[{c_gdp}]"),
                    _KeyMetricOut(label="SCB Gross NPA Ratio", value="1.8%", period="Mar 2026", citation_ref=f"[{c_npa}]"),
                ],
                sections=[
                    _SectionOut(
                        heading="Macroeconomic Backdrop & Banking Quality",
                        bullets=[
                            f"Real GDP growth reached 7.6% in FY26 (+0.50 pp calculated vs FY25's 7.1%) [{c_gdp}].",
                            f"Scheduled commercial banks' gross NPA ratio declined to 1.8% by March 2026 [{c_npa}].",
                        ],
                    )
                ],
                conflicts_and_gaps=[],
            )
        raise AssertionError(f"Unexpected schema {schema_model}")

    mock_llm.generate_json.side_effect = _mock_generate_json

    orch = ResearchOrchestrator(settings=settings, llm=mock_llm)
    req = ResearchRequest(
        topic="Indian Banking and Macro",
        geography="India",
        period="FY25-FY26",
        areas_to_cover=["Asset quality", "Real GDP growth"],
        use_internet_research=False,
        max_questions=2,
    )
    res = orch.run(req, run_id="e2etest1")

    assert res.status == "completed"
    assert res.brief is not None
    assert res.brief.citation_validation.passed is True
    assert any(f.verification_status == VerificationStatus.DERIVED for f in res.facts)
    assert res.pdf_export_path and Path(res.pdf_export_path).exists()
    with pymupdf.open(res.pdf_export_path) as pdf_doc:
        assert len(pdf_doc) == 1
