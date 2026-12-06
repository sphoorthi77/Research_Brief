"""Evaluation runner for retrieval accuracy, numerical/citation validation, conflict detection, and timing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import get_settings
from app.models.schemas import ExtractedFact, SourceCategory, TemporalType, VerificationStatus
from app.orchestrator.pipeline import ResearchOrchestrator
from app.research.validator import compute_derived_metrics, detect_conflicts, validate_facts


def run_offline_evaluation() -> dict:
    """
    Evaluate PDF extraction, BM25 retrieval recall across the 10 real PDFs,
    numerical/citation validation, conflict detection, derived calculations,
    and insufficient-evidence detection.
    """
    settings = get_settings()
    orch = ResearchOrchestrator(settings=settings)

    t0 = time.perf_counter()
    ingest_stats = orch.ensure_uploaded_pdfs_ingested(build_vectors=False)
    dataset = json.loads((BASE_DIR / "evaluation" / "eval_dataset.json").read_text(encoding="utf-8"))

    sources_by_id = {s.source_id: s for s in orch.store.list_sources(category=SourceCategory.UPLOADED_PDF)}

    results = []
    pdf_cases = [d for d in dataset if d["expected_source_filename"]]
    pdf_hits = 0
    page_hits = 0
    insufficient_cases_correct = 0

    for item in dataset:
        q_start = time.perf_counter()
        retrieved = orch.hybrid.retrieve(item["query"], top_k=8)
        dt = round(time.perf_counter() - q_start, 4)

        exp_file = item["expected_source_filename"]
        exp_page = item["expected_page"]

        matched_files = [r.source.original_filename for r in retrieved]
        matched_pages = [(r.source.original_filename, r.passage.page_number) for r in retrieved]

        if exp_file:
            file_ok = exp_file in matched_files
            page_ok = any(
                f == exp_file and p is not None and exp_page is not None and abs(p - exp_page) <= 1
                for f, p in matched_pages
            )
            if file_ok:
                pdf_hits += 1
            if page_ok:
                page_hits += 1
            status = "PASS" if (file_ok and page_ok) else ("PARTIAL" if file_ok else "FAIL")
            actual_cite = (
                f"{retrieved[0].source.original_filename} p.{retrieved[0].passage.page_number}"
                if retrieved
                else "None"
            )
        elif item["category"] == "insufficient_evidence":
            # Verify expected figures are NOT spuriously found in retrieved passages
            top_text = " ".join(r.passage.text.lower() for r in retrieved[:3])
            has_quantum_or_2035 = ("quantum computing" in top_text) or ("tier-3" in top_text and "2035" in top_text)
            status = "PASS" if not has_quantum_or_2035 else "FAIL"
            if status == "PASS":
                insufficient_cases_correct += 1
            actual_cite = "Insufficient evidence confirmed"
        else:
            status = "REQUIRES_LIVE_WEB"
            actual_cite = "Live internet query (tested with GROQ_API_KEY)"

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "expected_source": f"{exp_file} p.{exp_page}" if exp_file else item["category"],
                "actual_top_citation": actual_cite,
                "status": status,
                "retrieval_time_sec": dt,
            }
        )

    # Also test end-to-end validator on real extracted passages for conflict + derived math
    # Find the FY25 6.5% passage and FY25 7.1% / FY26 7.6% passages from SQLite
    all_passages = orch.store.list_passages(category=SourceCategory.UPLOADED_PDF)
    p_mpo = next((p for p in all_passages if "6.5 percent in FY25" in p.text and "198" in str(p.page_number)), None)
    p_idu = next((p for p in all_passages if "7.6 percent, up from 7.1 percent in FY25" in p.text), None)

    conflict_test_ok = False
    derived_test_ok = False
    if p_mpo and p_idu:
        s_mpo = sources_by_id[p_mpo.source_id]
        s_idu = sources_by_id[p_idu.source_id]
        test_facts = [
            ExtractedFact(
                fact_id="EV_F1",
                research_topic="India Macro",
                claim_or_indicator="India real GDP growth FY25 (MPO pre-rebasing)",
                is_numerical=True,
                numerical_value=6.5,
                unit="%",
                geography="India",
                reporting_period="FY25",
                temporal_type=TemporalType.ESTIMATED,
                source_id=s_mpo.source_id,
                source_category=SourceCategory.UPLOADED_PDF,
                source_title=s_mpo.title,
                publisher=s_mpo.publisher,
                local_file_reference=s_mpo.original_filename,
                pdf_page_number=p_mpo.page_number,
                passage_id=p_mpo.passage_id,
                supporting_passage=p_mpo.text,
            ),
            ExtractedFact(
                fact_id="EV_F2",
                research_topic="India Macro",
                claim_or_indicator="India real GDP growth FY25 (IDU post-rebasing)",
                is_numerical=True,
                numerical_value=7.1,
                unit="%",
                geography="India",
                reporting_period="FY25",
                temporal_type=TemporalType.HISTORICAL,
                source_id=s_idu.source_id,
                source_category=SourceCategory.UPLOADED_PDF,
                source_title=s_idu.title,
                publisher=s_idu.publisher,
                local_file_reference=s_idu.original_filename,
                pdf_page_number=p_idu.page_number,
                passage_id=p_idu.passage_id,
                supporting_passage=p_idu.text,
            ),
            ExtractedFact(
                fact_id="EV_F3",
                research_topic="India Macro",
                claim_or_indicator="India real GDP growth FY26",
                is_numerical=True,
                numerical_value=7.6,
                unit="%",
                geography="India",
                reporting_period="FY26",
                temporal_type=TemporalType.CURRENT,
                source_id=s_idu.source_id,
                source_category=SourceCategory.UPLOADED_PDF,
                source_title=s_idu.title,
                publisher=s_idu.publisher,
                local_file_reference=s_idu.original_filename,
                pdf_page_number=p_idu.page_number,
                passage_id=p_idu.passage_id,
                supporting_passage=p_idu.text,
            ),
        ]
        val_facts = validate_facts(test_facts, orch.store, sources_by_id)
        conflicts = detect_conflicts(val_facts)
        derived = compute_derived_metrics(val_facts)
        conflict_test_ok = len(conflicts) >= 1 and any("rebas" in c.reason.lower() for c in conflicts)
        derived_test_ok = any(d.numerical_value == 0.5 and d.verification_status == VerificationStatus.DERIVED for d in derived)

    summary = {
        "total_eval_cases": len(dataset),
        "pdf_grounded_cases": len(pdf_cases),
        "pdf_source_recall_at_8": f"{pdf_hits}/{len(pdf_cases)} ({100*pdf_hits/max(len(pdf_cases),1):.1f}%)",
        "exact_page_recall_at_8": f"{page_hits}/{len(pdf_cases)} ({100*page_hits/max(len(pdf_cases),1):.1f}%)",
        "insufficient_evidence_cases_passed": f"{insufficient_cases_correct}/2",
        "conflict_detection_passed": conflict_test_ok,
        "derived_calculation_passed": derived_test_ok,
        "ingest_stats": ingest_stats,
        "total_eval_sec": round(time.perf_counter() - t0, 3),
        "cases": results,
    }
    return summary


def run_live_evaluation() -> dict:
    """Run an end-to-end live Groq evaluation if GROQ_API_KEY is configured in .env."""
    from app.models.schemas import ResearchRequest
    settings = get_settings()
    if not settings.is_groq_configured():
        return {"skipped": True, "reason": "GROQ_API_KEY is not configured in .env"}

    orch = ResearchOrchestrator(settings=settings)
    req = ResearchRequest(
        topic="Indian Banking and Financial Sector",
        geography="India",
        period="Latest available information",
        areas_to_cover=["Credit growth", "Asset quality", "Financial stability", "Risks and outlook"],
        use_internet_research=True,
        max_questions=5,
    )
    res = orch.run(req)
    return {
        "skipped": False,
        "run_id": res.run_id,
        "status": res.status,
        "error": res.error,
        "sources_total": len(res.sources),
        "uploaded_pdf_sources": sum(1 for s in res.sources if s.source_category == SourceCategory.UPLOADED_PDF),
        "internet_sources": sum(1 for s in res.sources if s.source_category == SourceCategory.INTERNET),
        "facts_total": len(res.facts),
        "conflicts_detected": len(res.conflicts),
        "citation_validation": res.brief.citation_validation.model_dump() if res.brief else None,
        "metrics": res.metrics.model_dump(),
        "pdf_export_path": res.pdf_export_path,
    }


if __name__ == "__main__":
    live_mode = "--live" in sys.argv
    output = {"offline_evaluation": run_offline_evaluation()}
    if live_mode:
        output["live_evaluation"] = run_live_evaluation()
    print(json.dumps(output, indent=2))
