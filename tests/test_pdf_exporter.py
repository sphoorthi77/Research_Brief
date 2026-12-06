"""Tests for ReportLab one-page PDF generation and clickable citation link annotations."""

from pathlib import Path

import pymupdf

from app.models.schemas import BriefSection, CitationEntry, ResearchBrief, SourceCategory
from app.reporting.pdf_exporter import export_brief_to_pdf


def test_pdf_export_is_single_page_with_clickable_links(tmp_path: Path):
    brief = ResearchBrief(
        brief_id="BRIEF-TEST1",
        title="Indian Banking and Financial Sector",
        subtitle="Executive Market Brief",
        geography="India",
        research_period="FY24–FY26",
        generated_at="2026-12-06 12:00 UTC",
        model_used="test-model",
        executive_summary=(
            "India's banking sector maintained strong resilience with gross NPA declining to 2.8% [1] "
            "and CRAR at 16.7% [1]. Bank credit expanded 14.2% year-on-year [2]."
        ),
        key_metrics=[
            {"label": "Gross NPA Ratio", "value": "2.8%", "period": "FY24", "citation_ref": "[1]"},
            {"label": "CRAR", "value": "16.7%", "period": "FY24", "citation_ref": "[1]"},
            {"label": "Credit Growth", "value": "14.2%", "period": "FY26", "citation_ref": "[2]"},
        ],
        sections=[
            BriefSection(
                heading="Asset Quality & Capital Adequacy",
                bullets=[
                    "Scheduled commercial banks improved asset quality as GNPA dropped to 2.8% [1].",
                    "Capital buffers remained well above regulatory minimums at 16.7% CRAR [1].",
                ],
            ),
            BriefSection(
                heading="Credit Growth & Stability Outlook",
                bullets=[
                    "Credit growth moderated to 14.2% alongside tighter unsecured lending norms [2].",
                ],
            ),
        ],
        conflicts_and_gaps=[
            "Reporting dates differ across FSAP (2024) [1] and RBI latest release (2026) [2].",
        ],
        citations=[
            CitationEntry(
                citation_number=1,
                citation_id="CIT-01",
                source_id="pdf_fsap",
                source_title="India Financial Sector Assessment (June 2025)",
                publisher="World Bank & IMF",
                publication_date="June 2025",
                source_category=SourceCategory.UPLOADED_PDF,
                page_number=15,
                original_filename="BOSIB-606133f7-2e00-4696-9b41-57f3737d140d.pdf",
                clickable_link="/api/pdfs/BOSIB-606133f7-2e00-4696-9b41-57f3737d140d.pdf#page=15",
            ),
            CitationEntry(
                citation_number=2,
                citation_id="CIT-02",
                source_id="web_rbi",
                source_title="RBI Financial Stability Report",
                publisher="Reserve Bank of India",
                publication_date="2026",
                source_category=SourceCategory.INTERNET,
                original_url="https://www.rbi.org.in/Scripts/FSR.aspx",
                clickable_link="https://www.rbi.org.in/Scripts/FSR.aspx",
            ),
        ],
    )

    out_pdf = tmp_path / "brief_test.pdf"
    export_brief_to_pdf(brief, out_pdf, base_url="http://127.0.0.1:8000")

    assert out_pdf.exists()
    doc = pymupdf.open(str(out_pdf))
    assert len(doc) == 1
    links = doc[0].get_links()
    uris = [lnk.get("uri", "") for lnk in links if lnk.get("uri")]
    doc.close()

    assert any("https://www.rbi.org.in/Scripts/FSR.aspx" in u for u in uris)
    assert any("BOSIB-606133f7-2e00-4696-9b41-57f3737d140d.pdf#page=15" in u for u in uris)
