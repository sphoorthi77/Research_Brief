"""Tests for web extraction, domain authority ranking, paywall/error transparency, and web PDF parsing."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf

from app.ingestion.web_extractor import classify_domain_authority, fetch_and_extract_url
from app.models.schemas import RetrievalStatus, SourceCategory


def test_domain_authority_classification():
    stype_rbi, score_rbi = classify_domain_authority("https://www.rbi.org.in/Scripts/FSR.aspx")
    stype_news, score_news = classify_domain_authority("https://www.reuters.com/world/india/economy")
    assert stype_rbi == "Central Bank"
    assert score_rbi > score_news


def test_html_extraction_via_trafilatura(tmp_path: Path):
    html_body = """
    <html><head><title>RBI Financial Stability Report 2026</title></head>
    <body><article>
    <h1>Reserve Bank of India Assessment</h1>
    <p>Scheduled commercial banks recorded credit growth of 14.2 percent year-on-year in FY26.
    Gross NPA ratio improved further to 2.5 percent as of March 2026, supported by strong provisioning
    and healthy capital buffers with CRAR at 16.8 percent across public and private sector banks.</p>
    </article></body></html>
    """
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.url = "https://www.rbi.org.in/reports/fsr-2026"
    mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    mock_resp.text = html_body
    mock_resp.content = html_body.encode("utf-8")

    with patch("app.ingestion.web_extractor.requests.get", return_value=mock_resp):
        src, passages = fetch_and_extract_url("https://www.rbi.org.in/reports/fsr-2026", cache_dir=tmp_path)

    assert src.source_category == SourceCategory.INTERNET
    assert src.retrieval_status == RetrievalStatus.EXTRACTED
    assert len(passages) >= 1
    assert "14.2 percent" in passages[0].text
    assert src.original_url == "https://www.rbi.org.in/reports/fsr-2026"


def test_paywalled_403_handled_transparently(tmp_path: Path):
    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.url = "https://www.ft.com/content/example-paywalled"
    mock_resp.headers = {"Content-Type": "text/html"}

    with patch("app.ingestion.web_extractor.requests.get", return_value=mock_resp):
        src, passages = fetch_and_extract_url("https://www.ft.com/content/example-paywalled", cache_dir=tmp_path)

    assert src.retrieval_status == RetrievalStatus.PAYWALLED_OR_BLOCKED
    assert passages == []
    assert "403" in (src.retrieval_note or "")


def test_remote_pdf_download_and_extraction(tmp_path: Path):
    pdf_bytes_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Ministry of Finance Economic Survey\n\nIndia CPI inflation averaged 4.6 percent in FY26.")
    pdf_bytes = doc.tobytes()
    doc.close()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.url = "https://finmin.nic.in/survey2026.pdf"
    mock_resp.headers = {"Content-Type": "application/pdf"}
    mock_resp.content = pdf_bytes

    with patch("app.ingestion.web_extractor.requests.get", return_value=mock_resp):
        src, passages = fetch_and_extract_url("https://finmin.nic.in/survey2026.pdf", cache_dir=tmp_path)

    assert src.source_category == SourceCategory.INTERNET
    assert src.retrieval_status == RetrievalStatus.EXTRACTED
    assert src.page_count == 1
    assert any("4.6 percent" in p.text for p in passages)
