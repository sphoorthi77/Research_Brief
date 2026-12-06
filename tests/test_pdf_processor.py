"""Tests for PyMuPDF PDF extraction, metadata detection, page preservation, and smart chunking."""

from pathlib import Path

from app.ingestion.pdf_processor import chunk_text_blocks, compute_file_hash, extract_pdf_document
from app.models.schemas import RetrievalStatus, SourceCategory

INPUT_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "input_pdfs"


def test_all_ten_input_pdfs_present_and_extractable():
    pdfs = sorted(INPUT_PDF_DIR.glob("*.pdf"))
    assert len(pdfs) == 10

    for pdf_path in pdfs:
        before_hash = compute_file_hash(pdf_path)
        src, passages = extract_pdf_document(pdf_path, source_category=SourceCategory.UPLOADED_PDF)
        after_hash = compute_file_hash(pdf_path)

        # Original PDFs must never be modified
        assert before_hash == after_hash
        assert src.original_filename == pdf_path.name
        assert src.page_count and src.page_count >= 20
        assert src.retrieval_status == RetrievalStatus.EXTRACTED
        assert len(passages) > 20
        assert src.title and "world bank document" not in src.title.lower()
        assert all(1 <= p.page_number <= src.page_count for p in passages if p.page_number is not None)


def test_bosib_fsap_metadata_and_page_numbers():
    fsap = INPUT_PDF_DIR / "BOSIB-606133f7-2e00-4696-9b41-57f3737d140d.pdf"
    src, passages = extract_pdf_document(fsap)
    assert "India Financial Sector Assessment" in src.title
    assert src.publisher == "World Bank & IMF"
    assert src.publication_date == "June 2025"
    assert src.page_count == 59
    assert any(p.page_number == 6 for p in passages)


def test_chunking_keeps_figures_with_units():
    text = (
        "1. EXECUTIVE SUMMARY\n\n"
        "India's real GDP growth accelerated to 7.6 percent in FY26, up from 7.1 percent in FY25. "
        "Scheduled commercial banks maintained a capital adequacy ratio (CRAR) of 16.7 percent in September 2024.\n\n"
        "Gross non-performing assets (GNPA) declined to a multi-year low of 2.6 percent."
    )
    chunks, heading = chunk_text_blocks(text, source_id="test_src", source_category=SourceCategory.UPLOADED_PDF, page_number=5, target_chars=140, max_chars=240)
    assert len(chunks) >= 1
    assert heading == "1. EXECUTIVE SUMMARY"
    # Verify '7.6 percent' is not split between '7.6' and 'percent'
    joined = " || ".join(c.text for c in chunks)
    assert "7.6 percent" in joined
    assert "2.6 percent" in joined
