"""PDF extraction, metadata detection, table-safe cleaning, and heading-aware chunking using PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import pymupdf

from app.models.schemas import PassageRecord, RetrievalStatus, SourceCategory, SourceRecord

_BOILERPLATE_PATTERNS = [
    re.compile(r"Public Disclosure Authorized", re.IGNORECASE),
    re.compile(r"FOR OFFICIAL USE ONLY", re.IGNORECASE),
    re.compile(r"\bOfficial Use Only\b", re.IGNORECASE),
    re.compile(r"\bRLD BANK GROUP\b", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*\|\s*$", re.MULTILINE),
]

_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:CHAPTER|SECTION|ANNEX|APPENDIX|VOLUME|PART)\s+[IVX0-9A-Z]+[^\n]{0,90}|"
    r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{3,85}|"
    r"[a-z]\.\s+[A-Z][^\n]{3,85}|"
    r"[IVX]+\.\s+[A-Z][^\n]{3,85}|"
    r"(?:EXECUTIVE SUMMARY|PREFACE|OUTLOOK|BACKGROUND|INTRODUCTION|KEY FINDINGS|INDIA)\b[^\n]{0,60}"
    r")$"
)

_DATE_MONTH_YEAR_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b",
    re.IGNORECASE,
)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for change detection."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_pdf_creation_date(raw_date: Optional[str]) -> Optional[str]:
    """Convert PDF metadata date string (e.g., D:20260408190913+05'30') to YYYY-MM."""
    if not raw_date:
        return None
    m = re.search(r"D:(\d{4})(\d{2})", raw_date)
    if m:
        year, month_num = m.group(1), int(m.group(2))
        months = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        if 1 <= month_num <= 12:
            return f"{months[month_num - 1]} {year}"
        return year
    return None


def _clean_text(text: str) -> str:
    """Remove repeated boilerplate watermarks and normalize excessive whitespace."""
    for pat in _BOILERPLATE_PATTERNS:
        text = pat.sub("", text)
    # Fix hyphenated line breaks like 'de-\nmand' -> 'demand' while keeping FY25-26 intact
    text = re.sub(r"([a-zA-Z])-\s*\n\s*([a-zA-Z])", r"\1\2", text)
    # Collapse 3+ newlines to 2, and multiple spaces/tabs to single space
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned_lines: list[str] = []
    for line in lines:
        if line:
            cleaned_lines.append(line)
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")
    return "\n".join(cleaned_lines).strip()


def _extract_page_text_ordered(page: pymupdf.Page) -> str:
    """Extract text from a PDF page in reading order using text blocks."""
    blocks = page.get_text("blocks")
    if not blocks:
        return ""
    # Filter text blocks (block_type == 0)
    text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0 and b[4].strip()]
    if not text_blocks:
        return ""

    # Sort primarily top-to-bottom in coarse bands (12pt) then left-to-right
    # This avoids scrambling multi-column sidebars while preserving horizontal table rows
    text_blocks.sort(key=lambda b: (round(b[1] / 12.0), round(b[0] / 20.0)))
    raw = "\n\n".join(b[4].strip() for b in text_blocks)
    return _clean_text(raw)


def _infer_pdf_metadata(
    doc: pymupdf.Document,
    file_path: Path,
    first_pages_text: list[str],
    source_category: SourceCategory = SourceCategory.UPLOADED_PDF,
) -> dict[str, Optional[str]]:
    """Infer accurate title, publisher, publication_date, reporting_period, and source_type."""
    meta = doc.metadata or {}
    joined_front = "\n".join(first_pages_text[:6])
    fname = file_path.name

    # 1. Publication date: check cover/copyright pages (pages 1-2) first, then MPO header, then PDF creationDate
    pub_date: Optional[str] = None
    for page_txt in first_pages_text[:2]:
        m = _DATE_MONTH_YEAR_RE.search(page_txt)
        if m:
            pub_date = f"{m.group(1).capitalize()} {m.group(2)}"
            break
    if not pub_date:
        m_mpo = re.search(r"MPO\s+(\d{2})/(20\d{2})", "\n".join(first_pages_text[:2]))
        if m_mpo:
            month_num = int(m_mpo.group(1))
            months = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ]
            if 1 <= month_num <= 12:
                pub_date = f"{months[month_num - 1]} {m_mpo.group(2)}"
    if not pub_date:
        pub_date = _parse_pdf_creation_date(meta.get("creationDate"))
    if not pub_date:
        for page_txt in first_pages_text[2:4]:
            m = _DATE_MONTH_YEAR_RE.search(page_txt)
            if m:
                pub_date = f"{m.group(1).capitalize()} {m.group(2)}"
                break
    if not pub_date:
        m_yr = re.search(r"©\s*(20\d{2})", joined_front)
        if m_yr:
            pub_date = m_yr.group(1)

    # 2. Publisher
    publisher = (meta.get("author") or "").strip()
    if "IMF" in joined_front and "World Bank" in joined_front and "FSAP" in joined_front:
        publisher = "World Bank & IMF"
    elif "World Bank" in joined_front or "World Bank" in publisher:
        publisher = "World Bank Group"
    elif not publisher:
        publisher = "Unknown Publisher"

    # 3. Title (avoid generic 'World Bank Document' or empty metadata)
    raw_title = (meta.get("title") or "").strip()
    generic_titles = {"", "world bank document", "untitled", "document"}
    title = ""
    if raw_title.lower() not in generic_titles:
        title = raw_title
    else:
        front_p1_p3 = "\n".join(first_pages_text[:3])
        if "FINANCIAL SECTOR ASSESSMENT" in joined_front.upper() and "INDIA" in joined_front.upper():
            title = "India Financial Sector Assessment"
        elif "Becoming a High-Income Economy in a Generation" in joined_front:
            title = "India Country Economic Memorandum: Becoming a High-Income Economy in a Generation"
        elif "MACRO POVERTY OUTLOOK" in joined_front.upper():
            if "MPO 04/" in front_p1_p3 or ("South Asia" in front_p1_p3 and "Developing World" in front_p1_p3 and len(doc) <= 40):
                title = "Macro Poverty Outlook: South Asia"
            else:
                title = "Macro Poverty Outlook: Country-by-country Analysis and Projections for the Developing World"
        elif "INDIA DEVELOPMENT UPDATE" in joined_front.upper():
            if "trade opportunities in a changing global context" in joined_front.lower():
                title = "India Development Update: India's Trade Opportunities in a Changing Global Context"
            else:
                title = "India Development Update"
        elif "GLOBAL ECONOMIC PROSPECTS" in joined_front.upper():
            title = "Global Economic Prospects"
        else:
            first_line = next((ln.strip() for ln in joined_front.splitlines() if len(ln.strip()) > 8), "")
            title = first_line[:120] if first_line else file_path.stem.replace("-", " ").replace("_", " ")

    if pub_date and pub_date.lower() not in title.lower():
        title = f"{title} ({pub_date})"

    # 4. Reporting period detection
    fy_matches = re.findall(r"\bFY\d{2}(?:/\d{2}|-\d{2})?\b", joined_front)
    years_mentioned = sorted(set(re.findall(r"\b202[0-9]\b", joined_front)))
    reporting_period: Optional[str] = None
    if fy_matches:
        unique_fy = list(dict.fromkeys(fy_matches))[:4]
        reporting_period = ", ".join(unique_fy)
    elif years_mentioned:
        reporting_period = f"{years_mentioned[0]}–{years_mentioned[-1]}" if len(years_mentioned) > 1 else years_mentioned[0]
    elif pub_date:
        reporting_period = pub_date

    # 5. Source type
    source_type = "Multilateral Report"
    if "IMF" in publisher:
        source_type = "Joint Multilateral Assessment (World Bank / IMF)"
    elif source_category == SourceCategory.INTERNET:
        source_type = "Internet PDF Report"

    return {
        "title": title,
        "publisher": publisher,
        "publication_date": pub_date,
        "reporting_period": reporting_period,
        "source_type": source_type,
        "original_filename": fname,
    }


def _detect_heading(paragraph: str) -> Optional[str]:
    """Return paragraph text if it looks like a section heading."""
    first_line = paragraph.splitlines()[0].strip()
    if len(first_line) <= 95 and _HEADING_RE.match(first_line):
        return first_line
    return None


def chunk_text_blocks(
    text: str,
    source_id: str,
    source_category: SourceCategory,
    page_number: Optional[int] = None,
    initial_heading: Optional[str] = None,
    starting_chunk_index: int = 0,
    target_chars: int = 900,
    max_chars: int = 1350,
    overlap_chars: int = 130,
) -> tuple[list[PassageRecord], Optional[str]]:
    """
    Split text into coherent chunks at paragraph/sentence boundaries.
    Preserves numerical figures with their surrounding explanations and tracks section headings.
    """
    if not text or len(text.strip()) < 25:
        return [], initial_heading

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    # Expand overly long single paragraphs into sentence groups so chunks stay within max_chars
    normalized_units: list[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            normalized_units.append(p)
        else:
            # Split at sentence end followed by space and uppercase/digit (avoid splitting decimals like 7.6)
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", p)
            buf = ""
            for s in sentences:
                if len(buf) + len(s) + 1 <= target_chars:
                    buf = f"{buf} {s}".strip()
                else:
                    if buf:
                        normalized_units.append(buf)
                    buf = s
            if buf:
                normalized_units.append(buf)

    passages: list[PassageRecord] = []
    current_heading = initial_heading
    buffer_parts: list[str] = []
    chunk_idx = starting_chunk_index

    def flush_buffer(carry_overlap: bool = True) -> None:
        nonlocal buffer_parts, chunk_idx
        combined = "\n\n".join(buffer_parts).strip()
        if len(combined) < 25:
            return
        passage_id = f"{source_id}_p{page_number or 0}_c{chunk_idx}"
        passages.append(
            PassageRecord(
                passage_id=passage_id,
                source_id=source_id,
                source_category=source_category,
                chunk_index=chunk_idx,
                page_number=page_number,
                section_heading=current_heading,
                text=combined,
                char_count=len(combined),
            )
        )
        chunk_idx += 1
        if carry_overlap and overlap_chars > 0:
            # Keep tail sentence(s) for continuity without slicing numbers
            tail = combined[-overlap_chars:]
            dot_pos = tail.find(". ")
            if dot_pos != -1 and dot_pos < len(tail) - 20:
                tail = tail[dot_pos + 2 :].strip()
            buffer_parts = [tail] if len(tail) >= 30 else []
        else:
            buffer_parts = []

    for unit in normalized_units:
        heading = _detect_heading(unit)
        if heading:
            if sum(len(x) for x in buffer_parts) >= 200:
                flush_buffer(carry_overlap=False)
            current_heading = heading

        current_len = sum(len(x) for x in buffer_parts) + 2 * len(buffer_parts)
        if buffer_parts and (current_len + len(unit) > max_chars or (current_len >= target_chars and len(unit) > 120)):
            flush_buffer(carry_overlap=True)
        buffer_parts.append(unit)

    if buffer_parts:
        flush_buffer(carry_overlap=False)

    return passages, current_heading


def extract_pdf_document(
    file_path: Path,
    source_id: Optional[str] = None,
    source_category: SourceCategory = SourceCategory.UPLOADED_PDF,
    original_url: Optional[str] = None,
    access_date: Optional[str] = None,
) -> tuple[SourceRecord, list[PassageRecord]]:
    """
    Extract metadata, page-level text, low-text/scanned page diagnostics,
    and smart chunks from a PDF file using PyMuPDF without modifying the original PDF.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    file_hash = compute_file_hash(file_path)
    sid = source_id or f"pdf_{file_hash[:12]}"

    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        return (
            SourceRecord(
                source_id=sid,
                source_category=source_category,
                source_type="Unreadable PDF",
                title=file_path.name,
                publisher="Unknown",
                original_filename=file_path.name,
                local_file_path=str(file_path),
                original_url=original_url,
                access_date=access_date,
                page_count=0,
                retrieval_status=RetrievalStatus.FAILED,
                retrieval_note=f"Failed to open PDF: {exc}",
                file_hash=file_hash,
                authority_score=0.9 if source_category == SourceCategory.UPLOADED_PDF else 0.7,
            ),
            [],
        )

    try:
        page_count = len(doc)
        page_texts: list[str] = []
        low_text_pages: list[int] = []

        for idx in range(page_count):
            page = doc[idx]
            cleaned = _extract_page_text_ordered(page)
            page_texts.append(cleaned)
            if len(cleaned.strip()) < 30:
                low_text_pages.append(idx + 1)

        inferred = _infer_pdf_metadata(doc, file_path, page_texts, source_category=source_category)
    finally:
        doc.close()

    all_passages: list[PassageRecord] = []
    running_heading: Optional[str] = None
    chunk_counter = 0

    for page_idx, ptext in enumerate(page_texts):
        page_num = page_idx + 1
        if len(ptext.strip()) < 30:
            continue
        chunks, running_heading = chunk_text_blocks(
            text=ptext,
            source_id=sid,
            source_category=source_category,
            page_number=page_num,
            initial_heading=running_heading,
            starting_chunk_index=chunk_counter,
        )
        all_passages.extend(chunks)
        chunk_counter += len(chunks)

    if not all_passages:
        status = RetrievalStatus.INACCESSIBLE
        note = (
            f"All {page_count} pages have insufficient extractable text (likely scanned or image-only PDF)."
        )
    elif low_text_pages:
        status = RetrievalStatus.EXTRACTED
        note = (
            f"Extracted {len(all_passages)} passages across {page_count} pages. "
            f"{len(low_text_pages)} low-text/artwork/scanned pages detected: {low_text_pages[:15]}"
            + ("..." if len(low_text_pages) > 15 else "")
        )
    else:
        status = RetrievalStatus.EXTRACTED
        note = f"Extracted {len(all_passages)} passages across all {page_count} pages."

    source = SourceRecord(
        source_id=sid,
        source_category=source_category,
        source_type=inferred["source_type"] or "Multilateral Report",
        title=inferred["title"] or file_path.name,
        publisher=inferred["publisher"] or "Unknown Publisher",
        publication_date=inferred["publication_date"],
        reporting_period=inferred["reporting_period"],
        access_date=access_date,
        original_filename=file_path.name,
        local_file_path=str(file_path),
        original_url=original_url,
        page_count=page_count,
        low_text_pages=low_text_pages,
        retrieval_status=status,
        retrieval_note=note,
        file_hash=file_hash,
        authority_score=0.95 if source_category == SourceCategory.UPLOADED_PDF else 0.85,
    )
    return source, all_passages
