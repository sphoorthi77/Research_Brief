"""ReportLab one-page PDF brief exporter with clickable inline citations and source register."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Optional

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.models.schemas import CitationEntry, ResearchBrief, SourceCategory

NAVY = colors.HexColor("#0F2942")
BLUE = colors.HexColor("#1D4ED8")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WEB_TAG = colors.HexColor("#0369A1")
PDF_TAG = colors.HexColor("#0F2942")


def _citation_href(cite: CitationEntry, base_url: Optional[str] = None) -> str:
    """Resolve clickable URI for a CitationEntry (works in PDF readers)."""
    if cite.source_category == SourceCategory.INTERNET and cite.original_url:
        return cite.original_url
    if cite.clickable_link:
        if cite.clickable_link.startswith("http"):
            return cite.clickable_link
        if base_url and cite.clickable_link.startswith("/"):
            return f"{base_url.rstrip('/')}{cite.clickable_link}"
    if cite.original_filename:
        # Relative or local PDF link fallback
        page_part = f"#page={cite.page_number}" if cite.page_number else ""
        return f"http://127.0.0.1:8000/api/pdfs/{cite.original_filename}{page_part}"
    return "#sources"


def _linkify_citations(text: str, cite_map: dict[int, CitationEntry], base_url: Optional[str]) -> str:
    """Escape XML/HTML characters and convert [1] or [1, 2] into clickable ReportLab <link> tags."""
    escaped = html.escape(text)

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        parts = [p.strip() for p in inner.split(",")]
        linked_parts: list[str] = []
        for p in parts:
            if p.isdigit() and int(p) in cite_map:
                num = int(p)
                href = html.escape(_citation_href(cite_map[num], base_url), quote=True)
                linked_parts.append(f'<link href="{href}" color="#1D4ED8"><u>{num}</u></link>')
            else:
                linked_parts.append(p)
        return f'<b>[{", ".join(linked_parts)}]</b>'

    return re.sub(r"\[([0-9,\s]+)\]", _replace, escaped)


def _render_pdf(
    brief: ResearchBrief,
    output_path: Path,
    base_url: Optional[str] = None,
    compact_scale: float = 1.0,
) -> None:
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.35 * inch,
        title=brief.title,
        author="Research Brief Generator",
    )

    cite_map = {c.citation_number: c for c in brief.citations}
    styles = getSampleStyleSheet()
    s = compact_scale

    title_style = ParagraphStyle(
        "BriefTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14.5 * s,
        leading=17.0 * s,
        textColor=colors.white,
        spaceAfter=2 * s,
    )
    subtitle_style = ParagraphStyle(
        "BriefSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5 * s,
        leading=10.5 * s,
        textColor=colors.HexColor("#CBD5E1"),
    )
    section_hdr = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=9.5 * s,
        leading=11.5 * s,
        textColor=NAVY,
        spaceBefore=4 * s,
        spaceAfter=2 * s,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3 * s,
        leading=10.6 * s,
        textColor=SLATE,
        spaceAfter=2 * s,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=10,
        firstLineIndent=-7,
        spaceAfter=1.8 * s,
    )
    kpi_label = ParagraphStyle(
        "KpiLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.0 * s,
        leading=8.5 * s,
        textColor=MUTED,
    )
    kpi_val = ParagraphStyle(
        "KpiVal",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5 * s,
        leading=12.5 * s,
        textColor=NAVY,
    )
    cite_style = ParagraphStyle(
        "CiteItem",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.9 * s,
        leading=8.6 * s,
        textColor=SLATE,
        spaceAfter=1.0 * s,
    )

    story = []
    avail_w = letter[0] - 0.9 * inch

    # Header banner
    meta_line = f"{html.escape(brief.geography)}  |  Period: {html.escape(brief.research_period)}  |  Generated: {html.escape(brief.generated_at)}"
    header_table = Table(
        [
            [Paragraph(html.escape(brief.title), title_style)],
            [Paragraph(f"{html.escape(brief.subtitle)}  —  {meta_line}", subtitle_style)],
        ],
        colWidths=[avail_w],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 7 * s),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 1),
                ("BOTTOMPADDING", (0, 1), (0, 1), 7 * s),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 5 * s))

    # Key metrics strip (up to 4 cards)
    if brief.key_metrics:
        cards = []
        for km in brief.key_metrics[:4]:
            label = html.escape(str(km.get("label", "")))
            val = _linkify_citations(f"{km.get('value', '')} {km.get('citation_ref', '')}".strip(), cite_map, base_url)
            per = html.escape(str(km.get("period", "")))
            cell = [
                Paragraph(label.upper(), kpi_label),
                Paragraph(val, kpi_val),
                Paragraph(per, kpi_label),
            ]
            cards.append(cell)
        col_w = avail_w / len(cards)
        kpi_table = Table([cards], colWidths=[col_w] * len(cards))
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4 * s),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4 * s),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(kpi_table)
        story.append(Spacer(1, 4 * s))

    # Executive Summary
    story.append(Paragraph("EXECUTIVE SUMMARY", section_hdr))
    story.append(Paragraph(_linkify_citations(brief.executive_summary, cite_map, base_url), body_style))

    # Main sections
    for sec in brief.sections:
        story.append(Paragraph(html.escape(sec.heading.upper()), section_hdr))
        for b in sec.bullets:
            story.append(Paragraph(f"• {_linkify_citations(b, cite_map, base_url)}", bullet_style))

    # Conflicts & Evidence Gaps
    if brief.conflicts_and_gaps:
        story.append(Paragraph("EVIDENCE RECONCILIATION & DATA GAPS", section_hdr))
        for g in brief.conflicts_and_gaps:
            story.append(Paragraph(f"• {_linkify_citations(g, cite_map, base_url)}", bullet_style))

    # Source & Citation Register
    story.append(Spacer(1, 3 * s))
    story.append(HRFlowable(width="100%", thickness=0.7, color=BORDER, spaceAfter=3 * s))
    story.append(Paragraph("SOURCES & CLICKABLE CITATION REGISTER", section_hdr))
    for cite in brief.citations[:14]:
        href = html.escape(_citation_href(cite, base_url), quote=True)
        cat_label = "Uploaded PDF" if cite.source_category == SourceCategory.UPLOADED_PDF else "Internet"
        loc_detail = (
            f"{cite.original_filename}, p. {cite.page_number}"
            if cite.source_category == SourceCategory.UPLOADED_PDF and cite.page_number
            else (cite.original_url or cite.original_filename or "N/A")
        )
        date_str = f" ({cite.publication_date})" if cite.publication_date else ""
        line = (
            f'<b>[{cite.citation_number}]</b> [{cat_label}] '
            f'<link href="{href}" color="#1D4ED8"><u>{html.escape(cite.source_title)}</u></link>'
            f' — {html.escape(cite.publisher)}{html.escape(date_str)} '
            f'<font color="#64748B">[{html.escape(loc_detail[:95])}]</font>'
        )
        story.append(Paragraph(line, cite_style))

    doc.build(story)


def export_brief_to_pdf(
    brief: ResearchBrief,
    output_path: Path,
    base_url: Optional[str] = None,
) -> Path:
    """
    Generate a genuine single-page PDF research brief with clickable citations.
    Automatically tightens scale if initial render overflows onto page 2.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for scale in (1.0, 0.92, 0.85, 0.78):
        _render_pdf(brief, output_path, base_url=base_url, compact_scale=scale)
        with pymupdf.open(str(output_path)) as pdf_doc:
            if len(pdf_doc) == 1:
                return output_path

    return output_path
