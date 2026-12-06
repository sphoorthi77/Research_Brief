"""Internet source retrieval and extraction via Requests, Trafilatura, and PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
import trafilatura

from app.ingestion.pdf_processor import chunk_text_blocks, extract_pdf_document
from app.models.schemas import PassageRecord, RetrievalStatus, SourceCategory, SourceRecord

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_AUTHORITATIVE_DOMAINS: list[tuple[str, str, float]] = [
    ("rbi.org.in", "Central Bank", 0.98),
    ("sebi.gov.in", "Regulatory Authority", 0.96),
    ("mospi.gov.in", "Official Statistical Publication", 0.96),
    ("finmin.nic.in", "Government Ministry", 0.96),
    ("pib.gov.in", "Government Press Release", 0.93),
    (".gov.in", "Government Publication", 0.92),
    (".nic.in", "Government Publication", 0.92),
    ("worldbank.org", "International Institution", 0.95),
    ("imf.org", "International Institution", 0.95),
    ("bis.org", "International Institution", 0.94),
    ("adb.org", "International Institution", 0.92),
    ("oecd.org", "International Institution", 0.92),
    ("wto.org", "International Institution", 0.92),
    ("federalreserve.gov", "Central Bank", 0.95),
    ("ecb.europa.eu", "Central Bank", 0.95),
    (".gov", "Government Publication", 0.90),
    (".edu", "Academic / Research Institution", 0.85),
    ("iba.org.in", "Industry Association", 0.86),
    ("nasscom.in", "Industry Association", 0.85),
    ("ficci.in", "Industry Association", 0.83),
    ("cii.in", "Industry Association", 0.83),
    ("crisil.com", "Credit Rating / Research Agency", 0.82),
    ("icra.in", "Credit Rating / Research Agency", 0.82),
    ("careedge.in", "Credit Rating / Research Agency", 0.82),
    ("reuters.com", "Financial News", 0.72),
    ("bloomberg.com", "Financial News", 0.72),
    ("ft.com", "Financial News", 0.72),
    ("economictimes.indiatimes.com", "Financial News", 0.68),
    ("livemint.com", "Financial News", 0.68),
    ("business-standard.com", "Financial News", 0.68),
    ("thehindu.com", "News Publication", 0.66),
    ("wikipedia.org", "Reference Encyclopedia", 0.40),
]


def classify_domain_authority(url: str) -> tuple[str, float]:
    """Return (source_type, authority_score) based on domain."""
    host = (urlparse(url).hostname or "").lower()
    for pattern, stype, score in _AUTHORITATIVE_DOMAINS:
        if pattern.startswith("."):
            if host.endswith(pattern):
                return stype, score
        elif pattern in host:
            return stype, score
    return "Web Publication", 0.60


def resolve_redirect_url(url: str, timeout: int = 12) -> str:
    """Resolve redirect URLs (such as Google Grounding redirect links) to final destination URL."""
    if not url:
        return url
    if "vertexaisearch.cloud.google.com/grounding-api-redirect" not in url:
        return url
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout, headers=_DEFAULT_HEADERS)
        if resp.url and "vertexaisearch.cloud.google.com" not in resp.url:
            return resp.url
    except requests.RequestException:
        pass
    try:
        resp = requests.get(url, allow_redirects=True, timeout=timeout, stream=True, headers=_DEFAULT_HEADERS)
        final_url = resp.url
        resp.close()
        return final_url or url
    except requests.RequestException:
        return url


def _is_valid_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _guess_publisher_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    host = re.sub(r"^www\.", "", host)
    return host or "Web Source"


def fetch_and_extract_url(
    url: str,
    cache_dir: Path,
    hint_title: Optional[str] = None,
    hint_publisher: Optional[str] = None,
    timeout: int = 20,
) -> tuple[SourceRecord, list[PassageRecord]]:
    """
    Retrieve and extract a webpage or downloadable PDF into structured SourceRecord + PassageRecords.
    Handles paywalled, blocked, or inaccessible URLs transparently without fabricating content.
    """
    access_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    resolved_url = resolve_redirect_url(url, timeout=min(timeout, 12))
    url_hash = hashlib.sha256(resolved_url.encode("utf-8")).hexdigest()[:12]
    sid = f"web_{url_hash}"
    source_type, authority = classify_domain_authority(resolved_url)
    fallback_pub = hint_publisher or _guess_publisher_from_url(resolved_url)

    if not _is_valid_http_url(resolved_url):
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or resolved_url,
                publisher=fallback_pub,
                access_date=access_date,
                original_url=resolved_url,
                retrieval_status=RetrievalStatus.FAILED,
                retrieval_note="Invalid or non-HTTP(S) URL.",
                authority_score=authority,
            ),
            [],
        )

    try:
        resp = requests.get(resolved_url, headers=_DEFAULT_HEADERS, timeout=timeout, allow_redirects=True)
    except requests.Timeout:
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or resolved_url,
                publisher=fallback_pub,
                access_date=access_date,
                original_url=resolved_url,
                retrieval_status=RetrievalStatus.INACCESSIBLE,
                retrieval_note=f"Request timed out after {timeout}s.",
                authority_score=authority,
            ),
            [],
        )
    except requests.RequestException as exc:
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or resolved_url,
                publisher=fallback_pub,
                access_date=access_date,
                original_url=resolved_url,
                retrieval_status=RetrievalStatus.INACCESSIBLE,
                retrieval_note=f"Network error retrieving URL: {exc}",
                authority_score=authority,
            ),
            [],
        )

    final_url = resp.url or resolved_url
    source_type, authority = classify_domain_authority(final_url)

    if resp.status_code in {401, 402, 403, 451}:
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or final_url,
                publisher=hint_publisher or _guess_publisher_from_url(final_url),
                access_date=access_date,
                original_url=final_url,
                retrieval_status=RetrievalStatus.PAYWALLED_OR_BLOCKED,
                retrieval_note=f"Access blocked or paywalled (HTTP {resp.status_code}).",
                authority_score=authority,
            ),
            [],
        )

    if resp.status_code >= 400:
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or final_url,
                publisher=hint_publisher or _guess_publisher_from_url(final_url),
                access_date=access_date,
                original_url=final_url,
                retrieval_status=RetrievalStatus.INACCESSIBLE,
                retrieval_note=f"HTTP error {resp.status_code} when retrieving URL.",
                authority_score=authority,
            ),
            [],
        )

    content_type = (resp.headers.get("Content-Type") or "").lower()
    is_pdf = "application/pdf" in content_type or final_url.lower().split("?")[0].endswith(".pdf") or resp.content[:4] == b"%PDF"

    cache_dir.mkdir(parents=True, exist_ok=True)

    if is_pdf:
        pdf_path = cache_dir / f"{sid}.pdf"
        pdf_path.write_bytes(resp.content)
        src, passages = extract_pdf_document(
            file_path=pdf_path,
            source_id=sid,
            source_category=SourceCategory.INTERNET,
            original_url=final_url,
            access_date=access_date,
        )
        src.source_type = f"{source_type} (PDF)"
        src.authority_score = authority
        if hint_title and (not src.title or src.title == pdf_path.name):
            src.title = hint_title
        return src, passages

    # HTML / webpage extraction via Trafilatura
    html_text = resp.text
    if not html_text or len(html_text.strip()) < 100:
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=hint_title or final_url,
                publisher=hint_publisher or _guess_publisher_from_url(final_url),
                access_date=access_date,
                original_url=final_url,
                retrieval_status=RetrievalStatus.INACCESSIBLE,
                retrieval_note="Empty HTML response returned by server.",
                authority_score=authority,
            ),
            [],
        )

    # Save raw HTML snapshot in cache
    (cache_dir / f"{sid}.html").write_text(html_text, encoding="utf-8", errors="replace")

    extracted_text = trafilatura.extract(
        html_text,
        url=final_url,
        include_tables=True,
        include_comments=False,
        favor_recall=True,
    ) or ""

    meta = trafilatura.extract_metadata(html_text, default_url=final_url)
    extracted_title = (meta.title if meta and meta.title else None) or hint_title or final_url
    extracted_pub = (meta.sitename if meta and meta.sitename else None) or (meta.author if meta and meta.author else None) or hint_publisher or _guess_publisher_from_url(final_url)
    extracted_date = meta.date if meta and meta.date else None

    if len(extracted_text.strip()) < 120:
        # Check common paywall / JS-gate indicators
        lower_html = html_text.lower()
        paywall_hit = any(k in lower_html for k in ["subscribe to continue", "paywall", "enable javascript", "captcha", "access denied"])
        return (
            SourceRecord(
                source_id=sid,
                source_category=SourceCategory.INTERNET,
                source_type=source_type,
                title=extracted_title,
                publisher=extracted_pub,
                publication_date=extracted_date,
                access_date=access_date,
                original_url=final_url,
                retrieval_status=RetrievalStatus.PAYWALLED_OR_BLOCKED if paywall_hit else RetrievalStatus.INACCESSIBLE,
                retrieval_note=(
                    "Page appears paywalled, JS-gated, or anti-bot protected; readable text could not be extracted."
                    if paywall_hit
                    else "Insufficient readable body text extracted from webpage."
                ),
                authority_score=authority,
            ),
            [],
        )

    content_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
    passages, _ = chunk_text_blocks(
        text=extracted_text,
        source_id=sid,
        source_category=SourceCategory.INTERNET,
        page_number=None,
    )

    source = SourceRecord(
        source_id=sid,
        source_category=SourceCategory.INTERNET,
        source_type=source_type,
        title=extracted_title,
        publisher=extracted_pub,
        publication_date=extracted_date,
        reporting_period=extracted_date[:4] if extracted_date and len(extracted_date) >= 4 else None,
        access_date=access_date,
        original_url=final_url,
        local_file_path=str(cache_dir / f"{sid}.html"),
        retrieval_status=RetrievalStatus.EXTRACTED if passages else RetrievalStatus.PARTIAL,
        retrieval_note=f"Extracted {len(passages)} passages ({len(extracted_text)} chars) via Trafilatura.",
        file_hash=content_hash,
        authority_score=authority,
    )
    return source, passages
