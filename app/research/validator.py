"""Python-based evidence, numerical, unit/period, citation, conflict, and calculation validator."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

try:
    import pandas as pd  # type: ignore
    PANDAS_AVAILABLE = True
except Exception:
    pd = None  # type: ignore
    PANDAS_AVAILABLE = False

from app.models.schemas import (
    ConflictRecord,
    ExtractedFact,
    RetrievalStatus,
    SourceCategory,
    SourceRecord,
    TemporalType,
    VerificationStatus,
)
from app.repository.evidence_store import EvidenceStore

_FORECAST_CUES = re.compile(r"\b(forecast|projected|projection|expected|outlook|anticipated|estimated to reach)\b", re.IGNORECASE)
_ESTIMATE_CUES = re.compile(r"\b(estimated|estimate|preliminary|provisional|nowcast)\b", re.IGNORECASE)


def _number_variants(value: float, raw_text: Optional[str] = None) -> list[str]:
    """Generate string representations of a number as it could appear in prose or tables."""
    variants: list[str] = []
    if raw_text:
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", raw_text)
        if m:
            variants.append(m.group(0))
            variants.append(m.group(0).replace(",", ""))
    if float(value).is_integer():
        iv = int(value)
        variants.extend([str(iv), f"{iv:,}", f"{iv}.0"])
    else:
        for fmt in (f"{value:g}", f"{value:.1f}", f"{value:.2f}", f"{value:,.1f}", f"{value:,.2f}"):
            variants.append(fmt)
            if fmt.endswith("0") and "." in fmt:
                variants.append(fmt.rstrip("0").rstrip("."))
    # Deduplicate preserving order
    return list(dict.fromkeys(v for v in variants if v))


def _number_present_in_passage(value: Optional[float], raw_text: Optional[str], passage: str) -> bool:
    if value is None:
        return False
    norm_passage = re.sub(r"\s+", " ", passage)
    for variant in _number_variants(value, raw_text):
        # Match standalone token boundary around digits so '7' doesn't spuriously match '2027'
        pattern = re.compile(rf"(?<![\d.]){re.escape(variant)}(?![\d])")
        if pattern.search(norm_passage):
            return True
    return False


def _unit_consistent_with_passage(unit: Optional[str], passage: str) -> bool:
    if not unit:
        return True
    u = unit.lower().strip()
    p = passage.lower()
    if any(tok in u for tok in ["%", "percent", "pct"]):
        return any(tok in p for tok in ["%", "percent", "percentage", "bps", "basis point"])
    if "bps" in u or "basis" in u:
        return "bps" in p or "basis point" in p
    if "trillion" in u:
        return "trillion" in p
    if "billion" in u:
        return "billion" in p or "bn" in p
    if "million" in u:
        return "million" in p or "mn" in p
    if "crore" in u:
        return "crore" in p
    if "lakh" in u:
        return "lakh" in p
    return any(word in p for word in re.findall(r"[a-zA-Z]+", u) if len(word) >= 2) or True


def _currency_consistent_with_passage(currency: Optional[str], passage: str) -> bool:
    if not currency:
        return True
    c = currency.lower().strip()
    p = passage.lower()
    mapping = {
        "usd": ["usd", "us$", "$", "dollar"],
        "inr": ["inr", "rs", "rupee", "₹"],
        "eur": ["eur", "euro", "€"],
    }
    for key, synonyms in mapping.items():
        if key in c or any(s in c for s in synonyms):
            return any(s in p for s in synonyms)
    return c in p


def _normalize_indicator_key(claim: str) -> str:
    text = claim.lower()
    text = re.sub(r"\b(fy\d{2}(?:-\d{2}|/\d{2})?|202\d|q[1-4]|india|global|in|of|the|for|at)\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if len(w) > 2]
    # Canonical grouping for common macro/financial indicators
    joined = " ".join(words)
    if ("gdp" in joined or "economic growth" in joined) and "growth" in joined:
        return "real_gdp_growth"
    if ("npa" in joined or "non performing" in joined) and ("gross" in joined or "gnpa" in joined):
        return "gross_npa_ratio"
    if ("npa" in joined or "non performing" in joined) and ("net" in joined or "nnpa" in joined):
        return "net_npa_ratio"
    if "capital adequacy" in joined or "crar" in joined or "car " in joined:
        return "capital_adequacy_ratio"
    if "credit growth" in joined or "bank credit" in joined:
        return "credit_growth"
    if "deposit growth" in joined:
        return "deposit_growth"
    if "cpi" in joined or "inflation" in joined:
        return "inflation_rate"
    if "current account" in joined or "cad" in joined:
        return "current_account_balance"
    if "fiscal deficit" in joined:
        return "fiscal_deficit"
    if "repo rate" in joined or "policy rate" in joined:
        return "policy_rate"
    return "_".join(words[:4]) if words else "other"


def validate_facts(
    facts: list[ExtractedFact],
    store: EvidenceStore,
    sources_by_id: Optional[dict[str, SourceRecord]] = None,
) -> list[ExtractedFact]:
    """
    Validate every extracted fact against the SQLite repository, supporting passage text,
    numerical accuracy, unit/currency/period consistency, temporal classification, and citation validity.
    """
    if sources_by_id is None:
        sources_by_id = {s.source_id: s for s in store.list_sources()}

    validated: list[ExtractedFact] = []
    for fact in facts:
        notes = list(fact.validation_notes)
        hard_fail = False
        soft_flag = False

        # 1. Source & passage existence in repository
        src = sources_by_id.get(fact.source_id) or store.get_source(fact.source_id)
        passage = store.get_passage(fact.passage_id)
        if not src or not passage or passage.source_id != fact.source_id:
            fact.verification_status = VerificationStatus.REJECTED
            notes.append("Source ID or Passage ID does not exist in evidence repository.")
            fact.validation_notes = notes
            validated.append(fact)
            continue

        # Ensure supporting passage matches repository ground truth
        fact.supporting_passage = passage.text

        # 2. Citation validation per source category
        if src.source_category == SourceCategory.UPLOADED_PDF:
            if not src.original_filename:
                hard_fail = True
                notes.append("Missing uploaded PDF filename.")
            if fact.pdf_page_number is None or (src.page_count and not (1 <= fact.pdf_page_number <= src.page_count)):
                hard_fail = True
                notes.append(f"Invalid or missing PDF page number ({fact.pdf_page_number}).")
        elif src.source_category == SourceCategory.INTERNET:
            if not src.original_url:
                hard_fail = True
                notes.append("Missing original URL for internet source.")
            if src.retrieval_status != RetrievalStatus.EXTRACTED:
                hard_fail = True
                notes.append(f"Internet source retrieval status is '{src.retrieval_status.value}', not extracted.")

        # 3. Numerical validation
        if fact.is_numerical:
            if fact.numerical_value is None:
                hard_fail = True
                notes.append("Marked as numerical claim but numerical_value is missing.")
            elif not _number_present_in_passage(fact.numerical_value, fact.raw_value_text, passage.text):
                hard_fail = True
                notes.append(
                    f"Numerical value '{fact.numerical_value}' not found in supporting passage {fact.passage_id}."
                )

            if not _unit_consistent_with_passage(fact.unit, passage.text):
                soft_flag = True
                notes.append(f"Unit '{fact.unit}' could not be directly confirmed in supporting passage.")

            if not _currency_consistent_with_passage(fact.currency, passage.text):
                soft_flag = True
                notes.append(f"Currency '{fact.currency}' not explicitly confirmed in supporting passage.")

        # 4. Geography & reporting period sanity checks
        if fact.reporting_period:
            rp_tokens = [t for t in re.findall(r"[A-Za-z0-9]+", fact.reporting_period) if len(t) >= 2]
            p_lower = passage.text.lower()
            src_rp = (src.reporting_period or "").lower()
            if rp_tokens and not any(t.lower() in p_lower or t.lower() in src_rp for t in rp_tokens):
                soft_flag = True
                notes.append(f"Reporting period '{fact.reporting_period}' not explicitly seen in passage text.")

        # 5. Temporal type check
        if fact.temporal_type == TemporalType.HISTORICAL and _FORECAST_CUES.search(passage.text):
            # Only flag if the sentence containing the figure uses forecast language
            for sent in re.split(r"(?<=[.!?])\s+", passage.text):
                if fact.numerical_value is not None and _number_present_in_passage(fact.numerical_value, fact.raw_value_text, sent):
                    if _FORECAST_CUES.search(sent):
                        fact.temporal_type = TemporalType.FORECAST
                        notes.append("Reclassified temporal_type from 'historical' to 'forecast' based on passage wording.")
                    elif _ESTIMATE_CUES.search(sent):
                        fact.temporal_type = TemporalType.ESTIMATED
                        notes.append("Reclassified temporal_type from 'historical' to 'estimated' based on passage wording.")
                    break

        if hard_fail:
            fact.verification_status = VerificationStatus.REJECTED
        elif soft_flag:
            fact.verification_status = VerificationStatus.FLAGGED
        else:
            fact.verification_status = VerificationStatus.VERIFIED

        fact.validation_notes = notes
        validated.append(fact)

    return validated


def detect_conflicts(facts: list[ExtractedFact]) -> list[ConflictRecord]:
    """
    Detect conflicting numerical figures across verified facts for the same indicator & geography,
    preserving both figures and explaining differences (reporting period, temporal type, methodology, or source).
    """
    verified_nums = [
        f for f in facts
        if f.verification_status in {VerificationStatus.VERIFIED, VerificationStatus.FLAGGED}
        and f.is_numerical
        and f.numerical_value is not None
        and not f.is_derived
    ]

    groups: dict[tuple[str, str], list[ExtractedFact]] = defaultdict(list)
    for f in verified_nums:
        key = (_normalize_indicator_key(f.claim_or_indicator), (f.geography or "general").lower().strip())
        if key[0] != "other":
            groups[key].append(f)

    conflicts: list[ConflictRecord] = []
    c_idx = 1
    for (ind_key, geo), group in groups.items():
        if len(group) < 2:
            continue
        # Only compare facts with compatible units (e.g., all % or all same unit)
        unit_groups: dict[str, list[ExtractedFact]] = defaultdict(list)
        for f in group:
            u = (f.unit or "").lower().replace("percent", "%").strip()
            unit_groups[u].append(f)

        for unit_key, u_facts in unit_groups.items():
            if len(u_facts) < 2:
                continue
            vals = [f.numerical_value for f in u_facts if f.numerical_value is not None]
            if not vals:
                continue
            spread = max(vals) - min(vals)
            if spread <= 0.15:
                continue

            periods = {f.reporting_period or "Unspecified" for f in u_facts}
            temporals = {f.temporal_type.value for f in u_facts}
            rebased_mentions = any("rebas" in f.supporting_passage.lower() or "2022-23" in f.supporting_passage for f in u_facts)

            reasons: list[str] = []
            reconcilable = False
            if len(periods) > 1:
                reasons.append(f"Different reporting periods ({', '.join(sorted(periods))})")
                reconcilable = True
            if len(temporals) > 1:
                reasons.append(f"Different measurement statuses ({', '.join(sorted(temporals))})")
                reconcilable = True
            if rebased_mentions:
                reasons.append("Methodology / base-year revision noted in source (e.g., GDP rebasing)")
                reconcilable = True
            if not reasons:
                reasons.append("Different source estimates, coverage, or definitions across publications")

            conflicts.append(
                ConflictRecord(
                    conflict_id=f"C{c_idx:02d}",
                    indicator=ind_key.replace("_", " ").title(),
                    geography=geo.title(),
                    fact_ids=[f.fact_id for f in u_facts],
                    values_summary=[
                        {
                            "fact_id": f.fact_id,
                            "value": f.numerical_value,
                            "unit": f.unit,
                            "period": f.reporting_period,
                            "temporal_type": f.temporal_type.value,
                            "source_title": f.source_title,
                            "page": f.pdf_page_number,
                            "url": f.original_url,
                        }
                        for f in u_facts
                    ],
                    reason="; ".join(reasons),
                    reconcilable=reconcilable,
                )
            )
            c_idx += 1

    return conflicts


def compute_derived_metrics(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    """
    Use Pandas (with pure-Python fallback if OS policy blocks Pandas DLLs) to derive
    transparent, source-cited period-over-period calculations without letting the LLM invent math.
    """
    verified = [
        f for f in facts
        if f.verification_status == VerificationStatus.VERIFIED
        and f.is_numerical
        and f.numerical_value is not None
        and not f.is_derived
    ]
    if len(verified) < 2:
        return []

    rows = [
        {
            "fact_id": f.fact_id,
            "indicator_key": _normalize_indicator_key(f.claim_or_indicator),
            "claim": f.claim_or_indicator,
            "value": float(f.numerical_value),
            "unit": (f.unit or "").lower().replace("percent", "%").strip(),
            "period": f.reporting_period or "",
            "geography": (f.geography or "").lower().strip(),
            "source_id": f.source_id,
        }
        for f in verified
    ]

    # Group by (indicator, unit, geography, source_id) first so period-over-period
    # differences use consistent methodology/base-year within the same source.
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    if PANDAS_AVAILABLE and pd is not None:
        df = pd.DataFrame(rows)
        for (ind_key, unit_key, geo, sid), sub in df.groupby(["indicator_key", "unit", "geography", "source_id"]):
            grouped[(str(ind_key), str(unit_key), str(geo), str(sid))] = sub.to_dict("records")
    else:
        for r in rows:
            grouped[(r["indicator_key"], r["unit"], r["geography"], r["source_id"])].append(r)

    fact_lookup = {f.fact_id: f for f in verified}
    derived: list[ExtractedFact] = []
    d_idx = 1

    for (ind_key, unit_key, geo, _sid), group_rows in grouped.items():
        if ind_key == "other" or len(group_rows) < 2 or unit_key not in {"%", "percent", "bps"}:
            continue

        dated_rows: list[tuple[int, dict]] = []
        seen_years: set[int] = set()
        for r in group_rows:
            m = re.search(r"(20\d{2}|FY\d{2})", r["period"], re.IGNORECASE)
            if not m:
                continue
            token = m.group(1).upper()
            year_int = int(token.replace("FY", "20"))
            if year_int not in seen_years:
                seen_years.add(year_int)
                dated_rows.append((year_int, r))

        dated_rows.sort(key=lambda pair: pair[0])
        if len(dated_rows) >= 2:
            prev_year, prev_row = dated_rows[-2]
            curr_year, curr_row = dated_rows[-1]
            if prev_year < curr_year:
                diff_pp = round(float(curr_row["value"] - prev_row["value"]), 2)
                f_prev = fact_lookup[prev_row["fact_id"]]
                f_curr = fact_lookup[curr_row["fact_id"]]
                label = ind_key.replace("_", " ").title()
                unit_label = "pp" if unit_key in {"%", "percent"} else unit_key
                formula = f"{curr_row['value']} ({f_curr.reporting_period}) - {prev_row['value']} ({f_prev.reporting_period}) = {diff_pp:+.2f} {unit_label}"
                derived.append(
                    ExtractedFact(
                        fact_id=f"D{d_idx:03d}",
                        research_topic=f_curr.research_topic,
                        question_id=f_curr.question_id,
                        claim_or_indicator=f"Application-Derived Change in {label} ({f_prev.reporting_period} to {f_curr.reporting_period})",
                        is_numerical=True,
                        numerical_value=diff_pp,
                        raw_value_text=f"{diff_pp:+.2f} {unit_label}",
                        unit=unit_label,
                        currency=f_curr.currency,
                        geography=f_curr.geography,
                        reporting_period=f"{f_prev.reporting_period} to {f_curr.reporting_period}",
                        reference_date=f_curr.reference_date,
                        temporal_type=f_curr.temporal_type,
                        source_id=f_curr.source_id,
                        source_category=f_curr.source_category,
                        source_title=f"Calculated from {f_prev.source_title} & {f_curr.source_title}",
                        publisher="Application-Derived (Python/Pandas)",
                        original_url=f_curr.original_url,
                        local_file_reference=f_curr.local_file_reference,
                        pdf_page_number=f_curr.pdf_page_number,
                        passage_id=f_curr.passage_id,
                        supporting_passage=f"Derived in Python: {formula}. Inputs: [{f_prev.fact_id}] & [{f_curr.fact_id}].",
                        verification_status=VerificationStatus.DERIVED,
                        validation_notes=[f"Python-calculated derived metric using verified facts {f_prev.fact_id} and {f_curr.fact_id}."],
                        is_derived=True,
                        formula=formula,
                        input_fact_ids=[f_prev.fact_id, f_curr.fact_id],
                    )
                )
                d_idx += 1

    return derived
