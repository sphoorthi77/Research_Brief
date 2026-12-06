# Research Brief Generator

An evidence-grounded, AI-powered Research Brief Generator that synthesizes concise, professionally formatted **one-page market and industry research briefs** by combining a local knowledge base of 10 World Bank & IMF PDF reports with live internet research — while validating every numerical figure and citation in Python before publication.

---

## 1. Project Overview

Many AI report generators produce fluent prose from parametric model memory without verifying whether numbers, units, reporting periods, or citations actually exist in primary sources. This project implements a complete **source-traceable research pipeline** with FastAPI, the official Groq Python SDK (`groq`), Hybrid RAG (BM25 + dense semantic vectors + FAISS/NumPy cosine similarity), Python-based numerical and citation validation, and a one-page ReportLab PDF exporter with clickable citations.

## 2. Problem Statement

Analysts and researchers need fast, structured one-page briefs across economic, banking, trade, and market domains without sacrificing auditability. Relying purely on an LLM risks hallucinated statistics, mixed reporting periods, uncited figures, or silent contradictions across reports. Conversely, relying solely on static local PDFs misses recent policy updates and market developments.

## 3. Objectives

- Combine the **10 pre-loaded PDF documents** from `research.zip` with **live internet-discovered sources** while keeping both source categories explicitly distinguishable.
- Ensure **every numerical figure and material factual claim** in the generated brief is backed by an identifiable source, supporting passage, and clickable reference (PDF + page number or original URL).
- Detect and explain **conflicting figures** (e.g., pre- vs. post-rebasing GDP figures or updated forecasts across editions) rather than silently choosing one.
- Perform **derived calculations** in Python rather than letting the LLM perform unverified arithmetic.
- Deliver a responsive, professional research workspace UI and a single-page PDF export with clickable citations.

## 4. Input Documents

`research.zip` was inspected and extracted unmodified into `data/input_pdfs/` (10 PDFs, 942 total pages, 3,798 indexed passages):

| Filename | Actual Document Title | Publisher | Pub. Date | Pages | Passages |
|---|---|---|---|---:|---:|
| `April-2026-India-Development-Update.pdf` | India Development Update (April 2026) | World Bank Group | April 2026 | 54 | 187 |
| `BOSIB-606133f7-2e00-4696-9b41-57f3737d140d.pdf` | India Financial Sector Assessment (June 2025) | World Bank & IMF | June 2025 | 59 | 200 |
| `GEP-Jun-2026.pdf` | Global Economic Prospects -- June 2026 | World Bank Group | June 2026 | 200 | 809 |
| `IDU-26df18db-fc2b-4e0b-91ed-be8ced3d9bce.pdf` | India Development Update (October 2026) | World Bank Group | October 2026 | 54 | 212 |
| `IDU-43fa2ab3-d9d7-4d20-b358-2153326a9b90.pdf` | Macro Poverty Outlook: Country-by-country Analysis and Projections for the Developing World (October 2025) | World Bank Group | October 2025 | 304 | 1,410 |
| `IDU-ee4150d8-834f-43eb-b241-371ec09edef5.pdf` | Macro Poverty Outlook: South Asia (April 2025) | World Bank Group | April 2025 | 20 | 82 |
| `IDU05899cc410fae104e1708fed09a0345ca6f6c.pdf` | India Development Update (April 2023) | World Bank Group | April 2023 | 27 | 88 |
| `IDU113d06cd810fec1465e1a7e318a711ea131b8.pdf` | India Development Update: India's Trade Opportunities in a Changing Global Context (September 2024) | World Bank Group | September 2024 | 46 | 143 |
| `P175027138446b0c21862819662d283ed24.pdf` | India Country Economic Memorandum: Becoming a High-Income Economy in a Generation (March 2025) | World Bank Group | March 2025 | 154 | 588 |
| `P501026189569c0081b9c2169fd093b1cc8.pdf` | India Development Update (October 2023) | World Bank Group | October 2023 | 24 | 79 |

Low-text cover/divider/chart-only pages (such as pages 1–2 and 51–54 of `April-2026-India-Development-Update.pdf`) are automatically detected and logged in source metadata without silently discarding documents.

## 5. Internet Research Mechanism

1. **Discovery**: `app/research/web_researcher.py` uses Groq Compound (`groq/compound`, configurable via `GROQ_SEARCH_MODEL`) on deduplicated research queries derived from the user's scope.
2. **Redirect Resolution & Authority Ranking**: Executed search/browser URLs from `executed_tools` are resolved and scored by domain authority (`rbi.org.in`, `sebi.gov.in`, `mospi.gov.in`, `finmin.nic.in`, `worldbank.org`, `imf.org`, etc. prioritized over secondary news).
3. **Full Content Extraction**: Accessible HTML pages are extracted using `requests` + `trafilatura`; downloadable PDFs are cached in `data/web_cache/` and parsed page-by-page with PyMuPDF.
4. **Browser Fallback & Transparent Failure Handling**: If HTTP extraction encounters a block/paywall or thin content, `GroqClient.read_url_with_context` attempts retrieval via Groq Compound's browser tool and verifies `executed_tools.browser_results`. Inaccessible or paywalled sources are explicitly labeled (`paywalled_or_blocked` / `inaccessible`) and never treated as verified from snippets.

## 6. Architecture and Data Flow

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete module breakdown and Mermaid data-flow diagram.

## 7. RAG Methodology

- **Dual Source Partitions**: `BM25Retriever` and `VectorRetriever` maintain separate index partitions for `uploaded_pdf` and `internet` sources.
- **Keyword Retrieval (BM25)**: `tokenize_financial_text` preserves decimals (`7.6`), percentages (`7.6%` -> `7.6%`, `7.6`, `percent`), fiscal years (`FY26`, `2025-26`), and financial acronyms (`GNPA`, `CRAR`, `RBI`).
- **Semantic Retrieval**: Passages are embedded into 768-dim L2-normalized dense vectors (using local semantic synonym + n-gram hashing by default via `local-dense-semantic-768`, or a Groq-compatible embedding endpoint when configured, cached in SQLite `passage_embeddings`) and searched via FAISS `IndexFlatIP` (with automatic exact-cosine NumPy fallback when OS Application Control blocks native `_swigfaiss.pyd` DLL loading).
- **Hybrid Fusion**: `HybridRetriever` merges rankings using Reciprocal Rank Fusion (RRF), adds a query-token/numeric overlap boost and domain-authority tie-breaker, and ensures balanced representation from both uploaded PDFs and internet sources.

## 8. Technology Choices and Reasons

- **FastAPI + Uvicorn**: Lightweight, typed REST API with background task execution and static frontend serving.
- **Official `groq` SDK**: Supports configurable Groq LPU models (`GROQ_MODEL`, default `llama-3.3-70b-versatile`), JSON outputs, and `groq/compound` web search (`GROQ_SEARCH_MODEL`).
- **PyMuPDF (`pymupdf`)**: Fast, accurate PDF text/block extraction with page-number preservation.
- **Requests + Trafilatura**: Reliable article and metadata extraction from webpages.
- **rank-bm25 + FAISS (with NumPy exact-cosine fallback)**: Exact lexical matching for numbers/acronyms paired with dense semantic retrieval.
- **SQLite**: Zero-infrastructure persistence for sources, passages, cached embeddings, facts, and research runs.
- **ReportLab**: Deterministic single-page PDF layout with clickable URI link annotations.

## 9. Groq API Configuration

Create a `.env` file in the project root (`c:\Users\Sphoorthi\Downloads\research\.env`) containing:

```env
GROQ_API_KEY=your_actual_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_SEARCH_MODEL=groq/compound
```

Security notes:
- `.env` is listed in `.gitignore` and must never be committed to version control.
- `GROQ_API_KEY` is loaded server-side via `python-dotenv` in `app/config.py` and is never exposed to frontend JavaScript or API responses.
- Model names are fully configurable via `GROQ_MODEL` and `GROQ_SEARCH_MODEL`.

## 10. Installation

```bash
python -m pip install -r requirements.txt
```

## 11. How to Run the Application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## 12. How to Generate a Brief

1. Choose a quick preset or enter your **Research Topic**, **Geography**, **Timeframe/Period**, and **Areas to Cover**.
2. Click **Index PDFs** (optional — the pipeline also indexes automatically on first run and skips unchanged PDFs via SHA-256 hash).
3. Click **Generate Research Brief**.
4. Monitor real-time progress across the 7 workflow stages, inspect the **One-Page Brief**, **Source Register**, **Evidence Register**, and **Checklist & Metrics**, and click **Export 1-Page PDF** for a single-page PDF with clickable citations.

## 13. How to Run Tests

```bash
python -m pytest -v
```

## 14. How to Evaluate Accuracy and Citation Quality

Run the 24-case evaluation suite against the 10 PDFs:

```bash
python evaluation/run_evaluation.py
```

Once `GROQ_API_KEY` is configured in `.env`, run both offline and live end-to-end evaluation:

```bash
python evaluation/run_evaluation.py --live
```

See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for measured results.

## 15. Limitations and Future Improvements

- **OS Environment DLL Policy**: On this Windows workstation, Application Control blocked `_swigfaiss.pyd` (FAISS) and `pandas._libs.properties` (Pandas). The codebase handles this gracefully by falling back automatically to an equivalent L2-normalized NumPy exact-cosine index (`numpy_exact_cosine`) and native Python tabular grouping (`python_native`).
- **Scanned PDFs**: Currently, low-text/scanned pages (<30 extractable characters) are detected and reported transparently; adding optional OCR is a clean next step.
- **Paywalled Sources**: Paywalled or anti-bot protected URLs are explicitly flagged as `paywalled_or_blocked` rather than bypassed.
- **Live Groq API Verification**: Offline unit, API, PDF, RAG, validation, and 24-case evaluation checks were executed and passed; live Groq API generation/search runs once a valid `GROQ_API_KEY` is saved in `.env`.
