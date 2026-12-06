# Internship Portfolio Report — Research Brief Generator

## 1. Problem Statement
AI assistants often generate market reports from parametric memory without verifiable evidence, leading to fabricated statistics, missing dates, and unattributed claims. In financial and economic research, every figure must trace back to an authoritative source and exact page or URL.

## 2. Objective
Build a production-structured web application that generates a concise, executive **one-page research brief** grounded in both a local repository of **10 World Bank / IMF PDF reports** and **live internet sources**, while validating every number, unit, period, conflict, and citation in Python.

## 3. Input Sources
- **Uploaded Knowledge Base (10 PDFs from `research.zip`)**: World Bank *India Development Updates* (2023–2026), *India Financial Sector Assessment* (World Bank & IMF, June 2025), *India Country Economic Memorandum* (March 2025), *Global Economic Prospects* (June 2026), and *Macro Poverty Outlooks* (April & October 2025). Total: 942 pages, 3,798 indexed passages.
- **Internet Sources**: Discovered dynamically via Groq Compound (`groq/compound`), prioritized by institutional authority (central banks, ministries, regulators, multilaterals), and extracted cleanly from HTML and downloadable PDFs.

## 4. Research Methodology
1. Convert user scope (topic, geography, timeframe, areas) into targeted research questions.
2. Discover and retrieve external sources while keeping uploaded PDFs and internet sources distinct.
3. Retrieve top evidence passages per question via Hybrid RAG instead of stuffing full documents into prompts.
4. Extract structured JSON facts anchored strictly to repository passage IDs.
5. Validate numbers, units, periods, conflicts, and Python-computed derived metrics before generating the one-page brief.

## 5. Architecture
Modular Python architecture (`app/ingestion`, `app/repository`, `app/rag`, `app/research`, `app/reporting`, `app/orchestrator`, `app/main.py`) paired with a responsive vanilla HTML/CSS/JS workspace frontend (`frontend/`). See [ARCHITECTURE.md](ARCHITECTURE.md).

## 6. Technology Stack & Justification
- **FastAPI + Uvicorn**: Clean REST API, background job execution, static serving.
- **Groq Python SDK (`groq`)**: Configurable LPU inference (`GROQ_MODEL`, default `llama-3.3-70b-versatile`), JSON-mode extraction, and `groq/compound` real-time web search (`GROQ_SEARCH_MODEL`).
- **PyMuPDF + Trafilatura + Requests**: Reliable page-numbered PDF parsing and clean webpage text extraction.
- **BM25 + FAISS (with NumPy exact-cosine fallback) + SQLite**: Fast hybrid keyword + semantic search with local embedding caching and zero external database servers.
- **ReportLab**: Deterministic single-page PDF layout with clickable hyperlinks.

## 7. Internet Research & Source Discovery
Groq Compound discovers candidate URLs via `executed_tools`; redirect URLs are resolved and ranked by domain authority. Accessible webpages are parsed with Trafilatura and remote PDFs with PyMuPDF. Paywalled or blocked pages are attempted via Groq Compound's browser tool if accessible, or honestly flagged as `paywalled_or_blocked` / `inaccessible`.

## 8. Hybrid RAG Implementation
Two separate index partitions (`uploaded_pdf` and `internet`) are maintained for both BM25 (financial/numeric-aware tokenization) and dense vector embeddings. `HybridRetriever` fuses results via Reciprocal Rank Fusion (RRF) and guarantees balanced source representation.

## 9. Fact Extraction & Evidence Validation
Groq extracts structured JSON facts (`claim_or_indicator`, `numerical_value`, `unit`, `currency`, `reporting_period`, `temporal_type`, `source_id`, `passage_id`). Python's `validator.py` then:
- Rejects any fact whose `source_id`/`passage_id` is invalid or whose number does not appear in the supporting passage.
- Reclassifies forecasts mislabeled as historical.
- Detects conflicts across sources (e.g., 6.5% pre-rebasing vs. 7.1% rebased FY25 GDP growth) and preserves both citations.
- Computes period-over-period derived metrics in Python (`+0.50 pp`), grouped within consistent source methodologies.

## 10. Citation Methodology
Every verified/derived fact maps to a numbered citation `[N]` tied to either an exact uploaded PDF filename + page number (`/api/pdfs/{file}#page={page}`) or an internet URL. `validate_brief_citations()` checks every numerical sentence in the final brief before PDF export.

## 11. User Interface
A navy-and-white workspace featuring scope presets, live 7-stage progress tracking, a filterable Source Register, a searchable Evidence Register with expandable passages and conflict callouts, a one-page document preview with clickable `[N]` links, and one-click PDF export.

## 12. Testing & Evaluation
- **19/19 Pytest tests passed** across PDF processing, web extraction, SQLite/Hybrid RAG, Groq client, fact/citation validation, ReportLab PDF export, FastAPI endpoints, and end-to-end orchestration.
- **24-case evaluation suite**: 20/20 (100%) PDF source and page recall@8, 2/2 insufficient-evidence checks passed, conflict detection and Python derived calculation verified.

## 13. Actual Performance Measurements
- Cold extraction of all 10 PDFs (942 pages, 3,798 passages): **3.397 s** (cached incremental check: **0.079 s**).
- BM25 index build: **0.413 s**; average hybrid retrieval query latency: **~0.055 s**.
- Mocked E2E pipeline (2 PDFs, 399 passages, validation + 1-page PDF export): **0.735 s**.

## 14. Limitations & Future Improvements
- Live Groq API execution requires saving `GROQ_API_KEY` in `.env`.
- Scanned/image-only pages (<30 chars) are detected and flagged; future work can add OCR.
- Windows Application Control blocked native `_swigfaiss.pyd` and Pandas C-extensions on the host machine, mitigated cleanly via exact-cosine NumPy and pure-Python fallbacks.
