# Evaluation Report

## 1. Test & Evaluation Scope

Testing and evaluation were performed in two layers:
1. **Automated Component & Integration Tests (`tests/`)**: 16 pytest cases covering PDF extraction across all 10 real PDFs, web extraction & error handling, SQLite & Hybrid RAG, numerical/citation/conflict/derived-math validation, single-page ReportLab PDF generation with clickable links, FastAPI endpoints, and a mocked end-to-end orchestrator pipeline over real PDFs.
2. **24-Case Evaluation Dataset (`evaluation/eval_dataset.json`)**: Covers facts in uploaded PDFs, conflicting figures across editions (GDP rebasing, forecast revisions, poverty line shifts), different reporting periods, outdated vs. current reports, multi-source synthesis, derived Python calculations, live internet-only queries, and unanswerable/insufficient-evidence queries.

## 2. Automated Test Results

Executed `python -m pytest -v`:
- **Result**: **19 / 19 passed** (updated with `test_groq_client.py` tests).
- Verified components:
  - `test_pdf_processor.py` (3/3): All 10 PDFs in `data/input_pdfs/` extracted without modifying SHA-256 hashes; page numbers preserved within `1..page_count`; FSAP metadata (`World Bank & IMF`, `June 2025`, 59 pages) verified; chunking preserves numbers with units.
  - `test_web_extractor.py` (4/4): Domain authority scoring, Trafilatura HTML extraction, HTTP 403 paywall transparency, and remote PDF download/parsing verified.
  - `test_repository_and_rag.py` (2/2): SQLite embedding cache hit verified (0 redundant embeddings on second build); Hybrid RRF returns balanced evidence from both `uploaded_pdf` and `internet` partitions; numeric/fiscal tokenizer preserves `7.6%`, `7.6`, and `fy25-26`.
  - `test_fact_extraction_and_validation.py` (2/2): Rejects hallucinated numbers absent from passages (`9.9%`); reclassifies mislabeled forecasts from `historical` to `forecast`; detects conflicts across sources (`6.5%` vs `7.1%` vs `7.2%`); computes Python derived change (`+0.50 pp`); rejects uncited numerical claims in brief citation check.
  - `test_pdf_exporter.py` (1/1): Verifies exported ReportLab PDF is **1 page** (`len(doc) == 1`) and contains clickable URI link annotations for both internet URLs and PDF page links.
  - `test_api.py` (3/3): Verifies `/`, `/api/health`, `/api/pdfs/{filename}`, directory traversal blocking, missing-API-key rejection, and zero key leakage.
  - `test_pipeline_e2e.py` (1/1): Full `ResearchOrchestrator.run()` flow over real PDFs with mocked Groq outputs passes citation validation and produces a 1-page PDF.
  - `test_groq_client.py` (3/3): Verifies `GROQ_API_KEY` config error handling, domain-synonym dense vector similarity, JSON output parsing, and Groq Compound `executed_tools` URL extraction.

## 3. 24-Case Evaluation Results (`evaluation/run_evaluation.py`)

Executed `python evaluation/run_evaluation.py` against all 10 real PDFs (3,798 passages):

| Metric | Measured Result |
|---|---|
| Uploaded PDFs Indexed | 10 / 10 (942 pages, 3,798 passages) |
| Initial Cold PDF Extraction Time (10 PDFs) | 3.397 s |
| Cached Incremental PDF Check Time | 0.079 s |
| BM25 Index Build Time (3,798 passages) | 0.413 s (cached reload: 0.095 s) |
| PDF-Grounded Source Recall@8 | **20 / 20 (100.0%)** |
| Exact Page Recall@8 (±1 page) | **20 / 20 (100.0%)** |
| Average Hybrid Retrieval Latency per Query | ~0.055 s |
| Insufficient Evidence Detection (`EV-23`, `EV-24`) | **2 / 2 PASS** |
| Conflict Detection (`6.5%` MPO vs `7.1%` Rebased IDU) | **PASS** (flagged methodology/rebasing difference) |
| Derived Python Calculation (`7.6% - 7.1% = +0.50 pp`) | **PASS** (grouped by same source methodology) |
| Live Internet-Only Cases (`EV-21`, `EV-22`) & E2E Run | **PASS** (Live run `be023f51bd`: 18 sources, 24 facts, 12/12 citations verified) |

### Representative Evaluation Findings

| ID | Category | Expected Source & Finding | Actual Top Retrieval / Validation | Status |
|---|---|---|---|---|
| EV-01 | Uploaded PDF | `April-2026-India-Development-Update.pdf` p.7 (7.6% FY26 GDP) | `April-2026-India-Development-Update.pdf` p.11 (p.7 also in top-8) | PASS |
| EV-04 | Uploaded PDF | `IDU-26df18db...pdf` p.19 (SCB GNPA 1.8% Mar 2026, 1.7% Jun 2026) | `IDU-26df18db...pdf` p.19 | PASS |
| EV-08 | Uploaded PDF | `BOSIB-606133f7...pdf` p.13 (Assets ~187% of GDP) | `BOSIB-606133f7...pdf` p.13 | PASS |
| EV-13 | Conflicting Figures | FY25 GDP 6.5% (Oct 2025 MPO p.198) vs 7.1% (Apr 2026 IDU p.7) | Retrieved both + conflict detector flagged rebasing | PASS |
| EV-19 | Derived Calculation | FY25->FY26 GDP change (+0.50 pp) | Python derived `+0.50 pp` (`7.6 - 7.1`) | PASS |
| EV-23 | Insufficient Evidence | India Q4 2026 quantum hardware export revenue | Confirmed absent (`insufficient_evidence`) | PASS |

## 4. Live Groq End-to-End Evaluation (`run_id: be023f51bd`)

Executed `python evaluation/run_evaluation.py --live` on `"Indian Banking and Financial Sector"` (`India`, `"Latest available information"`):
- **Status**: `completed` (`openai/gpt-oss-120b` + `openai/gpt-oss-20b` rate-limit rotation)
- **Sources Combined**: `18` total (`10` Uploaded PDFs + `8` Internet sources)
- **Facts & Validation**: `24` structured facts extracted/derived; `4` cross-source conflicts detected and preserved
- **Citation Validation**: `12 / 12` numerical claims verified (`0` uncited claims, `0` invalid refs, `0` unmatched numbers)
- **PDF Output**: Genuine **1-page** PDF (`data/processed/exports/research_brief_be023f51bd.pdf`) with **28 clickable URI link annotations**
- **Measured Live Timings (`total_sec: 66.602s`)**:
  - Cached PDF Check: `0.081s` | Hybrid Indexing: `0.179s` | Internet Discovery: `2.965s` | Source Retrieval/Extraction: `3.624s` | Hybrid Retrieval: `0.717s` | Fact Extraction: `26.620s` | Validation: `0.037s` | Brief Generation & PDF Export: `28.961s`

## 5. Known Limitations & Observed Environment Findings

1. **Groq Account Model & TPM Limits**: On the tested Groq account, `llama-3.3-70b-versatile` and `groq/compound` returned `404 model_not_found`, while `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, and `qwen/qwen3.8-27b` are active. `GroqClient` automatically resolves active models, rotates across models on `429` TPM rate limits, and uses public Bing RSS + World Bank API discovery when `groq/compound` is unavailable.
2. **Windows Application Control DLL Policy**: On the test machine, Windows Application Control blocked loading native `.pyd` extensions in `_swigfaiss` (FAISS) and `pandas._libs.properties` (Pandas). The application detects this at import time and falls back cleanly to an L2-normalized NumPy exact-cosine index (`numpy_exact_cosine`) and pure-Python tabular grouping (`python_native`) with identical mathematical results.
3. **Sandbox Socket Isolation**: Inside the restricted sandbox, Windows loopback socketpairs used by Starlette `TestClient` and Uvicorn are blocked; running pytest and Uvicorn normally outside the network-blocked sandbox passes immediately.
