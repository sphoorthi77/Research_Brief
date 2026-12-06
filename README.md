# Research Brief Generator

An evidence-grounded tool that produces a **one-page market or industry research brief** by combining a local knowledge base of 10 World Bank and IMF PDF reports with live internet research. Every figure is linked to a cited source and checked by Python before the brief is produced.

## Demo video link and reports: 
https://drive.google.com/drive/folders/1n1e4jMyPlqwRq3wBp3RTyz7oo2i5Iwuu?usp=sharing

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Objectives](#2-objectives)
3. [Key Features](#3-key-features)
4. [Input Documents](#4-input-documents)
5. [Architecture](#5-architecture)
6. [Pipeline in Detail](#6-pipeline-in-detail)
7. [Hybrid Retrieval (RAG)](#7-hybrid-retrieval-rag)
8. [Internet Research](#8-internet-research)
9. [Fact Extraction and Validation](#9-fact-extraction-and-validation)
10. [Output: The One-Page Brief](#10-output-the-one-page-brief)
11. [Technology Stack](#11-technology-stack)
12. [Project Structure](#12-project-structure)
13. [Installation and Setup](#13-installation-and-setup)
14. [Environment Variables (.env)](#14-environment-variables-env)
15. [Running the Application](#15-running-the-application)
16. [Using the Web Interface](#16-using-the-web-interface)
17. [API Reference](#17-api-reference)
18. [Testing and Evaluation](#18-testing-and-evaluation)
19. [Responsible Use](#19-responsible-use)
20. [Troubleshooting](#20-troubleshooting)
21. [Limitations and Future Improvements](#21-limitations-and-future-improvements)

---

## 1. Problem Statement
Analysts need quick, structured one-page briefs on a market or sector. AI-written reports often contain invented statistics, mixed reporting periods, uncited figures or silent contradictions between reports. Relying only on static PDFs misses recent policy updates and market developments.

## 2. Objectives
- Combine 10 uploaded PDFs with live internet sources and keep the two kinds of source distinguishable
- Back every number and material claim with a source, a supporting passage and a clickable reference (PDF and page, or URL)
- Detect and explain conflicting figures instead of silently picking one
- Do derived calculations in Python, not in the language model
- Deliver a one-page PDF with clickable citations

## 3. Key Features
| Feature | Description |
|---|---|
| Hybrid RAG | BM25 keyword search plus semantic search, merged with Reciprocal Rank Fusion |
| Two source partitions | `uploaded_pdf` and `internet` evidence are indexed and retrieved separately, then balanced |
| Internet discovery | Groq Compound search with domain-authority ranking |
| Full-page extraction | HTML via Trafilatura; PDFs downloaded and parsed page by page |
| Transparent failures | Paywalled or inaccessible pages are labelled and never treated as verified from snippets |
| Fact extraction | Structured facts with value, unit, period, source and passage |
| Python validation | Numbers must appear in the supporting passage; units and periods are checked |
| Conflict detection | Disagreeing figures across sources are flagged and explained |
| Derived calculations | Changes (for example +0.50 pp) are calculated by code |
| One-page PDF export | ReportLab PDF with clickable PDF-page and URL links |
| Evidence workspace | Source Register, Evidence Register, question checklist and timings in the UI |
| Run history | Previous runs can be reopened |

## 4. Input Documents
Ten PDFs are indexed (942 pages, 3,798 passages). Place them in `data/input_pdfs/`.

| Document | Publisher | Date | Pages |
|---|---|---|---|
| India Development Update | World Bank | April 2026 | 54 |
| India Financial Sector Assessment | World Bank and IMF | June 2025 | 59 |
| Global Economic Prospects | World Bank | June 2026 | 200 |
| India Development Update | World Bank | October 2026 | 54 |
| Macro Poverty Outlook (country-by-country) | World Bank | October 2025 | 304 |
| Macro Poverty Outlook: South Asia | World Bank | April 2025 | 20 |
| India Development Update | World Bank | April 2023 | 27 |
| India Development Update: Trade Opportunities in a Changing Global Context | World Bank | September 2024 | 46 |
| India Country Economic Memorandum: Becoming a High-Income Economy in a Generation | World Bank | March 2025 | 154 |
| India Development Update | World Bank | October 2023 | 24 |

Low-text cover, divider and chart-only pages are detected and logged in the source metadata instead of being silently dropped.

## 5. Architecture

```
+------------------------------------------------------------------------------+
|                         User Interface (HTML / CSS / JS)                     |
|     Enter topic, geography, period, areas | Generate | View and export brief |
+-------------------------------------+----------------------------------------+
                                      | REST
                                      v
+------------------------------------------------------------------------------+
|                         Backend (Python + FastAPI)                           |
|                                                                              |
|  Data sources             Data preparation        Hybrid retrieval (RAG)     |
|  +-----------------+      +----------------+      +------------------------+ |
|  | Uploaded PDFs   | ---> | PDF parsing    | ---> | BM25 (keywords)        | |
|  | (10 PDFs)       |      | Chunking       |      | Semantic (embeddings   | |
|  +-----------------+      | Embeddings     |      |  + FAISS / NumPy)      | |
|  | Internet        |      | Vector store   |      | Merge, rerank, top-k   | |
|  | research        |      +----------------+      +-----------+------------+ |
|  +-----------------+                                          |              |
|                                                                v              |
|                       Context builder (merge, rank, deduplicate)             |
|                                          |                                   |
|                                          v                                   |
|            Fact extraction + Python validation (numbers, citations, conflicts)|
|                                          |                                   |
|                                          v                                   |
|                         LLM (Groq): structured, cited brief                  |
+-------------------------------------+----------------------------------------+
                                      v
                    One-page research brief (UI + PDF with clickable citations)
```

## 6. Pipeline in Detail
| Stage | What happens |
|---|---|
| 1. Research planning | The scope (topic, geography, period, areas) becomes a list of research questions |
| 2. Uploaded PDF retrieval | Cached PDFs are checked by SHA-256 hash and loaded; unchanged files are not re-extracted |
| 3. Hybrid indexing | BM25 and vector indexes are built or reloaded from cache |
| 4. Internet discovery and extraction | Search, redirect resolution, authority ranking, then full-page extraction |
| 5. Hybrid retrieval | Top passages per question from both partitions, merged and balanced |
| 6. Fact extraction | The model returns structured facts with value, unit, period, source and supporting passage |
| 7. Validation | Python checks numbers, units, periods, citations and conflicts, and computes derived values |
| 8. Brief generation and PDF export | The model writes the brief from validated facts; a one-page PDF is exported |

## 7. Hybrid Retrieval (RAG)
| Component | Detail |
|---|---|
| Chunking | Heading-aware, overlapping chunks; numbers stay attached to their units |
| BM25 | Financial-aware tokenizer that keeps `7.6`, `7.6%`, fiscal years such as `FY26` and `2025-26`, and acronyms such as GNPA, CRAR and RBI |
| Semantic search | 768-dimension L2-normalised vectors (local semantic embedding by default, or a configured embedding endpoint), cached in SQLite, searched with FAISS `IndexFlatIP` |
| Fallback | If native FAISS cannot load, an exact cosine NumPy index gives identical results |
| Fusion | Reciprocal Rank Fusion, plus a query-token and numeric overlap boost and a domain-authority tie-breaker |
| Balance | Results include evidence from both uploaded PDFs and internet sources |

## 8. Internet Research
1. **Discovery:** Groq Compound (`GROQ_SEARCH_MODEL`) searches de-duplicated queries from the scope.
2. **Ranking:** URLs are resolved and scored by domain authority (for example `rbi.org.in`, `sebi.gov.in`, `mospi.gov.in`, `finmin.nic.in`, `worldbank.org`, `imf.org` above secondary news).
3. **Extraction:** HTML pages are read with `requests` and Trafilatura; downloadable PDFs are cached in `data/web_cache/` and parsed page by page.
4. **Browser fallback:** if a page is blocked or thin, a Groq browser-tool read is attempted.
5. **Transparent failure:** inaccessible or paywalled sources are labelled `paywalled_or_blocked` or `inaccessible` and are never treated as verified from a snippet.

## 9. Fact Extraction and Validation
| Check | What Python does |
|---|---|
| Number present | Rejects any number that does not appear in the supporting passage |
| Unit and period | Verifies the unit and reporting period match the passage |
| Forecast vs historical | Reclassifies mislabelled forecasts |
| Citations | Rejects numerical claims in the brief that carry no valid citation |
| Conflicts | Detects different values for the same measure across sources (for example 6.5%, 7.1% and 7.2% for FY25 GDP growth) and keeps both with an explanation |
| Derived values | Calculates changes itself (for example 7.6% − 7.1% = +0.50 pp) |

## 10. Output: The One-Page Brief
- Concise summary and key findings
- Trends and insights
- Conclusion
- Numbered citations that link to a PDF page or a web URL
- Source list distinguishing uploaded PDFs from internet sources
- Footer showing how many numerical claims were verified
- Export as a genuine **1-page PDF** with clickable links

## 11. Technology Stack
| Layer | Technology |
|---|---|
| Language | Python |
| Backend | FastAPI, Uvicorn |
| PDF parsing | PyMuPDF |
| Keyword retrieval | BM25 |
| Semantic retrieval | Dense vectors, FAISS (NumPy fallback), SQLite embedding cache |
| Web extraction | Requests, Trafilatura |
| LLM | Groq API (`groq` SDK) |
| Tabular grouping | Pandas (pure-Python fallback) |
| PDF export | ReportLab |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest, HTTPX |

## 12. Project Structure
```
research-brief-generator/
├── app/
│   ├── main.py                    FastAPI app and endpoints
│   ├── config.py                  Settings from environment variables
│   ├── models/schemas.py          Pydantic models
│   ├── ingestion/
│   │   ├── pdf_processor.py       PDF extraction, metadata, chunking
│   │   └── web_extractor.py       HTML and PDF extraction from the web
│   ├── rag/
│   │   ├── bm25_retriever.py
│   │   ├── vector_retriever.py
│   │   └── hybrid_retriever.py
│   ├── research/
│   │   ├── planner.py             Research questions from the scope
│   │   ├── web_researcher.py      Internet discovery
│   │   ├── fact_extractor.py
│   │   ├── validator.py           Numbers, citations, conflicts, derived values
│   │   └── brief_generator.py
│   ├── repository/evidence_store.py   SQLite evidence and embedding cache
│   ├── orchestrator/pipeline.py   Runs the full flow
│   ├── reporting/pdf_exporter.py  One-page PDF
│   └── services/groq_client.py    Groq calls, model rotation, retries
├── frontend/                      index.html, styles.css, app.js
├── data/
│   ├── input_pdfs/                The 10 source PDFs
│   ├── processed/                 evidence.db, indexes/, exports/
│   └── web_cache/                 Cached web pages
├── evaluation/
│   ├── eval_dataset.json          24 evaluation cases
│   └── run_evaluation.py
├── tests/                         Pytest suites
├── EVALUATION_REPORT.md
├── DEMO_SCRIPT.md
├── requirements.txt
└── .env                           Your local secrets (never committed)
```

## 13. Installation and Setup
**Requirements:** Python 3.11 or newer, a Groq API key from https://console.groq.com, internet access for live research.

```bash
git clone <your-repo-url>
cd research-brief-generator

python -m venv .venv
# Windows (PowerShell):  .\\.venv\\Scripts\\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

pip install -r requirements.txt
```
Put the 10 PDFs in `data/input_pdfs/`.

## 14. Environment Variables (.env)
Variables already set in your shell are not overwritten by `.env`. **Never commit `.env`.**

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | none | Groq API key (must be at least 10 characters to count as configured) |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Model for fact extraction and brief generation |
| `GROQ_SEARCH_MODEL` | No | `groq/compound` | Model with web search and browsing for internet discovery |
| `GROQ_EMBEDDING_MODEL` | No | `local-dense-semantic-768` | Embedding model name; the default is a local semantic embedding that needs no API |
| `EMBEDDING_DIM` | No | `768` | Embedding vector size |
| `REQUEST_TIMEOUT_SECONDS` | No | `20` | Timeout for web requests |
| `MAX_WEB_SOURCES_PER_RUN` | No | `8` | Most internet sources used in one run |
| `MAX_PASSAGES_PER_QUESTION` | No | `5` | Passages passed to the model per research question |
| `INPUT_PDF_DIR` | No | `data/input_pdfs` | Folder holding the source PDFs |
| `PROCESSED_DIR` | No | `data/processed` | Folder for the database, indexes and exports |
| `WEB_CACHE_DIR` | No | `data/web_cache` | Folder for cached web pages |

### Example `.env`
```env
# ---------------------------------------------------------
# Research Brief Generator - environment configuration
# Copy this block into a file named .env in the project root.
# NEVER commit this file to Git.
# ---------------------------------------------------------

# Required: your Groq API key (https://console.groq.com/keys)
GROQ_API_KEY=your_groq_api_key_here

# Model used to extract facts and write the brief.
GROQ_MODEL=openai/gpt-oss-120b

# Model with built-in web search for internet discovery.
# If it is not available on your account, the app falls back to
# public Bing RSS and World Bank API discovery.
GROQ_SEARCH_MODEL=groq/compound

# Optional: embeddings (the default runs locally, no API needed)
GROQ_EMBEDDING_MODEL=local-dense-semantic-768
EMBEDDING_DIM=768

# Optional: research limits
REQUEST_TIMEOUT_SECONDS=20
MAX_WEB_SOURCES_PER_RUN=8
MAX_PASSAGES_PER_QUESTION=5

# Optional: custom data folders (defaults shown)
# INPUT_PDF_DIR=data/input_pdfs
# PROCESSED_DIR=data/processed
# WEB_CACHE_DIR=data/web_cache
```

### Tuning guide
| Goal | Change |
|---|---|
| More internet coverage | Raise `MAX_WEB_SOURCES_PER_RUN` (slower, uses more tokens) |
| Richer evidence per question | Raise `MAX_PASSAGES_PER_QUESTION` |
| Rate-limit (429) errors | Use a smaller model in `GROQ_MODEL`; the client also rotates between active models |
| "Model not found" errors | Set `GROQ_MODEL` and `GROQ_SEARCH_MODEL` to models active on your account |
| Slow web pages | Raise `REQUEST_TIMEOUT_SECONDS` |

### Keeping secrets out of Git
```gitignore
.env
.venv/
__pycache__/
data/web_cache/
data/processed/
```

## 15. Running the Application
```bash
python -m uvicorn app.main:app --reload
```
Open **http://127.0.0.1:8000**. Interactive API docs are at http://127.0.0.1:8000/docs.

## 16. Using the Web Interface
1. Check the header: **KB** shows the indexed PDFs and passages; **Groq** shows whether the API is configured. **Test API** checks the live connection.
2. Click **Index PDFs** once to build the knowledge base.
3. Enter the **topic**, **geography**, **timeframe** and **areas to cover** (one per line), or use a quick preset.
4. Choose whether to **discover internet sources**.
5. Click **Generate Research Brief** and follow the workflow progress and live log.
6. Review the tabs:
   - **One-Page Brief:** the finished brief
   - **Source Register:** every source, labelled uploaded PDF or internet
   - **Evidence Register:** facts with values, periods, sources and flagged conflicts (searchable)
   - **Checklist & Metrics:** coverage of each research question and stage timings
   - **Knowledge Base:** the indexed PDFs
7. Click **Export 1-Page PDF** to download the brief.
8. Reopen earlier runs from **Recent Runs**.

## 17. API Reference
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/api/health` | Status, models, passages, vector backend |
| POST | `/api/health/test-groq` | Test the live Groq connection |
| GET | `/api/knowledge-base` | Inventory of indexed PDFs |
| POST | `/api/knowledge-base/index` | Index PDFs (optionally build vectors) |
| POST | `/api/research` | Start a research run in the background |
| GET | `/api/research` | List recent runs |
| GET | `/api/research/{run_id}` | Run status and results |
| GET | `/api/research/{run_id}/export-pdf` | Download the one-page PDF |
| GET | `/api/pdfs/{filename}` | Open a source PDF (path traversal is blocked) |

## 18. Testing and Evaluation
### Automated tests
```bash
python -m pytest -v
```
19 tests pass.

| Test file | What it covers |
|---|---|
| `test_pdf_processor.py` | All 10 PDFs extracted with unchanged hashes, page numbers in range, metadata, numbers kept with units |
| `test_web_extractor.py` | Domain authority scoring, HTML extraction, HTTP 403 paywall handling, remote PDF download |
| `test_repository_and_rag.py` | Embedding cache hit, balanced hybrid retrieval, tokenizer keeps `7.6%` and `FY25-26` |
| `test_fact_extraction_and_validation.py` | Rejects a hallucinated number, reclassifies forecasts, detects conflicts, computes derived changes, rejects uncited claims |
| `test_pdf_exporter.py` | Exported PDF is one page with clickable links |
| `test_api.py` | Endpoints, directory traversal blocked, missing key rejected, no key leakage |
| `test_pipeline_e2e.py` | Full run over the real PDFs with mocked Groq output |
| `test_groq_client.py` | Config errors, JSON parsing, search tool URL extraction |

### My 24-case evaluation
I wrote 24 questions covering facts in the PDFs, conflicting editions, different reporting periods, derived calculations, internet-only questions and unanswerable questions, with the expected source and page decided in advance.

```bash
python evaluation/run_evaluation.py          # offline
python evaluation/run_evaluation.py --live   # includes live internet research
```
| Measure | Result |
|---|---|
| Correct source PDF in top 8 | 20/20 (100%) |
| Exact page in top 8 | 20/20 (100%) |
| Insufficient-evidence cases | 2/2 |
| Conflict detection (6.5% vs 7.1%, rebasing) | Passed |
| Python-derived calculation (7.6% − 7.1% = +0.50 pp) | Passed |
| Internet-only cases | Need the live run; passed in the live run |
| Indexing | 10/10 PDFs, 942 pages, 3,798 passages |
| Average retrieval latency | about 0.055 s per query |

### Live run (Indian Banking and Financial Sector, India)
| Measure | Result |
|---|---|
| Sources combined | 18 (10 PDFs and 8 internet) |
| Facts extracted or derived | 24 |
| Conflicts detected and preserved | 4 |
| Numerical claims verified | **12 / 12** (0 uncited, 0 invalid references, 0 unmatched numbers) |
| Output | 1-page PDF with 28 clickable links |
| Total time | about 66.6 s |

Full report: `EVALUATION_REPORT.md`

## 19. Responsible Use
| Area | What the project does |
|---|---|
| Personal data | Inputs are a topic, geography and period; no personal data is needed |
| Sources | Public World Bank and IMF reports and public web pages |
| Traceability | Every figure carries a numbered citation linking to a PDF page or a URL |
| Number checking | Python verifies numbers against the supporting passage and calculates derived values itself |
| Conflicts | Disagreeing figures are shown with an explanation, not hidden |
| Weak evidence | Questions without support are marked "insufficient evidence"; blocked pages are labelled unverified |
| Source separation | Uploaded PDFs and internet sources are labelled differently |
| Human check | Nothing is published automatically; open the key citations and confirm figures before sharing a brief |
| Security | The API key is in `.env` and never returned by the API; directory traversal is blocked when serving PDFs |

## 20. Troubleshooting
| Problem | Likely cause and fix |
|---|---|
| `model_not_found` (404) from Groq | The model is not active on your account; change `GROQ_MODEL` or `GROQ_SEARCH_MODEL`. The client also resolves active models automatically. |
| Rate limit (429) or token-per-minute errors | The client rotates between models; retry later or use a smaller model |
| FAISS or Pandas fails to import (for example blocked by Windows Application Control) | The app detects this and falls back to a NumPy exact-cosine index and pure-Python grouping with the same results |
| Internet sources are missing | Check connectivity and `GROQ_SEARCH_MODEL`; the app falls back to Bing RSS and World Bank API discovery |
| A source shows `paywalled_or_blocked` | The page could not be read; it is excluded from verified facts by design |
| "KB: 0/10 PDFs" | Put the PDFs in `data/input_pdfs/` and click Index PDFs |

## 21. Limitations and Future Improvements
- Live web results vary with the search tool and the model account
- Older reports may be superseded by newer ones, so check report dates
- My evaluation set has 24 cases written by me and the live run covers one topic
- Exact-page recall counts a page as found if it is anywhere in the top 8, which is lenient
- Future work: a human approval step before export, more live evaluation topics and user-uploaded PDFs through the UI
