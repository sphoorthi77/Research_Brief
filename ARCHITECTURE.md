# Architecture & Data Flow

## System Architecture Diagram

```mermaid
flowchart TD
    UI["Web Workspace UI (HTML / CSS / JS)"] -->|"POST /api/research"| API["FastAPI Backend (app/main.py)"]
    API --> ORCH["Research Orchestrator (app/orchestrator/pipeline.py)"]

    ORCH -->|"1. Scope -> Questions"| PLAN["Research Planner (app/research/planner.py)"]
    PLAN -->|"Groq Structured JSON"| LLM["GroqClient (groq SDK)"]

    ORCH -->|"2. Extract & Hash-Check"| PDF["PyMuPDF Processor (app/ingestion/pdf_processor.py)"]
    INPUT["10 Uploaded PDFs (data/input_pdfs/)"] --> PDF

    ORCH -->|"3. Grounded Search & Extraction"| WEB["Web Researcher & Extractor (web_researcher.py + web_extractor.py)"]
    WEB -->|"Groq Compound Web Search & Browser"| LLM
    WEB -->|"HTML (Trafilatura) / Remote PDF (PyMuPDF)"| CACHE["Web Cache (data/web_cache/)"]

    PDF --> STORE["SQLite Evidence Store (data/processed/evidence.db)"]
    WEB --> STORE

    STORE -->|"uploaded_pdf + internet partitions"| BM25["BM25 Keyword Retriever"]
    STORE -->|"Cached 768-dim Dense Vectors"| VEC["FAISS / NumPy Exact-Cosine Vector Retriever"]
    BM25 --> HYB["Hybrid RRF Retriever (app/rag/hybrid_retriever.py)"]
    VEC --> HYB

    HYB -->|"Top-k Grounded Passages per Question"| EXT["Structured Fact Extractor (app/research/fact_extractor.py)"]
    EXT -->|"Verified JSON Facts"| VAL["Python Validator: Figures, Units, Citations, Conflicts & Derived Math"]

    VAL -->|"Validated + Derived Facts & Conflicts"| GEN["One-Page Brief Generator + Citation Validator"]
    GEN --> EXP["ReportLab 1-Page PDF Exporter (clickable links)"]
    EXP --> API
    API -->|"Poll / Export PDF"| UI
```

## Module Responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Configuration | `app/config.py` | Loads `.env` (`GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_SEARCH_MODEL`, `GROQ_EMBEDDING_MODEL`) and manages workspace paths without exposing secrets. |
| Schemas | `app/models/schemas.py` | Pydantic models for `ResearchRequest`, `SourceRecord`, `PassageRecord`, `ExtractedFact`, `ConflictRecord`, `ResearchBrief`, `CitationEntry`, `TimingMetrics`, and `ResearchRunResult`. |
| LLM Service | `app/services/groq_client.py` | Official `groq` SDK wrapper with exponential backoff retries, JSON validation, Groq Compound search/browser extraction, and dense semantic vector generation. |
| Ingestion | `app/ingestion/pdf_processor.py` | Unmodified PDF inspection, metadata inference, reading-order block extraction, boilerplate cleanup, low-text page diagnostics, and figure-safe chunking. |
| Ingestion | `app/ingestion/web_extractor.py` | Grounding redirect resolution, domain authority ranking, `requests` + `trafilatura` extraction, remote PDF parsing, and transparent paywall/error reporting. |
| Repository | `app/repository/evidence_store.py` | SQLite persistence for sources, passages, binary-packed cached embeddings, extracted facts, and research runs. |
| Hybrid RAG | `app/rag/bm25_retriever.py`, `vector_retriever.py`, `hybrid_retriever.py` | Dual-partition BM25 + FAISS/NumPy cosine retrieval combined with Reciprocal Rank Fusion (RRF) and numeric/token overlap boosting. |
| Research Logic | `app/research/planner.py`, `web_researcher.py`, `fact_extractor.py`, `validator.py`, `brief_generator.py` | Question planning, web discovery, repository-anchored JSON fact extraction, Python figure/citation/conflict/math validation, and brief synthesis + citation verification. |
| Reporting | `app/reporting/pdf_exporter.py` | Auto-scaling ReportLab single-page PDF layout with clickable inline `[N]` citations and Source Register hyperlinks. |
| Orchestration & API | `app/orchestrator/pipeline.py`, `app/main.py` | Stage execution, live progress tracking, timing instrumentation, static UI serving, and safe PDF serving (`/api/pdfs/{filename}`). |
