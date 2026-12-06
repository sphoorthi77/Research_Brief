"""FastAPI backend for the Research Brief Generator."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.models.schemas import ResearchRequest, ResearchRunResult, SourceCategory
from app.orchestrator.pipeline import ResearchOrchestrator
from app.rag.vector_retriever import FAISS_AVAILABLE
from app.repository.evidence_store import EvidenceStore
from app.research.validator import PANDAS_AVAILABLE
from app.services.groq_client import GroqClient

app = FastAPI(
    title="Research Brief Generator",
    description="Evidence-grounded AI Research Brief Generator combining local PDFs and internet research via Hybrid RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache of active runs for fast polling alongside SQLite persistence
_ACTIVE_RUNS: dict[str, ResearchRunResult] = {}
_RUNS_LOCK = threading.Lock()


def _get_orchestrator() -> ResearchOrchestrator:
    settings = get_settings()
    return ResearchOrchestrator(settings=settings)


@app.get("/")
def serve_index() -> FileResponse:
    settings = get_settings()
    index_file = settings.frontend_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    settings = get_settings()
    store = EvidenceStore(settings.db_path)
    pdf_sources = store.list_sources(category=SourceCategory.UPLOADED_PDF)
    web_sources = store.list_sources(category=SourceCategory.INTERNET)
    return {
        "status": "ok",
        "groq_configured": settings.is_groq_configured(),
        "groq_model": settings.groq_model,
        "groq_search_model": settings.groq_search_model,
        "embedding_model": settings.embedding_model,
        "input_pdf_files": len(list(settings.input_pdf_dir.glob("*.pdf"))),
        "indexed_pdf_sources": len(pdf_sources),
        "cached_internet_sources": len(web_sources),
        "total_passages": len(store.list_passages()),
        "vector_backend": "faiss" if FAISS_AVAILABLE else "numpy_exact_cosine",
        "tabular_backend": "pandas" if PANDAS_AVAILABLE else "python_native",
    }


@app.post("/api/health/test-groq")
def test_groq_connection() -> dict[str, Any]:
    settings = get_settings()
    client = GroqClient(settings)
    return client.test_connection()


@app.get("/api/knowledge-base")
def get_knowledge_base() -> dict[str, Any]:
    settings = get_settings()
    store = EvidenceStore(settings.db_path)
    sources = store.list_sources()
    items = []
    for s in sources:
        items.append(
            {
                **s.model_dump(),
                "passage_count": store.count_passages_for_source(s.source_id),
            }
        )
    return {"sources": items, "total": len(items)}


@app.post("/api/knowledge-base/index")
def index_knowledge_base(build_vectors: bool = True) -> dict[str, Any]:
    orch = _get_orchestrator()
    stats = orch.ensure_uploaded_pdfs_ingested(build_vectors=build_vectors)
    sources = orch.store.list_sources(category=SourceCategory.UPLOADED_PDF)
    return {
        "stats": stats,
        "vectors_built": build_vectors,
        "sources": [s.model_dump() for s in sources],
    }


def _execute_run_background(run_id: str, req: ResearchRequest) -> None:
    orch = _get_orchestrator()

    def _on_progress(state: ResearchRunResult) -> None:
        with _RUNS_LOCK:
            _ACTIVE_RUNS[run_id] = state

    result = orch.run(request=req, run_id=run_id, progress_callback=_on_progress)
    with _RUNS_LOCK:
        _ACTIVE_RUNS[run_id] = result


@app.post("/api/research")
def start_research(req: ResearchRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    settings = get_settings()
    if not settings.is_groq_configured():
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY is not configured in .env. Please add GROQ_API_KEY to your local .env file.",
        )
    run_id = uuid.uuid4().hex[:10]
    initial = ResearchRunResult(run_id=run_id, request=req, status="queued")
    store = EvidenceStore(settings.db_path)
    store.save_run(initial)
    with _RUNS_LOCK:
        _ACTIVE_RUNS[run_id] = initial
    background_tasks.add_task(_execute_run_background, run_id, req)
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/research")
def list_research_runs() -> dict[str, Any]:
    settings = get_settings()
    store = EvidenceStore(settings.db_path)
    return {"runs": store.list_runs()}


@app.get("/api/research/{run_id}")
def get_research_run(run_id: str) -> ResearchRunResult:
    with _RUNS_LOCK:
        if run_id in _ACTIVE_RUNS:
            return _ACTIVE_RUNS[run_id]
    settings = get_settings()
    store = EvidenceStore(settings.db_path)
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Research run '{run_id}' not found.")
    return run


@app.get("/api/research/{run_id}/export-pdf")
def export_research_pdf(run_id: str) -> FileResponse:
    run = get_research_run(run_id)
    if run.status != "completed" or not run.brief or not run.pdf_export_path:
        raise HTTPException(status_code=400, detail="Research brief is not completed yet.")
    pdf_path = Path(run.pdf_export_path)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Exported PDF file not found on disk.")
    safe_topic = "".join(c if c.isalnum() or c in "-_" else "_" for c in run.request.topic)[:40]
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"Research_Brief_{safe_topic}_{run_id}.pdf",
    )


@app.get("/api/pdfs/{filename}")
def serve_input_pdf(filename: str) -> FileResponse:
    """Serve an original uploaded PDF safely so browser citations can jump to #page=N."""
    settings = get_settings()
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (settings.input_pdf_dir / filename).resolve()
    if not target.exists() or target.parent != settings.input_pdf_dir.resolve():
        raise HTTPException(status_code=404, detail="Uploaded PDF not found.")
    return FileResponse(path=target, media_type="application/pdf", filename=filename)


# Mount static frontend assets
_settings_init = get_settings()
if _settings_init.frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_settings_init.frontend_dir)), name="static")
