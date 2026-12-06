"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
# Load .env from project root without overriding explicit process environment variables
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


@dataclass
class Settings:
    """Centralized configuration for the Research Brief Generator."""

    base_dir: Path = BASE_DIR
    input_pdf_dir: Path = field(default_factory=lambda: Path(os.getenv("INPUT_PDF_DIR", str(BASE_DIR / "data" / "input_pdfs"))))
    processed_dir: Path = field(default_factory=lambda: Path(os.getenv("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))))
    web_cache_dir: Path = field(default_factory=lambda: Path(os.getenv("WEB_CACHE_DIR", str(BASE_DIR / "data" / "web_cache"))))
    frontend_dir: Path = field(default_factory=lambda: BASE_DIR / "frontend")

    db_path: Path = field(init=False)
    exports_dir: Path = field(init=False)
    index_dir: Path = field(init=False)

    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    groq_search_model: str = field(default_factory=lambda: os.getenv("GROQ_SEARCH_MODEL", "groq/compound"))
    embedding_model: str = field(default_factory=lambda: os.getenv("GROQ_EMBEDDING_MODEL", "local-dense-semantic-768"))
    embedding_dimensions: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "768")))

    request_timeout_seconds: int = field(default_factory=lambda: int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20")))
    max_web_sources_per_run: int = field(default_factory=lambda: int(os.getenv("MAX_WEB_SOURCES_PER_RUN", "8")))
    max_passages_per_question: int = field(default_factory=lambda: int(os.getenv("MAX_PASSAGES_PER_QUESTION", "5")))

    def __post_init__(self) -> None:
        self.db_path = self.processed_dir / "evidence.db"
        self.exports_dir = self.processed_dir / "exports"
        self.index_dir = self.processed_dir / "indexes"
        self.input_pdf_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.web_cache_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def get_groq_api_key(self) -> str:
        """Read GROQ_API_KEY dynamically from .env / environment without storing on public state."""
        load_dotenv(dotenv_path=self.base_dir / ".env", override=False)
        return os.getenv("GROQ_API_KEY", "").strip()

    def is_groq_configured(self) -> bool:
        """Return True if a non-empty GROQ_API_KEY is present."""
        key = self.get_groq_api_key()
        return bool(key and len(key) >= 10)


def get_settings() -> Settings:
    """Return fresh settings instance."""
    return Settings()
