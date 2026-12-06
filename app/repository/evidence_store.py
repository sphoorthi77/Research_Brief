"""SQLite evidence repository for sources, passages, cached embeddings, facts, and research runs."""

from __future__ import annotations

import json
import sqlite3
import struct
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from app.models.schemas import (
    ExtractedFact,
    PassageRecord,
    ResearchRunResult,
    SourceCategory,
    SourceRecord,
)


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


class EvidenceStore:
    """Thread-safe SQLite repository storing sources, passages, embeddings, facts, and runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    source_category TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    publisher TEXT NOT NULL,
                    publication_date TEXT,
                    reporting_period TEXT,
                    access_date TEXT,
                    original_filename TEXT,
                    local_file_path TEXT,
                    original_url TEXT,
                    page_count INTEGER,
                    low_text_pages_json TEXT NOT NULL DEFAULT '[]',
                    retrieval_status TEXT NOT NULL,
                    retrieval_note TEXT,
                    file_hash TEXT,
                    authority_score REAL NOT NULL DEFAULT 0.5,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sources_category ON sources(source_category);
                CREATE INDEX IF NOT EXISTS idx_sources_hash ON sources(file_hash);
                CREATE INDEX IF NOT EXISTS idx_sources_url ON sources(original_url);

                CREATE TABLE IF NOT EXISTS passages (
                    passage_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_category TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    section_heading TEXT,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES sources(source_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_passages_source ON passages(source_id);
                CREATE INDEX IF NOT EXISTS idx_passages_category ON passages(source_category);

                CREATE TABLE IF NOT EXISTS passage_embeddings (
                    passage_id TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    PRIMARY KEY (passage_id, embedding_model, dim),
                    FOREIGN KEY (passage_id) REFERENCES passages(passage_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS research_runs (
                    run_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    geography TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS facts (
                    fact_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    passage_id TEXT NOT NULL,
                    claim_or_indicator TEXT NOT NULL,
                    numerical_value REAL,
                    verification_status TEXT NOT NULL,
                    fact_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, fact_id)
                );
                """
            )

    def upsert_source_and_passages(
        self, source: SourceRecord, passages: list[PassageRecord]
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    source_id, source_category, source_type, title, publisher,
                    publication_date, reporting_period, access_date, original_filename,
                    local_file_path, original_url, page_count, low_text_pages_json,
                    retrieval_status, retrieval_note, file_hash, authority_score, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    source_category=excluded.source_category,
                    source_type=excluded.source_type,
                    title=excluded.title,
                    publisher=excluded.publisher,
                    publication_date=excluded.publication_date,
                    reporting_period=excluded.reporting_period,
                    access_date=excluded.access_date,
                    original_filename=excluded.original_filename,
                    local_file_path=excluded.local_file_path,
                    original_url=excluded.original_url,
                    page_count=excluded.page_count,
                    low_text_pages_json=excluded.low_text_pages_json,
                    retrieval_status=excluded.retrieval_status,
                    retrieval_note=excluded.retrieval_note,
                    file_hash=excluded.file_hash,
                    authority_score=excluded.authority_score,
                    updated_at=excluded.updated_at
                """,
                (
                    source.source_id,
                    source.source_category.value,
                    source.source_type,
                    source.title,
                    source.publisher,
                    source.publication_date,
                    source.reporting_period,
                    source.access_date,
                    source.original_filename,
                    source.local_file_path,
                    source.original_url,
                    source.page_count,
                    json.dumps(source.low_text_pages),
                    source.retrieval_status.value,
                    source.retrieval_note,
                    source.file_hash,
                    source.authority_score,
                    now,
                ),
            )
            conn.execute("DELETE FROM passages WHERE source_id = ?", (source.source_id,))
            conn.executemany(
                """
                INSERT INTO passages (
                    passage_id, source_id, source_category, chunk_index,
                    page_number, section_heading, text, char_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.passage_id,
                        p.source_id,
                        p.source_category.value,
                        p.chunk_index,
                        p.page_number,
                        p.section_heading,
                        p.text,
                        p.char_count or len(p.text),
                    )
                    for p in passages
                ],
            )

    @staticmethod
    def _row_to_source(row: sqlite3.Row) -> SourceRecord:
        return SourceRecord(
            source_id=row["source_id"],
            source_category=SourceCategory(row["source_category"]),
            source_type=row["source_type"],
            title=row["title"],
            publisher=row["publisher"],
            publication_date=row["publication_date"],
            reporting_period=row["reporting_period"],
            access_date=row["access_date"],
            original_filename=row["original_filename"],
            local_file_path=row["local_file_path"],
            original_url=row["original_url"],
            page_count=row["page_count"],
            low_text_pages=json.loads(row["low_text_pages_json"] or "[]"),
            retrieval_status=row["retrieval_status"],
            retrieval_note=row["retrieval_note"],
            file_hash=row["file_hash"],
            authority_score=row["authority_score"],
        )

    @staticmethod
    def _row_to_passage(row: sqlite3.Row) -> PassageRecord:
        return PassageRecord(
            passage_id=row["passage_id"],
            source_id=row["source_id"],
            source_category=SourceCategory(row["source_category"]),
            chunk_index=row["chunk_index"],
            page_number=row["page_number"],
            section_heading=row["section_heading"],
            text=row["text"],
            char_count=row["char_count"],
        )

    def get_source(self, source_id: str) -> Optional[SourceRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sources WHERE source_id = ?", (source_id,)).fetchone()
            return self._row_to_source(row) if row else None

    def get_source_by_filename_and_hash(self, filename: str, file_hash: str) -> Optional[SourceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE original_filename = ? AND file_hash = ?",
                (filename, file_hash),
            ).fetchone()
            return self._row_to_source(row) if row else None

    def get_source_by_url(self, url: str) -> Optional[SourceRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sources WHERE original_url = ?", (url,)).fetchone()
            return self._row_to_source(row) if row else None

    def list_sources(self, category: Optional[SourceCategory] = None) -> list[SourceRecord]:
        with self._connect() as conn:
            if category is not None:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE source_category = ? ORDER BY title",
                    (category.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sources ORDER BY source_category, title").fetchall()
            return [self._row_to_source(r) for r in rows]

    def get_passage(self, passage_id: str) -> Optional[PassageRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM passages WHERE passage_id = ?", (passage_id,)).fetchone()
            return self._row_to_passage(row) if row else None

    def list_passages(
        self,
        category: Optional[SourceCategory] = None,
        source_ids: Optional[list[str]] = None,
    ) -> list[PassageRecord]:
        with self._connect() as conn:
            query = "SELECT * FROM passages"
            params: list[str] = []
            clauses: list[str] = []
            if category is not None:
                clauses.append("source_category = ?")
                params.append(category.value)
            if source_ids:
                placeholders = ",".join("?" for _ in source_ids)
                clauses.append(f"source_id IN ({placeholders})")
                params.extend(source_ids)
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            query += " ORDER BY source_id, chunk_index"
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_passage(r) for r in rows]

    def count_passages_for_source(self, source_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM passages WHERE source_id = ?", (source_id,)).fetchone()
            return int(row["cnt"]) if row else 0

    def get_cached_embeddings(
        self, passage_ids: list[str], embedding_model: str, dim: int
    ) -> dict[str, list[float]]:
        if not passage_ids:
            return {}
        result: dict[str, list[float]] = {}
        with self._connect() as conn:
            for i in range(0, len(passage_ids), 500):
                batch = passage_ids[i : i + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT passage_id, vector_blob FROM passage_embeddings "
                    f"WHERE embedding_model = ? AND dim = ? AND passage_id IN ({placeholders})",
                    [embedding_model, dim, *batch],
                ).fetchall()
                for row in rows:
                    result[row["passage_id"]] = _unpack_vector(row["vector_blob"])
        return result

    def save_embeddings(
        self, vectors: dict[str, list[float]], embedding_model: str, dim: int
    ) -> None:
        if not vectors:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO passage_embeddings (passage_id, embedding_model, dim, vector_blob)
                VALUES (?, ?, ?, ?)
                """,
                [(pid, embedding_model, dim, _pack_vector(vec)) for pid, vec in vectors.items()],
            )

    def save_run(self, run: ResearchRunResult) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM research_runs WHERE run_id = ?", (run.run_id,)).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO research_runs (run_id, topic, geography, status, result_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    result_json=excluded.result_json,
                    updated_at=excluded.updated_at
                """,
                (
                    run.run_id,
                    run.request.topic,
                    run.request.geography,
                    run.status,
                    run.model_dump_json(),
                    created_at,
                    now,
                ),
            )
            if run.facts:
                conn.execute("DELETE FROM facts WHERE run_id = ?", (run.run_id,))
                conn.executemany(
                    """
                    INSERT INTO facts (
                        fact_id, run_id, source_id, passage_id,
                        claim_or_indicator, numerical_value, verification_status, fact_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            f.fact_id,
                            run.run_id,
                            f.source_id,
                            f.passage_id,
                            f.claim_or_indicator,
                            f.numerical_value,
                            f.verification_status.value,
                            f.model_dump_json(),
                        )
                        for f in run.facts
                    ],
                )

    def get_run(self, run_id: str) -> Optional[ResearchRunResult]:
        with self._connect() as conn:
            row = conn.execute("SELECT result_json FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            return ResearchRunResult.model_validate_json(row["result_json"])

    def list_runs(self, limit: int = 20) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, topic, geography, status, created_at, updated_at FROM research_runs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_facts_for_run(self, run_id: str) -> list[ExtractedFact]:
        with self._connect() as conn:
            rows = conn.execute("SELECT fact_json FROM facts WHERE run_id = ?", (run_id,)).fetchall()
            return [ExtractedFact.model_validate_json(r["fact_json"]) for r in rows]
