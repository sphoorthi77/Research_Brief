"""Semantic vector retriever (FAISS with NumPy exact-cosine fallback)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.models.schemas import PassageRecord, SourceCategory
from app.repository.evidence_store import EvidenceStore

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
    FAISS_LOAD_ERROR: Optional[str] = None
except Exception as exc:  # ImportError / OSError when OS App Control blocks _swigfaiss
    faiss = None  # type: ignore
    FAISS_AVAILABLE = False
    FAISS_LOAD_ERROR = str(exc)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (arr / norms).astype(np.float32)


class _VectorPartition:
    """Stores L2-normalized vectors in FAISS IndexFlatIP (or NumPy matrix fallback)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.passage_ids: list[str] = []
        self.faiss_index: Optional[Any] = None
        self.matrix: Optional[np.ndarray] = None

    def build(self, passage_ids: list[str], vectors: np.ndarray) -> None:
        self.passage_ids = list(passage_ids)
        if not self.passage_ids or vectors.size == 0:
            self.faiss_index = None
            self.matrix = None
            return
        normed = _l2_normalize(vectors.astype(np.float32))
        self.matrix = normed
        if FAISS_AVAILABLE and faiss is not None:
            idx = faiss.IndexFlatIP(self.dim)
            idx.add(normed)
            self.faiss_index = idx
        else:
            self.faiss_index = None

    def search(self, query_vec: np.ndarray, top_k: int = 15) -> list[tuple[str, float]]:
        if not self.passage_ids:
            return []
        q = _l2_normalize(query_vec.reshape(1, -1).astype(np.float32))
        k = min(top_k, len(self.passage_ids))

        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q, k)
            return [
                (self.passage_ids[idx_val], float(score))
                for idx_val, score in zip(indices[0], scores[0])
                if 0 <= idx_val < len(self.passage_ids)
            ]

        if self.matrix is not None and self.matrix.size > 0:
            # Exact cosine similarity equivalent to FAISS IndexFlatIP on L2-normalized vectors
            sims = (self.matrix @ q[0]).astype(np.float32)
            top_indices = np.argsort(-sims)[:k]
            return [(self.passage_ids[int(i)], float(sims[int(i)])) for i in top_indices]

        return []


class VectorRetriever:
    """Maintains separate vector indices for uploaded PDFs and internet sources."""

    def __init__(
        self,
        index_dir: Path,
        store: EvidenceStore,
        embedding_model: str,
        dim: int,
        embed_texts_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_query_fn: Optional[Callable[[str], list[float]]] = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.embedding_model = embedding_model
        self.dim = dim
        self.embed_texts_fn = embed_texts_fn
        self.embed_query_fn = embed_query_fn
        self.backend_name = "faiss" if FAISS_AVAILABLE else "numpy_exact_cosine"
        self.partitions: dict[SourceCategory, _VectorPartition] = {
            SourceCategory.UPLOADED_PDF: _VectorPartition(dim),
            SourceCategory.INTERNET: _VectorPartition(dim),
        }

    def _faiss_path(self, category: SourceCategory) -> Path:
        return self.index_dir / f"faiss_{category.value}.index"

    def _npy_path(self, category: SourceCategory) -> Path:
        return self.index_dir / f"vec_{category.value}.npy"

    def _ids_path(self, category: SourceCategory) -> Path:
        return self.index_dir / f"faiss_{category.value}_ids.json"

    def build_partition(
        self, category: SourceCategory, passages: list[PassageRecord]
    ) -> int:
        """
        Build or update vector index for a source category.
        Uses cached embeddings in SQLite and only calls embedding API for uncached passages.
        Returns number of newly embedded passages.
        """
        if not passages:
            self.partitions[category] = _VectorPartition(self.dim)
            return 0

        pids = [p.passage_id for p in passages]
        cached = self.store.get_cached_embeddings(pids, self.embedding_model, self.dim)
        missing = [p for p in passages if p.passage_id not in cached]

        newly_embedded = 0
        if missing:
            if self.embed_texts_fn is None:
                logger.warning("No embed_texts_fn configured; %d passages lack embeddings.", len(missing))
            else:
                texts = [
                    f"{p.section_heading + ': ' if p.section_heading else ''}{p.text[:3500]}"
                    for p in missing
                ]
                vecs = self.embed_texts_fn(texts)
                new_map = {p.passage_id: v for p, v in zip(missing, vecs) if len(v) == self.dim}
                if new_map:
                    self.store.save_embeddings(new_map, self.embedding_model, self.dim)
                    cached.update(new_map)
                    newly_embedded = len(new_map)

        ordered_ids: list[str] = []
        ordered_vecs: list[list[float]] = []
        for p in passages:
            vec = cached.get(p.passage_id)
            if vec is not None and len(vec) == self.dim:
                ordered_ids.append(p.passage_id)
                ordered_vecs.append(vec)

        part = _VectorPartition(self.dim)
        if ordered_ids:
            arr = np.array(ordered_vecs, dtype=np.float32)
            part.build(ordered_ids, arr)
            if part.faiss_index is not None and FAISS_AVAILABLE and faiss is not None:
                faiss.write_index(part.faiss_index, str(self._faiss_path(category)))
            if part.matrix is not None:
                np.save(str(self._npy_path(category)), part.matrix)
            self._ids_path(category).write_text(json.dumps(part.passage_ids), encoding="utf-8")

        self.partitions[category] = part
        return newly_embedded

    def load_partition(self, category: SourceCategory) -> bool:
        ipath = self._ids_path(category)
        if not ipath.exists():
            return False
        ids = json.loads(ipath.read_text(encoding="utf-8"))

        fpath = self._faiss_path(category)
        if FAISS_AVAILABLE and faiss is not None and fpath.exists():
            idx = faiss.read_index(str(fpath))
            part = _VectorPartition(idx.d)
            part.faiss_index = idx
            part.passage_ids = ids
            self.partitions[category] = part
            return True

        npath = self._npy_path(category)
        if npath.exists():
            mat = np.load(str(npath))
            part = _VectorPartition(mat.shape[1] if mat.ndim == 2 else self.dim)
            part.matrix = mat
            part.passage_ids = ids
            self.partitions[category] = part
            return True

        return False

    def search(
        self,
        query: str,
        category: Optional[SourceCategory] = None,
        top_k: int = 15,
    ) -> list[tuple[str, float]]:
        if self.embed_query_fn is None:
            return []
        q_vec_list = self.embed_query_fn(query)
        if not q_vec_list or len(q_vec_list) != self.dim:
            return []
        q_vec = np.array(q_vec_list, dtype=np.float32)
        if category is not None:
            return self.partitions[category].search(q_vec, top_k=top_k)
        combined: list[tuple[str, float]] = []
        for cat in (SourceCategory.UPLOADED_PDF, SourceCategory.INTERNET):
            combined.extend(self.partitions[cat].search(q_vec, top_k=top_k))
        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:top_k]
