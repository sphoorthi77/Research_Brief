"""BM25 keyword retriever with financial/numeric-aware tokenization and dual source-category indices."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from app.models.schemas import PassageRecord, SourceCategory

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "as",
    "at", "from", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "it", "its", "their", "they", "which", "who", "whom", "into", "over", "under",
    "between", "during", "than", "also", "such", "more", "most", "about",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[./-][a-zA-Z0-9]+)*%?")


def tokenize_financial_text(text: str) -> list[str]:
    """
    Tokenize text while preserving numbers, decimals (7.6), percentages (7.6%),
    fiscal years (fy26, 2025-26), and acronyms (gnpa, crar, rbi).
    """
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip(".,;:")
        if not clean or clean in _STOPWORDS:
            continue
        tokens.append(clean)
        # Also emit stripped numeric form for percentages so '7.6%' matches '7.6'
        if clean.endswith("%") and len(clean) > 1:
            tokens.append(clean[:-1])
            tokens.append("percent")
        # Split compound fiscal/year ranges like '2025-26' or 'fy25/26' into parts too
        if ("-" in clean or "/" in clean) and any(ch.isdigit() for ch in clean):
            for part in re.split(r"[-/]", clean):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class _BM25Partition:
    def __init__(self) -> None:
        self.passage_ids: list[str] = []
        self.bm25: Optional[BM25Okapi] = None

    def build(self, passages: list[PassageRecord]) -> None:
        self.passage_ids = [p.passage_id for p in passages]
        if not passages:
            self.bm25 = None
            return
        corpus = [
            tokenize_financial_text(f"{p.section_heading or ''} {p.text}")
            for p in passages
        ]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        if not self.bm25 or not self.passage_ids:
            return []
        q_tokens = tokenize_financial_text(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[:top_k]
        return [
            (self.passage_ids[i], float(scores[i]))
            for i in ranked_indices
            if float(scores[i]) > 0.0
        ]


class BM25Retriever:
    """Maintains separate BM25 indices for uploaded PDFs and internet sources with persistence."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.partitions: dict[SourceCategory, _BM25Partition] = {
            SourceCategory.UPLOADED_PDF: _BM25Partition(),
            SourceCategory.INTERNET: _BM25Partition(),
        }

    def _partition_path(self, category: SourceCategory) -> Path:
        return self.index_dir / f"bm25_{category.value}.pkl"

    def build_partition(self, category: SourceCategory, passages: list[PassageRecord]) -> None:
        part = _BM25Partition()
        part.build(passages)
        self.partitions[category] = part
        with open(self._partition_path(category), "wb") as f:
            pickle.dump({"passage_ids": part.passage_ids, "bm25": part.bm25}, f)

    def load_partition(self, category: SourceCategory) -> bool:
        path = self._partition_path(category)
        if not path.exists():
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        part = _BM25Partition()
        part.passage_ids = data.get("passage_ids", [])
        part.bm25 = data.get("bm25")
        self.partitions[category] = part
        return True

    def search(
        self,
        query: str,
        category: Optional[SourceCategory] = None,
        top_k: int = 15,
    ) -> list[tuple[str, float]]:
        if category is not None:
            return self.partitions[category].search(query, top_k=top_k)
        combined: list[tuple[str, float]] = []
        for cat in (SourceCategory.UPLOADED_PDF, SourceCategory.INTERNET):
            combined.extend(self.partitions[cat].search(query, top_k=top_k))
        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:top_k]
