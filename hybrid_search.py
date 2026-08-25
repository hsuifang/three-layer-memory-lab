"""Fuse FTS5 and embedding retrieval with reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass

from embedding_store import DEFAULT_MIN_SCORE, search as search_embeddings
from memory_store import search as search_fts5


RRF_K = 60
FTS5_WEIGHT = 1.1
EMBEDDING_WEIGHT = 1.0


@dataclass(frozen=True)
class HybridResult:
    memory_id: int
    date: str
    content: str
    score: float
    fts5_rank: int | None
    embedding_rank: int | None
    embedding_score: float | None


def reciprocal_rank(rank: int, weight: float = 1.0, k: int = RRF_K) -> float:
    return weight / (k + rank)


def search(question: str, limit: int = 3) -> list[HybridResult]:
    candidate_limit = max(limit, 5)
    fts5_results = search_fts5(question, candidate_limit)
    embedding_results = search_embeddings(question, candidate_limit)
    candidates: dict[int, dict[str, object]] = {}

    for rank, row in enumerate(fts5_results, start=1):
        memory_id = int(row["memory_id"])
        candidates[memory_id] = {
            "memory_id": memory_id,
            "date": str(row["date"]),
            "content": str(row["content"]),
            "score": reciprocal_rank(rank, FTS5_WEIGHT),
            "fts5_rank": rank,
            "embedding_rank": None,
            "embedding_score": None,
        }

    for rank, result in enumerate(embedding_results, start=1):
        if result.score < DEFAULT_MIN_SCORE:
            continue
        candidate = candidates.setdefault(
            result.memory_id,
            {
                "memory_id": result.memory_id,
                "date": result.date,
                "content": result.content,
                "score": 0.0,
                "fts5_rank": None,
                "embedding_rank": None,
                "embedding_score": None,
            },
        )
        candidate["score"] = float(candidate["score"]) + reciprocal_rank(
            rank, EMBEDDING_WEIGHT
        )
        candidate["embedding_rank"] = rank
        candidate["embedding_score"] = result.score

    ranked = sorted(
        candidates.values(),
        key=lambda candidate: (-float(candidate["score"]), int(candidate["memory_id"])),
    )[:limit]
    return [HybridResult(**candidate) for candidate in ranked]
