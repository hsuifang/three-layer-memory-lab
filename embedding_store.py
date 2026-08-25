"""Build and query a small local embedding index for external memories."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding


ROOT = Path(__file__).parent
MEMORIES_FILE = ROOT / "memories.json"
DEFAULT_INDEX = ROOT / "memory_embeddings.npz"
MODEL_CACHE = ROOT / ".model-cache"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MIN_SCORE = 0.25


@dataclass(frozen=True)
class EmbeddingResult:
    memory_id: int
    date: str
    content: str
    score: float


def load_memories() -> list[dict[str, object]]:
    return json.loads(MEMORIES_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def embedding_model() -> TextEmbedding:
    # This project creates a fresh mean-pooled index, so FastEmbed's warning
    # about compatibility with its older CLS-pooled output does not apply.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The model .* now uses mean pooling instead of CLS embedding.*",
        )
        return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE))


def normalize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def memory_text(memory: dict[str, object]) -> str:
    keywords = "、".join(str(keyword) for keyword in memory["keywords"])
    return f"{memory['content']} 關鍵詞：{keywords}"


def rebuild_index(index_path: Path = DEFAULT_INDEX) -> int:
    memories = load_memories()
    vectors = normalize(
        np.asarray(
            list(
                embedding_model().passage_embed(
                    [memory_text(memory) for memory in memories]
                )
            )
        )
    )
    np.savez_compressed(
        index_path,
        model_name=np.asarray(MODEL_NAME),
        memory_ids=np.asarray([memory["id"] for memory in memories], dtype=np.int64),
        dates=np.asarray([memory["date"] for memory in memories]),
        contents=np.asarray([memory["content"] for memory in memories]),
        vectors=vectors,
    )
    return len(memories)


def ensure_index(index_path: Path = DEFAULT_INDEX) -> None:
    if not index_path.exists():
        rebuild_index(index_path)


def search(
    question: str,
    limit: int = 3,
    index_path: Path = DEFAULT_INDEX,
    min_score: float | None = None,
) -> list[EmbeddingResult]:
    ensure_index(index_path)
    query_vector = normalize(
        np.asarray(list(embedding_model().query_embed(question))[0])
    )[0]

    with np.load(index_path, allow_pickle=False) as index:
        stored_model = str(index["model_name"])
        if stored_model != MODEL_NAME:
            raise ValueError(
                "Embedding index model does not match the configured model; "
                "rebuild the index."
            )
        scores = index["vectors"] @ query_vector
        ranked_indices = [
            int(position)
            for position in np.argsort(scores)[::-1]
            if min_score is None or scores[position] >= min_score
        ][:limit]
        return [
            EmbeddingResult(
                memory_id=int(index["memory_ids"][position]),
                date=str(index["dates"][position]),
                content=str(index["contents"][position]),
                score=float(scores[position]),
            )
            for position in ranked_indices
        ]
