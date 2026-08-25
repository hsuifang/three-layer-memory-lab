"""A deliberately small, observable three-layer memory experiment."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from embedding_store import DEFAULT_MIN_SCORE, MODEL_NAME
from embedding_store import rebuild_index as rebuild_embedding_index
from embedding_store import search as search_embeddings
from hybrid_search import search as search_hybrid
from llm_client import baseline_context, generate_answer, print_llm_result
from memory_store import build_match_query, rebuild_index, search as search_fts5


ROOT = Path(__file__).parent
KNOWLEDGE_ROUTING_KEYWORDS = (
    "是什麼",
    "原理",
    "差異",
    "架構",
    "設計",
    "技術",
    "Hybrid RAG",
    "資料管線",
)


@dataclass(frozen=True)
class SearchResult:
    source: str
    content: str
    score: float
    details: str | None = None


def select_sources(question: str) -> dict[str, bool]:
    """Use explicit rules so source selection is easy to inspect."""
    return {
        "built_in": True,
        "external_memory": True,
        "world_knowledge": any(
            keyword.casefold() in question.casefold()
            for keyword in KNOWLEDGE_ROUTING_KEYWORDS
        ),
    }


def keyword_score(question: str, keywords: Iterable[str]) -> int:
    """Return a transparent substring-match score (one point per keyword)."""
    normalized = question.casefold()
    return sum(keyword.casefold() in normalized for keyword in keywords)


def search_memories_keyword(question: str, limit: int = 3) -> list[SearchResult]:
    memories = json.loads((ROOT / "memories.json").read_text(encoding="utf-8"))
    results = [
        SearchResult(
            source=f"memory:{item['id']} ({item['date']})",
            content=item["content"],
            score=keyword_score(question, item["keywords"]),
        )
        for item in memories
    ]
    return sorted(
        (result for result in results if result.score > 0),
        key=lambda result: (-result.score, result.source),
    )[:limit]


def search_memories_fts5(question: str, limit: int = 3) -> list[SearchResult]:
    return [
        SearchResult(
            source=f"memory:{row['memory_id']} ({row['date']})",
            content=row["content"],
            # SQLite's BM25 is lower-is-better. Negating it keeps our trace's
            # convention that a larger displayed relevance is better.
            score=-row["bm25_score"],
        )
        for row in search_fts5(question, limit)
    ]


def search_memories_embedding(question: str, limit: int = 3) -> list[SearchResult]:
    return [
        SearchResult(
            source=f"memory:{result.memory_id} ({result.date})",
            content=result.content,
            score=result.score,
        )
        for result in search_embeddings(question, limit, min_score=DEFAULT_MIN_SCORE)
    ]


def search_memories_hybrid(question: str, limit: int = 3) -> list[SearchResult]:
    return [
        SearchResult(
            source=f"memory:{result.memory_id} ({result.date})",
            content=result.content,
            score=result.score,
            details=(
                f"fts5_rank={result.fts5_rank or '-'}, "
                f"embedding_rank={result.embedding_rank or '-'}, "
                f"cosine={result.embedding_score:.6f}"
                if result.embedding_score is not None
                else f"fts5_rank={result.fts5_rank or '-'}, embedding_rank=-"
            ),
        )
        for result in search_hybrid(question, limit)
    ]


def search_memories(
    question: str,
    limit: int = 3,
    strategy: str = "fts5",
) -> list[SearchResult]:
    if strategy == "keyword":
        return search_memories_keyword(question, limit)
    if strategy == "fts5":
        return search_memories_fts5(question, limit)
    if strategy == "embedding":
        return search_memories_embedding(question, limit)
    if strategy == "hybrid":
        return search_memories_hybrid(question, limit)
    raise ValueError(f"Unknown memory search strategy: {strategy}")


def _document_keywords(path: Path, text: str) -> set[str]:
    # Markdown headings and meaningful Latin tokens are enough for this tiny demo.
    headings = re.findall(r"^#+\s+(.+)$", text, flags=re.MULTILINE)
    latin_tokens = re.findall(r"[A-Za-z][A-Za-z0-9+.-]*(?:\s+[A-Za-z][A-Za-z0-9+.-]*)?", text)
    filename_tokens = path.stem.replace("-", " ").split()
    return {token.strip() for token in [*headings, *latin_tokens, *filename_tokens] if token.strip()}


def search_knowledge(question: str, limit: int = 2) -> list[SearchResult]:
    results: list[SearchResult] = []
    for path in sorted((ROOT / "knowledge").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        score = keyword_score(question, _document_keywords(path, text))
        # Routing already decided that knowledge is useful. A title match identifies
        # the document; each non-empty paragraph becomes an inspectable chunk.
        if score:
            paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
            for index, paragraph in enumerate(paragraphs[1:], start=1):
                results.append(
                    SearchResult(
                        source=f"{path.name}#chunk-{index}",
                        content=paragraph,
                        score=score,
                    )
                )
    return sorted(results, key=lambda result: (-result.score, result.source))[:limit]


def build_context(
    question: str,
    memory_search: str = "fts5",
) -> tuple[str, dict[str, object]]:
    routes = select_sources(question)
    profile = (ROOT / "user.md").read_text(encoding="utf-8").strip()
    memories = (
        search_memories(question, strategy=memory_search)
        if routes["external_memory"]
        else []
    )
    knowledge = search_knowledge(question) if routes["world_knowledge"] else []

    memory_text = "\n".join(f"- {item.content}" for item in memories) or "（沒有相關結果）"
    knowledge_text = "\n\n".join(item.content for item in knowledge) or "（本題未查詢或沒有相關結果）"
    context = "\n\n".join(
        [
            f"[Built-in Memory]\n{profile}",
            f"[Recalled External Memory]\n{memory_text}",
            f"[World Knowledge]\n{knowledge_text}",
            f"[Current Question]\n{question}",
        ]
    )
    trace: dict[str, object] = {
        "routes": routes,
        "memory_search": memory_search,
        "fts5_query": build_match_query(question) if memory_search == "fts5" else None,
        "embedding_model": MODEL_NAME if memory_search in {"embedding", "hybrid"} else None,
        "memories": memories,
        "knowledge": knowledge,
    }
    return context, trace


def print_trace(question: str, memory_search: str = "fts5") -> str:
    context, trace = build_context(question, memory_search)
    print("=== Routing Decision ===")
    for name, enabled in trace["routes"].items():
        print(f"{name}: {enabled}")

    print("\n=== Built-in Memory ===")
    print((ROOT / "user.md").read_text(encoding="utf-8").strip())

    print("\n=== External Memory ===")
    print(f"strategy: {trace['memory_search']}")
    if trace["fts5_query"] is not None:
        print(f"MATCH query: {trace['fts5_query'] or '（沒有可搜尋詞）'}")
    if trace["embedding_model"] is not None:
        print(f"model: {trace['embedding_model']}")
    memories = trace["memories"]
    if memories:
        for item in memories:
            print(f"[{item.score:.6f}] {item.source}: {item.content}")
            if item.details:
                print(f"  evidence: {item.details}")
    else:
        print("（沒有相關結果）")

    print("\n=== World Knowledge ===")
    knowledge = trace["knowledge"]
    if knowledge:
        for item in knowledge:
            print(f"[{item.score}] {item.source}: {item.content}")
    else:
        print("（本題未查詢或沒有相關結果）")

    print("\n=== Final Context ===")
    print(context)
    return context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="要送入 agent 的問題")
    parser.add_argument(
        "--memory-search",
        choices=("keyword", "fts5", "embedding", "hybrid"),
        default="fts5",
        help="External Memory 搜尋方式（預設：fts5）",
    )
    parser.add_argument(
        "--rebuild-memory-index",
        action="store_true",
        help="從 memories.json 重建 memory.db 後結束",
    )
    parser.add_argument(
        "--rebuild-embedding-index",
        action="store_true",
        help="從 memories.json 重建 memory_embeddings.npz 後結束",
    )
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--call-llm",
        action="store_true",
        help="將完整 context 送到 OpenAI Responses API",
    )
    llm_group.add_argument(
        "--compare-context",
        action="store_true",
        help="比較只有問題與完整三層 context 的兩次回答",
    )
    parser.add_argument(
        "--model",
        help="覆寫 .env 中的 OPENAI_MODEL",
    )
    args = parser.parse_args()
    if args.rebuild_memory_index:
        count = rebuild_index()
        print(f"已重建 memory.db，共索引 {count} 筆記憶。")
        return
    if args.rebuild_embedding_index:
        count = rebuild_embedding_index()
        print(f"已重建 memory_embeddings.npz，共索引 {count} 筆記憶。")
        return
    question = " ".join(args.question).strip() or input("請輸入問題：").strip()
    if not question:
        parser.error("問題不可為空白")
    context = print_trace(question, args.memory_search)
    if args.compare_context:
        no_memory_context = baseline_context(question)
        print("\n=== Baseline Context: without memory ===")
        print(no_memory_context)
        without_memory = generate_answer(no_memory_context, args.model)
        with_memory = generate_answer(context, args.model)
        print_llm_result("without memory", without_memory)
        print_llm_result("with three-layer context", with_memory)
    elif args.call_llm:
        result = generate_answer(context, args.model)
        print_llm_result("with three-layer context", result)


if __name__ == "__main__":
    main()
