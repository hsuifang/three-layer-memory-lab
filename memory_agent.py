"""A deliberately small, observable three-layer memory experiment."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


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
    score: int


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


def search_memories(question: str, limit: int = 3) -> list[SearchResult]:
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


def build_context(question: str) -> tuple[str, dict[str, object]]:
    routes = select_sources(question)
    profile = (ROOT / "user.md").read_text(encoding="utf-8").strip()
    memories = search_memories(question) if routes["external_memory"] else []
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
        "memories": memories,
        "knowledge": knowledge,
    }
    return context, trace


def print_trace(question: str) -> None:
    context, trace = build_context(question)
    print("=== Routing Decision ===")
    for name, enabled in trace["routes"].items():
        print(f"{name}: {enabled}")

    print("\n=== Built-in Memory ===")
    print((ROOT / "user.md").read_text(encoding="utf-8").strip())

    print("\n=== External Memory ===")
    memories = trace["memories"]
    if memories:
        for item in memories:
            print(f"[{item.score}] {item.source}: {item.content}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="要送入 agent 的問題")
    args = parser.parse_args()
    question = " ".join(args.question).strip() or input("請輸入問題：").strip()
    if not question:
        parser.error("問題不可為空白")
    print_trace(question)


if __name__ == "__main__":
    main()
