"""Compare External Memory retrieval strategies on a fixed evaluation set."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from memory_agent import search_memories


ROOT = Path(__file__).parent
CASES_FILE = ROOT / "evaluation_cases.json"


@dataclass(frozen=True)
class CaseResult:
    name: str
    kind: str
    expected_id: int | None
    recalled_ids: list[int]

    @property
    def rank(self) -> int | None:
        if self.expected_id is None:
            return None
        try:
            return self.recalled_ids.index(self.expected_id) + 1
        except ValueError:
            return None

    @property
    def reciprocal_rank(self) -> float:
        return 1 / self.rank if self.rank else 0.0

    @property
    def correctly_rejected(self) -> bool:
        return self.expected_id is None and not self.recalled_ids


def source_memory_id(source: str) -> int:
    match = re.match(r"memory:(\d+)", source)
    if not match:
        raise ValueError(f"Cannot read memory id from source: {source}")
    return int(match.group(1))


def load_cases() -> list[dict[str, object]]:
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


def evaluate(strategy: str, limit: int = 3) -> list[CaseResult]:
    return [
        CaseResult(
            name=str(case["name"]),
            kind=str(case["kind"]),
            expected_id=(
                int(case["expected_memory_id"])
                if case["expected_memory_id"] is not None
                else None
            ),
            recalled_ids=[
                source_memory_id(result.source)
                for result in search_memories(
                    str(case["question"]),
                    limit=limit,
                    strategy=strategy,
                )
            ],
        )
        for case in load_cases()
    ]


def metrics(results: list[CaseResult]) -> tuple[float, float]:
    positive_results = [result for result in results if result.expected_id is not None]
    hit_at_3 = sum(result.rank is not None for result in positive_results) / len(positive_results)
    mrr = sum(result.reciprocal_rank for result in positive_results) / len(positive_results)
    return hit_at_3, mrr


def rejection_rate(results: list[CaseResult]) -> float:
    negative_results = [result for result in results if result.expected_id is None]
    if not negative_results:
        return 0.0
    return sum(result.correctly_rejected for result in negative_results) / len(negative_results)


def print_report() -> None:
    print("=== External Memory Retrieval Evaluation ===")
    print("✓ = expected memory is in Top 3; — = not recalled\n")
    for strategy in ("keyword", "fts5", "embedding", "hybrid"):
        results = evaluate(strategy)
        print(f"[{strategy}]")
        for result in results:
            if result.expected_id is None:
                status = "✓ reject" if result.correctly_rejected else "✗ recall"
            else:
                status = f"✓ rank {result.rank}" if result.rank else "—"
            recalled = ", ".join(map(str, result.recalled_ids)) or "none"
            print(
                f"{status:8} {result.kind:8} {result.name} "
                f"(expected={result.expected_id}, recalled={recalled})"
            )
        hit_at_3, mrr = metrics(results)
        print(
            f"Hit@3={hit_at_3:.2f}  MRR={mrr:.2f}  "
            f"Reject={rejection_rate(results):.2f}\n"
        )


if __name__ == "__main__":
    print_report()
