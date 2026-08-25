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
    expected_id: int
    recalled_ids: list[int]

    @property
    def rank(self) -> int | None:
        try:
            return self.recalled_ids.index(self.expected_id) + 1
        except ValueError:
            return None

    @property
    def reciprocal_rank(self) -> float:
        return 1 / self.rank if self.rank else 0.0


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
            expected_id=int(case["expected_memory_id"]),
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
    hit_at_3 = sum(result.rank is not None for result in results) / len(results)
    mrr = sum(result.reciprocal_rank for result in results) / len(results)
    return hit_at_3, mrr


def print_report() -> None:
    print("=== External Memory Retrieval Evaluation ===")
    print("✓ = expected memory is in Top 3; — = not recalled\n")
    for strategy in ("keyword", "fts5"):
        results = evaluate(strategy)
        print(f"[{strategy}]")
        for result in results:
            status = f"✓ rank {result.rank}" if result.rank else "—"
            recalled = ", ".join(map(str, result.recalled_ids)) or "none"
            print(
                f"{status:8} {result.kind:8} {result.name} "
                f"(expected={result.expected_id}, recalled={recalled})"
            )
        hit_at_3, mrr = metrics(results)
        print(f"Hit@3={hit_at_3:.2f}  MRR={mrr:.2f}\n")


if __name__ == "__main__":
    print_report()
