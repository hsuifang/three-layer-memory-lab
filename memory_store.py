"""Build and query the SQLite FTS5 index for external memories."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path


ROOT = Path(__file__).parent
DEFAULT_DATABASE = ROOT / "memory.db"
MEMORIES_FILE = ROOT / "memories.json"


def load_memories() -> list[dict[str, object]]:
    return json.loads(MEMORIES_FILE.read_text(encoding="utf-8"))


def rebuild_index(database: Path = DEFAULT_DATABASE) -> int:
    """Recreate the derived FTS5 database from memories.json."""
    memories = load_memories()
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TABLE IF EXISTS memories_fts")
        connection.execute(
            """
            CREATE VIRTUAL TABLE memories_fts USING fts5(
                memory_id UNINDEXED,
                date UNINDEXED,
                content,
                keywords,
                tokenize = 'unicode61'
            )
            """
        )
        connection.executemany(
            """
            INSERT INTO memories_fts(memory_id, date, content, keywords)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    item["id"],
                    item["date"],
                    item["content"],
                    " ".join(item["keywords"]),
                )
                for item in memories
            ],
        )
    return len(memories)


def ensure_index(database: Path = DEFAULT_DATABASE) -> None:
    if not database.exists():
        rebuild_index(database)


def question_terms(question: str) -> list[str]:
    """Extract known Chinese keywords and Latin tokens for a safe FTS query."""
    normalized = question.casefold()
    known_keywords = {
        str(keyword)
        for memory in load_memories()
        for keyword in memory["keywords"]
    }
    matched = {
        keyword
        for keyword in known_keywords
        if keyword.casefold() in normalized
    }
    covered_latin_tokens = {
        token.casefold()
        for keyword in matched
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+.-]*", keyword)
    }
    matched.update(
        token
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+.-]*", question)
        if token.casefold() not in covered_latin_tokens
    )
    return sorted(matched, key=str.casefold)


def build_match_query(question: str) -> str:
    # Double quotes make every extracted term a literal FTS5 phrase. Doubling an
    # embedded quote is FTS5's phrase-escaping rule; SQL binding remains separate.
    terms = question_terms(question)
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def search(
    question: str,
    limit: int = 3,
    database: Path = DEFAULT_DATABASE,
) -> list[sqlite3.Row]:
    """Search memories with FTS5; lower raw BM25 values rank first."""
    match_query = build_match_query(question)
    if not match_query:
        return []

    ensure_index(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            """
            SELECT memory_id, date, content, bm25(memories_fts) AS bm25_score
            FROM memories_fts
            WHERE memories_fts MATCH ?
            ORDER BY bm25_score
            LIMIT ?
            """,
            (match_query, limit),
        ).fetchall()
