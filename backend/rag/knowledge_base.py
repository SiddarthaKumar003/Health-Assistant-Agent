"""
Search over trusted medical documents (the "retrieval" in RAG).

Uses SQLite full-text search (BM25 ranking), built into Python, so there is
no embedding model to download or keep in memory. Build the index with:

    python -m backend.rag.ingest
"""
import logging
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

DB_PATH = Path(
    os.getenv(
        "KNOWLEDGE_DB_PATH",
        Path(__file__).resolve().parents[2] / "data" / "knowledge.db",
    )
)

STOPWORDS = set(
    """
    a about above after again all also am an and any are as at be because
    been before being below between both but by can could did do does doing
    down during each few for from further had has have having he her here
    hers him his how if in into is it its just me more most my no nor not now
    of off on once only or other our out over own same she should so some
    such than that the their them then there these they this those through
    to too under until up very was we were what when where which while who
    whom why will with would you your yours since day days week weeks month
    months year years ago feel feeling felt get got really little bit lot
    please help tell know think want test result results value range normal
    report high low mg dl ml per
    """.split()
)


def build_query(text: str, max_terms: int = 24) -> str:
    words: List[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 2 and word not in STOPWORDS and word not in words:
            words.append(word)
    # Quoting each word keeps FTS5 syntax characters from user text inert.
    return " OR ".join(f'"{word}"' for word in words[:max_terms])


def search_knowledge(text: str, limit: int = 4) -> List[Dict]:
    """Return up to `limit` passages, at most one per document."""
    query = build_query(text)
    if not query or not DB_PATH.exists():
        return []

    try:
        with closing(
            sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                "SELECT title, text, source, url FROM chunks "
                "WHERE chunks MATCH ? "
                "ORDER BY bm25(chunks, 4.0, 1.0, 0.0, 0.0) LIMIT ?",
                (query, limit * 4),
            ).fetchall()
    except sqlite3.Error as exc:
        logger.warning("Knowledge search failed: %s", exc)
        return []

    passages, seen = [], set()
    for title, body, source, url in rows:
        if title in seen:
            continue
        seen.add(title)
        passages.append(
            {"title": title, "text": body, "source": source, "url": url}
        )
        if len(passages) == limit:
            break
    return passages


def format_references(passages: List[Dict]) -> str:
    if not passages:
        return "No reference material found. Rely on general knowledge."
    return "\n\n".join(
        f"[{number}] {p['title']} ({p['source']})\n{p['text']}"
        for number, p in enumerate(passages, start=1)
    )


def cited_sources(passages: List[Dict], used: List[int]) -> List[Dict]:
    """Keep only the passages the model says it used, numbered from 1."""
    return [
        {"title": p["title"], "source": p["source"], "url": p["url"]}
        for number, p in enumerate(passages, start=1)
        if number in set(used)
    ]
