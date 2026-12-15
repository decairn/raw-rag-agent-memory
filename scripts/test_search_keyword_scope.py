"""Regression tests for keyword recall within a requested search scope."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ingest import build_database
from search import MemoryStore
from text_utils import build_fts_query


@pytest.mark.parametrize(
    ("scope", "target", "distractor", "filters"),
    [
        (
            "conversation",
            ("message", "target-conversation", "2026-06-15T12:00:00Z"),
            ("message", "other-conversation", "2026-06-15T12:00:00Z"),
            {"conversation_id": "target-conversation"},
        ),
        (
            "source type",
            ("message", "", "2026-06-15T12:00:00Z"),
            ("attachment", "", "2026-06-15T12:00:00Z"),
            {"source_types": ["message"]},
        ),
        (
            "exclude attachments",
            ("message", "", "2026-06-15T12:00:00Z"),
            ("attachment", "", "2026-06-15T12:00:00Z"),
            {"include_attachments": False},
        ),
        (
            "date from",
            ("message", "", "2026-06-15T12:00:00Z"),
            ("message", "", "2026-06-14T12:00:00Z"),
            {"date_from": "2026-06-15"},
        ),
        (
            "date to",
            ("message", "", "2026-06-15T12:00:00Z"),
            ("message", "", "2026-06-16T12:00:00Z"),
            {"date_to": "2026-06-15"},
        ),
    ],
)
def test_keyword_filters_before_candidate_limit(
    tmp_path: Path, scope: str, target: tuple[str, str, str],
    distractor: tuple[str, str, str], filters: dict[str, object],
) -> None:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        if scope == "conversation":
            conn.execute(
                "INSERT INTO conversations(uuid, short_id, name) VALUES (?, ?, ?)",
                ("target-conversation", "target", "Target"),
            )
        conn.execute(
            """INSERT INTO chunks(source_type, conversation_uuid, created_at, text, fts_tokens)
               VALUES (?, ?, ?, 'eligible', ?)""",
            (*target, "needle " + "filler " * 200),
        )
        eligible_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.executemany(
            """INSERT INTO chunks(source_type, conversation_uuid, created_at, title, text, fts_tokens)
               VALUES (?, ?, ?, 'needle', 'distractor', 'needle')""",
            [distractor] * 241,
        )
        global_ids = [row[0] for row in conn.execute(
            """SELECT c.id, bm25(chunks_fts, 3.0, 2.0, 1.0) AS rank_score
               FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
               WHERE chunks_fts MATCH ? ORDER BY rank_score LIMIT ?""",
            (build_fts_query("needle"), 240),
        )]
        assert eligible_id not in global_ids

    result = MemoryStore(db_path=db_path).search_memory(
        "needle", mode="keyword", top_k=1, rerank_candidates=1,
        rerank=False, expand_turns=False, **filters,
    )
    assert [hit["chunk_id"] for hit in result["results"]] == [eligible_id]
