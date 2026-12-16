"""Regression tests for meta.embedding_dim updates on sync and HAR merge (#29)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import ingest_har
import sync_local_agents as sync_module
from ingest import build_database
from search import MemoryStore


def _make_stub_embedder(dim: int):
    class StubEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            vec = np.zeros(dim, dtype=np.float32)
            vec[0] = 1.0
            return np.tile(vec, (len(passages), 1))

        def embed_query(self, query):
            vec = np.zeros(dim, dtype=np.float32)
            vec[0] = 1.0
            return vec

    return StubEmbedder


def _write_codex_chat(root: Path, name: str, user_text: str, assistant_text: str) -> Path:
    path = root / "sessions" / "2026" / "04" / "10" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {"type": "session_meta", "timestamp": "2026-04-10T10:00:00Z", "payload": {"cwd": "/work/proj"}},
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:01Z",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": user_text}]},
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:02Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": assistant_text}]},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _write_har(path: Path, seq: int, role: str, text: str) -> None:
    events = [
        {
            "sequence_num": seq,
            "event_id": f"ev-{seq}",
            "event_type": role,
            "created_at": f"2026-04-10T10:0{seq}:00Z",
            "payload": {"message": {"content": [{"type": "text", "text": text}]}},
        }
    ]
    path.write_text(
        json.dumps(
            {
                "log": {
                    "entries": [
                        {
                            "request": {"url": "https://claude.ai/v1/sessions/cse_test/events"},
                            "response": {"content": {"text": json.dumps({"data": events})}},
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )


def test_sync_updates_embedding_dim_and_enables_semantic_memory_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dim = 4
    embedder_cls = _make_stub_embedder(dim)
    monkeypatch.setattr(sync_module, "EmbeddingEngine", embedder_cls)

    db_path = tmp_path / "memory.db"
    codex_dir = tmp_path / "codex"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()[0] == "0"

    _write_codex_chat(codex_dir, "rollout-dim", "Investigate WAL checkpoints", "Checkpoints are healthy.")
    res = sync_module.sync_local_agents(
        db_path=db_path,
        platforms="codex",
        codex_dir=codex_dir,
        quiet=True,
    )
    assert res["synced_count"] == 1

    with sqlite3.connect(db_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key IN ('embedding_dim', 'embedding_model')"))
    assert meta["embedding_dim"] == str(dim)
    assert meta["embedding_model"]

    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(store, "_get_embedder", lambda model_name=None: embedder_cls())
    note = store.add_memory_note(
        title="Semantic Note",
        content="Use BEGIN IMMEDIATE for SQLite concurrent writes.",
        category="architecture",
    )
    assert note["chunks_indexed"] == 1

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE source_type = 'memory_note' AND source_id = ?",
            (str(note["note_id"]),),
        ).fetchone()
    assert row is not None and row[0] is not None
    assert len(row[0]) == dim * 4

    hits = store.search_memory("concurrent writes", mode="semantic", rerank=False)
    assert any(r["source_type"] == "memory_note" for r in hits["results"])


def test_har_merge_updates_embedding_dim_and_enables_memory_note_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dim = 6
    embedder_cls = _make_stub_embedder(dim)
    monkeypatch.setattr(ingest_har, "EmbeddingEngine", embedder_cls)

    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()[0] == "0"

    har_path = tmp_path / "session.har"
    _write_har(har_path, 1, "user", "Rescued session prompt for embedding_dim test.")
    conv_uuid = "33333333-3333-4333-8333-333333333333"
    ingest_har.merge_supplement_chat(db_path, conv_uuid, "Rescued Session", [har_path], [])

    with sqlite3.connect(db_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key IN ('embedding_dim', 'embedding_model')"))
    assert meta["embedding_dim"] == str(dim)
    assert meta["embedding_model"]

    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(store, "_get_embedder", lambda model_name=None: embedder_cls())
    note = store.add_memory_note(
        title="Post-HAR Note",
        content="HAR merge now records embedding_dim cleanly.",
        category="general",
    )
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE source_type = 'memory_note' AND source_id = ?",
            (str(note["note_id"]),),
        ).fetchone()
    assert row is not None and row[0] is not None
    assert len(row[0]) == dim * 4


def test_sync_and_har_merge_reject_mismatched_embedding_dim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    codex_dir = tmp_path / "codex"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    # First sync establishes dim=4
    monkeypatch.setattr(sync_module, "EmbeddingEngine", _make_stub_embedder(4))
    _write_codex_chat(codex_dir, "rollout-first", "First prompt", "First answer")
    sync_module.sync_local_agents(db_path=db_path, platforms="codex", codex_dir=codex_dir, quiet=True)

    # Second sync with dim=8 must raise RuntimeError and roll back
    monkeypatch.setattr(sync_module, "EmbeddingEngine", _make_stub_embedder(8))
    _write_codex_chat(codex_dir, "rollout-second", "Second prompt", "Second answer")
    with pytest.raises(RuntimeError, match="dimension"):
        sync_module.sync_local_agents(db_path=db_path, platforms="codex", codex_dir=codex_dir, quiet=True)

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 1

    # HAR merge with dim=8 against dim=4 DB must also raise RuntimeError and roll back
    monkeypatch.setattr(ingest_har, "EmbeddingEngine", _make_stub_embedder(8))
    har_path = tmp_path / "mismatch.har"
    _write_har(har_path, 1, "user", "Mismatched HAR prompt")
    with pytest.raises(RuntimeError, match="dimension"):
        ingest_har.merge_supplement_chat(
            db_path, "44444444-4444-4444-8444-444444444444", "Mismatch", [har_path], []
        )

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 1
