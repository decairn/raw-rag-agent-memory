"""Regression tests for model and vector generation consistency during live rebuilds."""

import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from ingest import build_database
from search import MemoryStore


class FakeEmbedder:
    created: list[str] = []
    on_passages = None

    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.created.append(model_name)

    def embed_query(self, query: str) -> np.ndarray:
        return np.array([1, 0, 0] if self.model_name == "new-wide" else [0, 1], dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if FakeEmbedder.on_passages is not None:
            FakeEmbedder.on_passages()
        vector = self.embed_query("")
        return np.tile(vector, (len(texts), 1))


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("search.EmbeddingEngine", FakeEmbedder)
    FakeEmbedder.created = []
    FakeEmbedder.on_passages = None
    path = tmp_path / "memory.db"
    build_database(db_path=path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(path) as conn:
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                         [("embedding_model", "old"), ("embedding_dim", "2")])
        conn.execute("INSERT INTO chunks(source_type, text, embedding) VALUES ('message', 'old', ?)",
                     (np.array([0, 1], dtype=np.float32).tobytes(),))
    return path


@pytest.mark.parametrize("new_model,vector", [
    ("new-wide", [1, 0, 0]), ("new-same", [0, 1]),
])
def test_semantic_search_rebinds_model_after_generation_change(
    db_path: Path, new_model: str, vector: list[int]
) -> None:
    store = MemoryStore(db_path=db_path)
    store.search_memory("query", mode="semantic", rerank=False, expand_turns=False)
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE chunks SET embedding = ?", (np.array(vector, dtype=np.float32).tobytes(),))
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                         [("embedding_model", new_model), ("embedding_dim", str(len(vector)))])
    result = store.search_memory("query", mode="semantic", rerank=False, expand_turns=False)
    assert len(result["results"]) == 1
    assert FakeEmbedder.created == ["old", new_model]


@pytest.mark.parametrize("new_model,vector", [
    ("new-wide", [1, 0, 0]), ("new-same", [0, 1]),
])
def test_note_write_retries_when_generation_changes_during_embedding(
    db_path: Path, new_model: str, vector: list[int]
) -> None:
    store = MemoryStore(db_path=db_path)
    def rebuild() -> None:
        FakeEmbedder.on_passages = None
        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE chunks SET embedding = ?",
                         (np.array(vector, dtype=np.float32).tobytes(),))
            conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                             [("embedding_model", new_model), ("embedding_dim", str(len(vector)))])
    FakeEmbedder.on_passages = rebuild
    note = store.add_memory_note("title", "content")
    with sqlite3.connect(db_path) as conn:
        blob = conn.execute("SELECT embedding FROM chunks WHERE source_type = 'memory_note'").fetchone()[0]
    assert len(blob) == len(vector) * 4
    assert FakeEmbedder.created == ["old", new_model]
    assert note["chunks_indexed"] == 1


def test_note_write_retries_when_built_at_changes_during_embedding(db_path: Path) -> None:
    store = MemoryStore(db_path=db_path)
    attempts = 0

    def rebuild_same_model() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('built_at', '2099-01-01T00:00:00Z')"
                )
                conn.commit()

    FakeEmbedder.on_passages = rebuild_same_model
    note = store.add_memory_note("title", "content")
    assert attempts == 2
    assert note["chunks_indexed"] == 1


def test_legacy_migration_reads_model_from_final_snapshot(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            DROP TRIGGER chunks_vector_insert;
            DROP TRIGGER chunks_vector_delete;
            DROP TRIGGER chunks_vector_update;
            DROP TRIGGER chunks_vector_filter_update;
            DELETE FROM meta WHERE key IN ('vector_generation', 'vector_filter_generation');
        """)
    original = MemoryStore._vector_generations
    calls = 0

    def generations(conn: sqlite3.Connection) -> tuple[str, str] | None:
        nonlocal calls
        calls += 1
        if calls == 2:
            with sqlite3.connect(db_path) as writer:
                writer.execute("UPDATE chunks SET embedding = ?",
                               (np.array([1, 0, 0], dtype=np.float32).tobytes(),))
                writer.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                                   [("embedding_model", "new-wide"), ("embedding_dim", "3")])
        return original(conn)

    monkeypatch.setattr(MemoryStore, "_vector_generations", staticmethod(generations))
    cache = MemoryStore(db_path=db_path)._ensure_vector_cache()
    assert cache.model_name == "new-wide"
    assert cache.embedding_dim == 3
    assert cache.matrix.shape == (1, 3)


def test_concurrent_model_requests_return_their_own_engine(db_path: Path) -> None:
    start_other = threading.Event()
    other_done = threading.Event()
    main_thread = threading.current_thread()

    class InterleavingStore(MemoryStore):
        reads = 0

        def __getattribute__(self, name: str):
            if name == "_embedder" and threading.current_thread() is main_thread:
                reads = object.__getattribute__(self, "reads") + 1
                object.__setattr__(self, "reads", reads)
                if reads == 2:
                    start_other.set()
                    assert other_done.wait(2)
            return super().__getattribute__(name)

    store = InterleavingStore(db_path=db_path)
    result: list[FakeEmbedder] = []

    def select_other() -> None:
        assert start_other.wait(2)
        result.append(store._get_embedder("new-wide"))
        other_done.set()

    worker = threading.Thread(target=select_other)
    worker.start()
    selected = store._get_embedder("old")
    start_other.set()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert selected.model_name == "old"
    assert result[0].model_name == "new-wide"
