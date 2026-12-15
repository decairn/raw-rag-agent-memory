"""Regression tests for model and vector generation consistency during live rebuilds."""

import sqlite3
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
