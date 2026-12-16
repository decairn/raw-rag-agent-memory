"""Concurrency regression tests for lazy model loading, reranker inference, and vector cache reloads."""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from embeddings import RerankEngine
from ingest import build_database
from search import MemoryStore


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [("embedding_model", "m"), ("embedding_dim", "2")],
        )
        conn.execute(
            "INSERT INTO chunks(source_type, text, embedding) VALUES ('message', 'hello', ?)",
            (np.array([1.0, 0.0], dtype=np.float32).tobytes(),),
        )
    return db_path


def _install_fake_fastembed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    embed_cls=None,
    rerank_cls=None,
) -> None:
    fastembed_mod = types.ModuleType("fastembed")
    rerank_pkg = types.ModuleType("fastembed.rerank")
    cross_mod = types.ModuleType("fastembed.rerank.cross_encoder")

    if embed_cls is not None:
        fastembed_mod.TextEmbedding = embed_cls
    if rerank_cls is not None:
        cross_mod.TextCrossEncoder = rerank_cls

    rerank_pkg.cross_encoder = cross_mod
    fastembed_mod.rerank = rerank_pkg

    monkeypatch.setitem(sys.modules, "fastembed", fastembed_mod)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", rerank_pkg)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", cross_mod)


def _run_in_threads(targets: list) -> list:
    results: list = [None] * len(targets)
    errors: list[BaseException] = []

    def worker(idx: int, fn) -> None:
        try:
            results[idx] = fn()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i, fn)) for i, fn in enumerate(targets)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive(), "Worker thread timed out"
    if errors:
        raise errors[0]
    return results


def test_concurrent_reranker_loads_cross_encoder_once(
    seeded_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    count_lock = threading.Lock()
    init_count = 0

    class StubCrossEncoder:
        def __init__(self, **kwargs) -> None:
            nonlocal init_count
            with count_lock:
                init_count += 1
            time.sleep(0.08)

        def rerank(self, query: str, passages: list[str], batch_size: int = 8):
            for idx, _ in enumerate(passages):
                yield float(idx + 1)

    _install_fake_fastembed(monkeypatch, rerank_cls=StubCrossEncoder)
    store = MemoryStore(db_path=seeded_db, model_cache_dir=tmp_path / "models")
    barrier = threading.Barrier(2)

    def call() -> list[float]:
        barrier.wait(timeout=5)
        return store._get_reranker().rerank("q", ["a", "b"])

    outputs = _run_in_threads([call, call])
    assert init_count == 1
    assert outputs == [[1.0, 2.0], [1.0, 2.0]]


def test_concurrent_embedder_loads_text_embedding_once(
    seeded_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    count_lock = threading.Lock()
    init_count = 0

    class StubTextEmbedding:
        def __init__(self, **kwargs) -> None:
            nonlocal init_count
            with count_lock:
                init_count += 1
            time.sleep(0.08)

        def embed(self, texts: list[str], batch_size: int = 64):
            for _ in texts:
                yield np.array([3.0, 4.0], dtype=np.float32)

    _install_fake_fastembed(monkeypatch, embed_cls=StubTextEmbedding)
    store = MemoryStore(db_path=seeded_db, model_cache_dir=tmp_path / "models")
    barrier = threading.Barrier(2)

    def call() -> np.ndarray:
        barrier.wait(timeout=5)
        return store._get_embedder("m").embed_query("q")

    outputs = _run_in_threads([call, call])
    assert init_count == 1
    for vec in outputs:
        assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32))


def test_concurrent_cold_vector_cache_loads_once_and_shares_instance(
    seeded_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(db_path=seeded_db, model_cache_dir=tmp_path / "models")
    count_lock = threading.Lock()
    vstack_calls = 0
    blob_scan_calls = 0

    real_vstack = np.vstack

    def tracked_vstack(tup):
        nonlocal vstack_calls
        with count_lock:
            vstack_calls += 1
        time.sleep(0.08)
        return real_vstack(tup)

    real_connect = store._connect

    def tracked_connect() -> sqlite3.Connection:
        conn = real_connect()

        def trace(sql: str) -> None:
            nonlocal blob_scan_calls
            if "FROM chunks" in sql and "embedding" in sql and "SELECT" in sql and "ORDER BY id" in sql:
                with count_lock:
                    blob_scan_calls += 1

        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr("search.np.vstack", tracked_vstack)
    monkeypatch.setattr(store, "_connect", tracked_connect)

    barrier = threading.Barrier(2)

    def call():
        barrier.wait(timeout=5)
        return store._ensure_vector_cache()

    caches = _run_in_threads([call, call])
    assert blob_scan_calls == 1
    assert vstack_calls == 1
    assert caches[0] is caches[1]


def test_concurrent_rerank_calls_do_not_overlap_model_inference(tmp_path: Path) -> None:
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    class TrackingCrossEncoder:
        def rerank(self, query: str, passages: list[str], batch_size: int = 8):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                for idx, _ in enumerate(passages):
                    time.sleep(0.04)
                    yield float(idx)
            finally:
                with state_lock:
                    active -= 1

    engine = RerankEngine(model_name="rerank-test", cache_dir=tmp_path / "models")
    engine._model = TrackingCrossEncoder()
    barrier = threading.Barrier(2)

    def call() -> list[float]:
        barrier.wait(timeout=5)
        return engine.rerank("q", ["a", "b"])

    outputs = _run_in_threads([call, call])
    assert max_active == 1
    assert outputs == [[0.0, 1.0], [0.0, 1.0]]
