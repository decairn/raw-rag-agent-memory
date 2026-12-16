"""Regression tests for incremental vector cache appends and columnar filter metadata (#25)."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ingest import build_database
from search import MemoryStore


def _unit(x: float, y: float, z: float) -> np.ndarray:
    vec = np.array([x, y, z], dtype=np.float32)
    return vec / np.linalg.norm(vec)


class _StaticEmbedder:
    def __init__(self, query_vec: np.ndarray, passage_vec: np.ndarray | None = None) -> None:
        self._query_vec = query_vec.astype(np.float32)
        self._passage_vec = (passage_vec if passage_vec is not None else query_vec).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._query_vec

    def embed_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return np.tile(self._passage_vec, (len(texts), 1))


class _TrackingCursor:
    def __init__(self, cursor: sqlite3.Cursor, sql: str, log: list[dict[str, object]]) -> None:
        self._cursor = cursor
        self._sql = sql
        self._log = log

    def fetchall(self):
        rows = self._cursor.fetchall()
        self._log.append({"sql": self._sql, "rows": len(rows)})
        return rows

    def __iter__(self):
        rows = self._cursor.fetchall()
        self._log.append({"sql": self._sql, "rows": len(rows)})
        return iter(rows)

    def __getattr__(self, name: str):
        return getattr(self._cursor, name)


class _TrackingConnection:
    def __init__(self, conn: sqlite3.Connection, log: list[dict[str, object]]) -> None:
        self._conn = conn
        self._log = log

    def execute(self, sql: str, parameters=()):
        cur = self._conn.execute(sql, parameters)
        return _TrackingCursor(cur, sql, self._log)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


def _init_db(tmp_path: Path, dim: int = 3) -> Path:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [("embedding_model", "test-model"), ("embedding_dim", str(dim))],
        )
    return db_path


def test_append_only_insert_loads_only_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _init_db(tmp_path, dim=3)
    with sqlite3.connect(db_path) as conn:
        for i in range(10):
            vec = _unit(float(i + 1), 1.0, 0.5)
            conn.execute(
                """
                INSERT INTO chunks(source_type, conversation_uuid, created_at, text, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("message", f"conv-{i % 3}", f"2026-06-{i + 1:02d}T10:00:00Z", f"chunk {i}", vec.tobytes()),
            )
        conn.commit()

    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(
        store,
        "_get_embedder",
        lambda model_name=None: _StaticEmbedder(_unit(1.0, 0.0, 0.0), _unit(0.0, 1.0, 0.0)),
    )

    old_cache = store._ensure_vector_cache()
    assert len(old_cache.ids) == 10
    assert old_cache.matrix.shape == (10, 3)

    # Snapshot old cache state to assert full immutability after incremental appends.
    old_ids_copy = old_cache.ids.copy()
    old_matrix_copy = old_cache.matrix.copy()
    old_id_to_row_copy = dict(old_cache.id_to_row)
    old_source_codes_copy = old_cache.source_codes.copy()
    old_source_vocab_copy = dict(old_cache.source_vocab)
    old_conv_codes_copy = old_cache.conv_codes.copy()
    old_conv_vocab_copy = dict(old_cache.conv_vocab)
    old_created_copy = old_cache.created_at.copy()

    # Append 2 new chunks: one direct INSERT and one add_memory_note.
    extra_vec = _unit(0.0, 0.0, 1.0)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chunks(source_type, conversation_uuid, created_at, text, embedding)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("attachment", "conv-new", "2026-06-20T12:00:00Z", "chunk 10", extra_vec.tobytes()),
        )
        conn.commit()
    store.add_memory_note("Incremental note", "chunk 11 body")

    query_log: list[dict[str, object]] = []
    real_connect = store._connect

    def tracked_connect():
        return _TrackingConnection(real_connect(), query_log)

    monkeypatch.setattr(store, "_connect", tracked_connect)

    new_cache = store._ensure_vector_cache()
    chunk_queries = [entry for entry in query_log if "FROM chunks" in str(entry["sql"])]
    assert len(chunk_queries) == 1
    assert "id > ?" in str(chunk_queries[0]["sql"])
    assert chunk_queries[0]["rows"] == 2

    assert len(new_cache.ids) == 12
    assert new_cache.matrix.shape == (12, 3)
    assert new_cache.matrix is not old_cache.matrix
    np.testing.assert_allclose(new_cache.matrix[:10], old_matrix_copy)
    np.testing.assert_allclose(new_cache.matrix[10], extra_vec)
    np.testing.assert_allclose(new_cache.matrix[11], _unit(0.0, 1.0, 0.0))

    # Old cache arrays and dictionaries must remain untouched.
    np.testing.assert_array_equal(old_cache.ids, old_ids_copy)
    np.testing.assert_array_equal(old_cache.matrix, old_matrix_copy)
    assert old_cache.id_to_row == old_id_to_row_copy
    np.testing.assert_array_equal(old_cache.source_codes, old_source_codes_copy)
    assert old_cache.source_vocab == old_source_vocab_copy
    np.testing.assert_array_equal(old_cache.conv_codes, old_conv_codes_copy)
    assert old_cache.conv_vocab == old_conv_vocab_copy
    np.testing.assert_array_equal(old_cache.created_at, old_created_copy)

    # A second small append should reuse amortized tail capacity without copying old rows.
    query_log.clear()
    tail_vec = _unit(0.5, 0.5, 0.5)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chunks(source_type, conversation_uuid, created_at, text, embedding)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("message", "conv-new", "2026-06-21T12:00:00Z", "chunk 12", tail_vec.tobytes()),
        )
        conn.commit()

    new_cache_2 = store._ensure_vector_cache()
    chunk_queries_2 = [entry for entry in query_log if "FROM chunks" in str(entry["sql"])]
    assert len(chunk_queries_2) == 1
    assert "id > ?" in str(chunk_queries_2[0]["sql"])
    assert chunk_queries_2[0]["rows"] == 1
    assert len(new_cache_2.ids) == 13
    assert new_cache_2.matrix is not new_cache.matrix
    assert new_cache_2.matrix.base is new_cache.matrix.base
    assert len(new_cache.matrix) == 12
    np.testing.assert_allclose(new_cache_2.matrix[12], tail_vec)


def test_delete_update_and_out_of_order_insert_trigger_full_reload(tmp_path: Path) -> None:
    db_path = _init_db(tmp_path, dim=3)
    v10 = _unit(1.0, 0.0, 0.0)
    v20 = _unit(0.0, 1.0, 0.0)
    v30 = _unit(0.0, 0.0, 1.0)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (?, 'message', 'c1', '2026-06-01T00:00:00Z', ?, ?)
            """,
            [(10, "ten", v10.tobytes()), (20, "twenty", v20.tobytes()), (30, "thirty", v30.tobytes())],
        )
        conn.commit()

    store = MemoryStore(db_path=db_path)
    cache0 = store._ensure_vector_cache()
    assert cache0.generations is not None and len(cache0.generations) == 3
    assert list(cache0.ids) == [10, 20, 30]

    # Out-of-order insert (id=15 < max id=30) must bump vector_rewrite_generation.
    v15 = _unit(1.0, 1.0, 0.0)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (15, 'message', 'c1', '2026-06-02T00:00:00Z', 'fifteen', ?)
            """,
            (v15.tobytes(),),
        )
        conn.commit()
    cache1 = store._ensure_vector_cache()
    assert cache1.generations is not None
    assert cache1.generations[2] != cache0.generations[2]
    assert list(cache1.ids) == [10, 15, 20, 30]
    np.testing.assert_allclose(cache1.matrix[1], v15)

    # UPDATE embedding must bump vector_rewrite_generation and refresh vector.
    v20_new = _unit(0.0, 1.0, 1.0)
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE chunks SET embedding = ? WHERE id = 20", (v20_new.tobytes(),))
        conn.commit()
    cache2 = store._ensure_vector_cache()
    assert cache2.generations is not None
    assert cache2.generations[2] != cache1.generations[2]
    assert list(cache2.ids) == [10, 15, 20, 30]
    np.testing.assert_allclose(cache2.matrix[2], v20_new)

    # DELETE must bump vector_rewrite_generation and remove row.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE id = 15")
        conn.commit()
    cache3 = store._ensure_vector_cache()
    assert cache3.generations is not None
    assert cache3.generations[2] != cache2.generations[2]
    assert list(cache3.ids) == [10, 20, 30]
    assert cache3.matrix.shape == (3, 3)
    np.testing.assert_allclose(cache3.matrix[1], v20_new)


def test_pre_issue25_db_migrates_triggers_and_handles_deletes(tmp_path: Path) -> None:
    db_path = _init_db(tmp_path, dim=2)
    with sqlite3.connect(db_path) as conn:
        # Downgrade to exact pre-#25 schema: only 2 generation keys and old trigger definitions.
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS chunks_vector_insert;
            DROP TRIGGER IF EXISTS chunks_vector_delete;
            DROP TRIGGER IF EXISTS chunks_vector_update;
            DROP TRIGGER IF EXISTS chunks_vector_filter_update;
            DELETE FROM meta WHERE key = 'vector_rewrite_generation';

            CREATE TRIGGER chunks_vector_insert AFTER INSERT ON chunks
            WHEN new.embedding IS NOT NULL BEGIN
                UPDATE meta SET value = hex(randomblob(16)) WHERE key = 'vector_generation';
            END;

            CREATE TRIGGER chunks_vector_delete AFTER DELETE ON chunks
            WHEN old.embedding IS NOT NULL BEGIN
                UPDATE meta SET value = hex(randomblob(16)) WHERE key = 'vector_generation';
            END;

            CREATE TRIGGER chunks_vector_update AFTER UPDATE ON chunks
            WHEN old.embedding IS NOT new.embedding OR (old.id != new.id AND new.embedding IS NOT NULL) BEGIN
                UPDATE meta SET value = hex(randomblob(16)) WHERE key = 'vector_generation';
            END;

            CREATE TRIGGER chunks_vector_filter_update
            AFTER UPDATE OF source_type, conversation_uuid, created_at ON chunks
            WHEN new.embedding IS NOT NULL AND (
                old.source_type != new.source_type OR old.conversation_uuid != new.conversation_uuid
                OR old.created_at != new.created_at
            ) BEGIN
                UPDATE meta SET value = hex(randomblob(16)) WHERE key = 'vector_filter_generation';
            END;
            """
        )
        conn.executemany(
            "INSERT INTO chunks(source_type, text, embedding) VALUES ('message', ?, ?)",
            [
                ("a", np.array([1.0, 0.0], dtype=np.float32).tobytes()),
                ("b", np.array([0.0, 1.0], dtype=np.float32).tobytes()),
                ("c", np.array([1.0, 0.0], dtype=np.float32).tobytes()),
            ],
        )
        conn.commit()

    store = MemoryStore(db_path=db_path)
    cache0 = store._ensure_vector_cache()
    assert cache0.generations is not None and len(cache0.generations) == 3
    assert len(cache0.ids) == 3

    with sqlite3.connect(db_path) as conn:
        delete_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'chunks_vector_delete'"
        ).fetchone()[0]
        assert "vector_rewrite_generation" in delete_sql

        deleted_id = int(cache0.ids[1])
        conn.execute("DELETE FROM chunks WHERE id = ?", (deleted_id,))
        conn.commit()

    cache1 = store._ensure_vector_cache()
    assert cache1.generations is not None
    assert cache1.generations[2] != cache0.generations[2]
    assert deleted_id not in set(cache1.ids.tolist())
    assert len(cache1.ids) == 2


def test_columnar_filters_match_exact_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _init_db(tmp_path, dim=3)
    q_vec = _unit(1.0, 0.0, 0.0)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO conversations(uuid, short_id, name) VALUES (?, ?, ?)",
            [
                ("conv-a", "conva", "Conv A"),
                ("conv-b", "convb", "Conv B"),
                ("conv-empty", "conve", "Conv Empty"),
            ],
        )
        conn.executemany(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (1, "message", "conv-a", "", "empty date chunk", q_vec.tobytes()),
                (2, "attachment", "conv-a", "2026-06-15T12:00:00Z", "attachment chunk", q_vec.tobytes()),
                (3, "message", "conv-b", "2026-06-10T08:00:00Z", "older chunk", q_vec.tobytes()),
                (
                    4,
                    "memory_note",
                    "conv-b",
                    "2026-06-20T12:00:00.1234567890123456789Z",
                    "long timestamp chunk",
                    q_vec.tobytes(),
                ),
            ],
        )
        conn.commit()

    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(store, "_get_embedder", lambda model_name=None: _StaticEmbedder(q_vec))

    def search_ids(**kwargs) -> set[int]:
        res = store.search_memory(
            "query", mode="semantic", rerank=False, expand_turns=False, diverse=False, **kwargs
        )
        return {hit["chunk_id"] for hit in res["results"]}

    # Empty created_at == '' passes both date_from and date_to.
    assert search_ids(date_from="2026-06-15", date_to="2026-06-15") == {1, 2}
    # Unknown source_type returns [].
    assert search_ids(source_types=["unknown_source"]) == set()
    # Attachment-only source_types combined with include_attachments=False yields [].
    assert search_ids(source_types=["attachment"], include_attachments=False) == set()
    # include_attachments=False excludes attachment rows.
    assert search_ids(include_attachments=False) == {1, 3, 4}
    # conversation_id filters strictly.
    assert search_ids(conversation_id="conv-a") == {1, 2}
    assert search_ids(conversation_id="conv-empty") == set()
    # >32-char created_at comparison matches exact string semantics.
    assert search_ids(date_from="2026-06-20T12:00:00.1234567890123456789Z") == {1, 4}

    # Verify incremental append widens created_at S{w} cleanly when a longer timestamp arrives.
    widen_dir = tmp_path / "widen"
    widen_dir.mkdir(exist_ok=True)
    db_path_widen = _init_db(widen_dir, dim=3)
    with sqlite3.connect(db_path_widen) as conn:
        conn.execute(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (1, 'message', 'c1', '2026-06-01T00:00:00Z', 'short date', ?)
            """,
            (q_vec.tobytes(),),
        )
        conn.commit()
    widen_store = MemoryStore(db_path=db_path_widen)
    monkeypatch.setattr(widen_store, "_get_embedder", lambda model_name=None: _StaticEmbedder(q_vec))
    before = widen_store._ensure_vector_cache()
    assert before.created_at.dtype.itemsize == 32

    long_ts = "2026-06-25T12:00:00.12345678901234567890123456789Z"
    assert len(long_ts) > 32
    with sqlite3.connect(db_path_widen) as conn:
        conn.execute(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (2, 'message', 'c1', ?, 'very long date', ?)
            """,
            (long_ts, q_vec.tobytes()),
        )
        conn.commit()
    after = widen_store._ensure_vector_cache()
    assert after.created_at.dtype.itemsize == len(long_ts.encode("utf-8"))
    assert before.created_at.dtype.itemsize == 32
    res = widen_store.search_memory(
        "query", mode="semantic", date_from=long_ts, rerank=False, expand_turns=False, diverse=False
    )
    assert [hit["chunk_id"] for hit in res["results"]] == [2]


def test_narrow_conversation_filter_pre_slices_before_matmul(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _init_db(tmp_path, dim=4)
    rng = np.random.default_rng(42)
    q_vec = rng.normal(size=4).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec)

    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO conversations(uuid, short_id, name) VALUES (?, ?, ?)",
            [
                ("conv-narrow", "narrow", "Narrow"),
                ("conv-wide", "wide", "Wide"),
                ("conv-none", "none", "None"),
            ],
        )
        rows = []
        for i in range(200):
            conv = "conv-narrow" if i < 5 else "conv-wide"
            vec = rng.normal(size=4).astype(np.float32)
            vec /= np.linalg.norm(vec)
            rows.append((i + 1, "message", conv, "2026-06-15T00:00:00Z", f"chunk {i}", vec.tobytes()))
        conn.executemany(
            """
            INSERT INTO chunks(id, source_type, conversation_uuid, created_at, text, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(store, "_get_embedder", lambda model_name=None: _StaticEmbedder(q_vec))
    warm = store._ensure_vector_cache()
    raw_matrix = warm.matrix.copy()

    matmul_rows: list[int] = []

    class TrackingMatrix(np.ndarray):
        def __matmul__(self, other):
            matmul_rows.append(self.shape[0])
            return np.asarray(self) @ other

    tracked_cache = replace(warm, matrix=raw_matrix.view(TrackingMatrix))
    monkeypatch.setattr(store, "_ensure_vector_cache", lambda: tracked_cache)

    # Narrow filter (5 of 200 rows; 5 * 8 < 200) must pre-slice before matmul.
    narrow_res = store.search_memory(
        "query",
        mode="semantic",
        conversation_id="conv-narrow",
        top_k=5,
        rerank=False,
        expand_turns=False,
        diverse=False,
    )
    assert matmul_rows == [5]
    expected_narrow = raw_matrix[:5] @ q_vec
    returned_narrow = {hit["chunk_id"]: hit["semantic_cosine"] for hit in narrow_res["results"]}
    assert set(returned_narrow) == {1, 2, 3, 4, 5}
    for idx in range(5):
        assert returned_narrow[idx + 1] == pytest.approx(round(float(expected_narrow[idx]), 4))

    # Wide filter (195 of 200 rows; 195 * 8 >= 200) multiplies full matrix then slices, matching exact scores.
    matmul_rows.clear()
    wide_res = store.search_memory(
        "query",
        mode="semantic",
        conversation_id="conv-wide",
        top_k=10,
        rerank=False,
        expand_turns=False,
        diverse=False,
    )
    assert matmul_rows == [200]
    expected_full = raw_matrix @ q_vec
    for hit in wide_res["results"]:
        cid = hit["chunk_id"]
        assert cid >= 6
        assert hit["semantic_cosine"] == pytest.approx(round(float(expected_full[cid - 1]), 4))

    # Zero-match filter skips matmul completely.
    matmul_rows.clear()
    empty_res = store.search_memory(
        "query",
        mode="semantic",
        conversation_id="conv-none",
        top_k=5,
        rerank=False,
        expand_turns=False,
        diverse=False,
    )
    assert empty_res["results"] == []
    assert matmul_rows == []
