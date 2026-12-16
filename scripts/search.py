"""SQLite + FTS5 + local ONNX vector hybrid search, Cross-Encoder reranking, residual diversity, and conversation retrieval."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from runtime_env import configure_blas_threads

configure_blas_threads()

import numpy as np

from config import (
    DB_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_RERANK_MODEL,
    MODEL_CACHE_DIR,
)
from embeddings import EmbeddingEngine, RerankEngine
from ingest import VECTOR_CACHE_SCHEMA_SQL
from text_utils import build_fts_query, chunk_text, tokenize_for_fts


@dataclass(frozen=True)
class VectorCache:
    generations: tuple[str, str, str] | None
    model_name: str
    embedding_dim: int
    ids: np.ndarray
    matrix: np.ndarray
    id_to_row: dict[int, int]
    source_codes: np.ndarray
    source_vocab: dict[str, int]
    conv_codes: np.ndarray
    conv_vocab: dict[str, int]
    created_at: np.ndarray
    _matrix_buf: np.ndarray | None = None


def _build_columnar_metadata(
    rows: list[sqlite3.Row],
    source_vocab: dict[str, int] | None = None,
    conv_vocab: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, int], np.ndarray, dict[str, int], np.ndarray]:
    src_vocab = dict(source_vocab) if source_vocab is not None else {}
    c_vocab = dict(conv_vocab) if conv_vocab is not None else {}
    n = len(rows)
    if n == 0:
        return (
            np.empty(0, dtype=np.int16),
            src_vocab,
            np.empty(0, dtype=np.int32),
            c_vocab,
            np.empty(0, dtype="S32"),
        )

    source_codes = np.empty(n, dtype=np.int16)
    conv_codes = np.empty(n, dtype=np.int32)
    created_bytes: list[bytes] = []
    max_created_len = 32
    for idx, row in enumerate(rows):
        src = row["source_type"] or ""
        s_code = src_vocab.get(src)
        if s_code is None:
            s_code = len(src_vocab)
            src_vocab[src] = s_code
        source_codes[idx] = s_code

        conv = row["conversation_uuid"] or ""
        c_code = c_vocab.get(conv)
        if c_code is None:
            c_code = len(c_vocab)
            c_vocab[conv] = c_code
        conv_codes[idx] = c_code

        created_b = (row["created_at"] or "").encode("utf-8")
        if len(created_b) > max_created_len:
            max_created_len = len(created_b)
        created_bytes.append(created_b)

    created_at = np.array(created_bytes, dtype=f"S{max_created_len}")
    return source_codes, src_vocab, conv_codes, c_vocab, created_at


def _append_columnar_metadata(
    cache: VectorCache,
    new_rows: list[sqlite3.Row],
) -> tuple[np.ndarray, dict[str, int], np.ndarray, dict[str, int], np.ndarray]:
    new_src_codes, src_vocab, new_conv_codes, conv_vocab, new_created = _build_columnar_metadata(
        new_rows,
        source_vocab=cache.source_vocab,
        conv_vocab=cache.conv_vocab,
    )
    source_codes = np.concatenate([cache.source_codes, new_src_codes])
    conv_codes = np.concatenate([cache.conv_codes, new_conv_codes])
    target_width = max(cache.created_at.dtype.itemsize, new_created.dtype.itemsize, 32)
    target_dtype = f"S{target_width}"
    old_created = (
        cache.created_at
        if cache.created_at.dtype.itemsize == target_width
        else cache.created_at.astype(target_dtype)
    )
    appended_created = (
        new_created
        if new_created.dtype.itemsize == target_width
        else new_created.astype(target_dtype)
    )
    created_at = np.concatenate([old_created, appended_created])
    return source_codes, src_vocab, conv_codes, conv_vocab, created_at


class MemoryStore:
    """Single-process local memory store with WAL-aware lazy vector matrix caching."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        model_cache_dir: Path = MODEL_CACHE_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.model_cache_dir = Path(model_cache_dir)
        self._embedder_binding: tuple[str, EmbeddingEngine] | None = None
        self._reranker: RerankEngine | None = None
        self._vector_cache: VectorCache | None = None
        self._embedder_lock = threading.Lock()
        self._reranker_lock = threading.Lock()
        self._vector_cache_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Memory database not found at {self.db_path}. Run ingest.py first."
            )
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def get_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def _get_embedder(self, model_name: str | None = None) -> EmbeddingEngine:
        model_name = model_name or self.get_meta().get("embedding_model") or DEFAULT_EMBED_MODEL
        binding = self._embedder_binding
        if binding is not None and binding[0] == model_name:
            return binding[1]
        with self._embedder_lock:
            binding = self._embedder_binding
            if binding is not None and binding[0] == model_name:
                return binding[1]
            engine = EmbeddingEngine(model_name=model_name, cache_dir=self.model_cache_dir)
            self._embedder_binding = (model_name, engine)
            return engine

    def _get_reranker(self) -> RerankEngine:
        reranker = self._reranker
        if reranker is None:
            with self._reranker_lock:
                reranker = self._reranker
                if reranker is None:
                    reranker = RerankEngine(
                        model_name=DEFAULT_RERANK_MODEL, cache_dir=self.model_cache_dir
                    )
                    self._reranker = reranker
        return reranker

    @staticmethod
    def _vector_generations(conn: sqlite3.Connection) -> tuple[str, str, str] | None:
        generations = dict(conn.execute(
            "SELECT key, value FROM meta WHERE key IN "
            "('vector_generation', 'vector_filter_generation', 'vector_rewrite_generation')"
        ))
        if len(generations) == 3:
            return (
                generations["vector_generation"],
                generations["vector_filter_generation"],
                generations["vector_rewrite_generation"],
            )
        return None

    def _ensure_vector_cache(self) -> VectorCache:
        with self._vector_cache_lock:
            cache = self._vector_cache
            with closing(self._connect()) as conn:
                # Read the generation and any changed rows from the same WAL snapshot.
                conn.execute("BEGIN")
                generations = self._vector_generations(conn)
                if generations is None:
                    conn.rollback()
                    try:
                        conn.executescript("BEGIN IMMEDIATE;\n" + VECTOR_CACHE_SCHEMA_SQL + "COMMIT;")
                    except sqlite3.OperationalError as exc:
                        if (exc.sqlite_errorcode & 0xff) != sqlite3.SQLITE_READONLY:
                            raise
                        # A legacy read-only database can still be searched without caching.
                        conn.rollback()
                    conn.execute("BEGIN")
                    generations = self._vector_generations(conn)
                meta = dict(conn.execute(
                    "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_dim')"
                ))
                model_name = meta.get("embedding_model") or DEFAULT_EMBED_MODEL
                embedding_dim = int(meta.get("embedding_dim") or "0")

                if (
                    cache is not None
                    and generations is not None
                    and cache.generations == generations
                    and cache.model_name == model_name
                    and cache.embedding_dim == embedding_dim
                ):
                    return cache

                if (
                    cache is not None
                    and cache.generations is not None
                    and generations is not None
                    and cache.generations[0] == generations[0]
                    and cache.generations[2] == generations[2]
                    and cache.model_name == model_name
                    and cache.embedding_dim == embedding_dim
                ):
                    metadata_rows = conn.execute(
                        """
                        SELECT id, source_type, conversation_uuid, created_at
                        FROM chunks WHERE embedding IS NOT NULL ORDER BY id
                        """
                    ).fetchall()
                    source_codes, source_vocab, conv_codes, conv_vocab, created_at = (
                        _build_columnar_metadata(metadata_rows)
                    )
                    cache = VectorCache(
                        generations,
                        model_name,
                        embedding_dim,
                        cache.ids,
                        cache.matrix,
                        cache.id_to_row,
                        source_codes,
                        source_vocab,
                        conv_codes,
                        conv_vocab,
                        created_at,
                        cache._matrix_buf,
                    )
                    self._vector_cache = cache
                    return cache

                if (
                    cache is not None
                    and cache.generations is not None
                    and generations is not None
                    and cache.generations[2] == generations[2]
                    and cache.generations[1] == generations[1]
                    and cache.model_name == model_name
                    and cache.embedding_dim == embedding_dim
                    and len(cache.ids) > 0
                    and cache.matrix.ndim == 2
                    and cache.matrix.shape[1] > 0
                ):
                    new_rows = conn.execute(
                        """
                        SELECT id, source_type, conversation_uuid, created_at, embedding
                        FROM chunks WHERE embedding IS NOT NULL AND id > ? ORDER BY id
                        """,
                        (int(cache.ids[-1]),),
                    ).fetchall()
                    dim = cache.matrix.shape[1]
                    if new_rows:
                        new_vectors = [
                            np.frombuffer(row["embedding"], dtype=np.float32) for row in new_rows
                        ]
                        if all(vec.shape == (dim,) for vec in new_vectors):
                            old_n = len(cache.ids)
                            new_n = len(new_rows)
                            total_n = old_n + new_n
                            new_ids = np.array([row["id"] for row in new_rows], dtype=np.int64)
                            ids = np.concatenate([cache.ids, new_ids])

                            buf = cache._matrix_buf
                            if buf is not None and total_n <= buf.shape[0] and buf.shape[1] == dim:
                                for offset, vec in enumerate(new_vectors):
                                    buf[old_n + offset] = vec
                                matrix = buf[:total_n]
                            else:
                                new_cap = max(total_n + 64, int(total_n * 1.25))
                                buf = np.empty((new_cap, dim), dtype=np.float32)
                                buf[:old_n] = cache.matrix
                                for offset, vec in enumerate(new_vectors):
                                    buf[old_n + offset] = vec
                                matrix = buf[:total_n]

                            id_to_row = dict(cache.id_to_row)
                            for offset, cid in enumerate(new_ids):
                                id_to_row[int(cid)] = old_n + offset

                            source_codes, source_vocab, conv_codes, conv_vocab, created_at = (
                                _append_columnar_metadata(cache, new_rows)
                            )
                            cache = VectorCache(
                                generations,
                                model_name,
                                embedding_dim,
                                ids,
                                matrix,
                                id_to_row,
                                source_codes,
                                source_vocab,
                                conv_codes,
                                conv_vocab,
                                created_at,
                                buf,
                            )
                            self._vector_cache = cache
                            return cache

                metadata_rows = conn.execute(
                    """
                    SELECT id, source_type, conversation_uuid, created_at, embedding
                    FROM chunks WHERE embedding IS NOT NULL ORDER BY id
                    """
                ).fetchall()
                ids = np.array([row["id"] for row in metadata_rows], dtype=np.int64)
                vectors = [np.frombuffer(row["embedding"], dtype=np.float32) for row in metadata_rows]
                matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
                id_to_row = {int(cid): index for index, cid in enumerate(ids)}

            source_codes, source_vocab, conv_codes, conv_vocab, created_at = (
                _build_columnar_metadata(metadata_rows)
            )
            cache = VectorCache(
                generations,
                model_name,
                embedding_dim,
                ids,
                matrix,
                id_to_row,
                source_codes,
                source_vocab,
                conv_codes,
                conv_vocab,
                created_at,
                None,
            )
            self._vector_cache = cache
            return cache

    # ------------------------------------------------------------------
    # Conversation lookup & resolution
    # ------------------------------------------------------------------

    def resolve_conversation(self, identifier: str) -> dict[str, Any]:
        """Resolve a conversation by full UUID, short_id prefix, or fuzzy title match."""
        ident = identifier.strip()
        if not ident:
            raise ValueError("conversation_id cannot be empty")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE uuid = ?", (ident,)
            ).fetchone()
            if row:
                return dict(row)

            rows = conn.execute(
                "SELECT * FROM conversations WHERE uuid LIKE ? ORDER BY updated_at DESC",
                (f"{ident}%",),
            ).fetchall()
            if len(rows) == 1:
                return dict(rows[0])

            row = conn.execute(
                "SELECT * FROM conversations WHERE LOWER(name) = LOWER(?) ORDER BY updated_at DESC LIMIT 1",
                (ident,),
            ).fetchone()
            if row:
                return dict(row)

            rows = conn.execute(
                "SELECT * FROM conversations WHERE name LIKE ? ORDER BY updated_at DESC",
                (f"%{ident}%",),
            ).fetchall()
            if len(rows) == 1:
                return dict(rows[0])
            if len(rows) > 1:
                options = "; ".join(f"{r['short_id']} ({r['name']})" for r in rows[:6])
                raise ValueError(
                    f"Multiple conversations matched '{ident}': {options}. Please pass an exact short_id or uuid."
                )

        raise ValueError(f"Conversation not found for identifier: '{ident}'")

    def list_conversations(
        self,
        keyword: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort_by: str = "updated_at",
        limit: int = 30,
        offset: int = 0,
    ) -> dict[str, Any]:
        allowed_sorts = {
            "updated_at": "updated_at DESC",
            "created_at": "created_at DESC",
            "message_count": "message_count DESC",
            "total_text_chars": "total_text_chars DESC",
        }
        order_sql = allowed_sorts.get(sort_by, "updated_at DESC")
        limit = max(1, min(limit, 100))
        offset = max(0, offset)

        clauses: list[str] = []
        params: list[Any] = []

        if date_from:
            clauses.append("updated_at >= ?")
            params.append(date_from)
        if date_to:
            end_val = f"{date_to}T23:59:59Z" if len(date_to) == 10 else date_to
            clauses.append("created_at <= ?")
            params.append(end_val)

        with self._connect() as conn:
            if keyword and keyword.strip():
                kw = keyword.strip()
                fts_q = build_fts_query(kw)
                matched_uuids: set[str] = set()
                title_rows = conn.execute(
                    "SELECT uuid FROM conversations WHERE name LIKE ? OR summary LIKE ?",
                    (f"%{kw}%", f"%{kw}%"),
                ).fetchall()
                matched_uuids.update(r["uuid"] for r in title_rows)

                if fts_q:
                    try:
                        fts_rows = conn.execute(
                            """
                            SELECT DISTINCT c.conversation_uuid
                            FROM chunks_fts f
                            JOIN chunks c ON c.id = f.rowid
                            WHERE chunks_fts MATCH ? AND c.conversation_uuid != ''
                            LIMIT 200
                            """,
                            (fts_q,),
                        ).fetchall()
                        matched_uuids.update(r["conversation_uuid"] for r in fts_rows)
                    except sqlite3.OperationalError:
                        pass

                if not matched_uuids:
                    return {"total": 0, "conversations": []}

                placeholders = ",".join("?" for _ in matched_uuids)
                clauses.append(f"uuid IN ({placeholders})")
                params.extend(sorted(matched_uuids))

            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            total = conn.execute(
                f"SELECT COUNT(*) FROM conversations {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM conversations {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()

        return {
            "total": int(total),
            "offset": offset,
            "limit": limit,
            "conversations": [dict(r) for r in rows],
        }

    # ------------------------------------------------------------------
    # Raw-RAG Hybrid Search + Cross-Encoder Rerank + Residual Diversity
    # ------------------------------------------------------------------

    def search_memory(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 12,
        conversation_id: str | None = None,
        source_types: list[str] | None = None,
        include_attachments: bool = True,
        date_from: str | None = None,
        date_to: str | None = None,
        rerank: bool = True,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        expand_turns: bool = True,
        sort_output: str = "chronological",
        diverse: bool = True,
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty")

        top_k = max(1, min(top_k, 30))
        rerank_candidates = max(top_k, min(rerank_candidates, 128))
        mode = mode.lower().strip()
        if mode not in ("hybrid", "semantic", "keyword"):
            mode = "hybrid"
        sort_output = sort_output.lower().strip()
        if sort_output not in ("chronological", "relevance"):
            sort_output = "chronological"

        conv_uuid_filter: str | None = None
        if conversation_id and conversation_id.strip():
            conv_uuid_filter = self.resolve_conversation(conversation_id)["uuid"]

        allowed_sources: set[str] | None = None
        if source_types:
            allowed_sources = {s.strip() for s in source_types if s.strip()}
        if not include_attachments:
            if allowed_sources is None:
                allowed_sources = {
                    "message",
                    "extracted_artifact",
                    "claude_memory",
                    "memory_note",
                }
            else:
                allowed_sources.discard("attachment")

        date_to_end = (
            f"{date_to}T23:59:59Z" if date_to and len(date_to) == 10 else date_to
        )

        candidate_k = max(80, rerank_candidates * 2, top_k * 8)

        # 1. Keyword FTS5 leg
        kw_ranks: dict[int, int] = {}
        kw_scores: dict[int, float] = {}
        if mode in ("hybrid", "keyword"):
            fts_q = build_fts_query(query)
            if fts_q:
                scope_clauses: list[str] = []
                scope_params: list[Any] = [fts_q]
                if conv_uuid_filter:
                    scope_clauses.append("c.conversation_uuid = ?")
                    scope_params.append(conv_uuid_filter)
                if allowed_sources is not None:
                    if allowed_sources:
                        placeholders = ",".join("?" for _ in allowed_sources)
                        scope_clauses.append(f"c.source_type IN ({placeholders})")
                        scope_params.extend(sorted(allowed_sources))
                    else:
                        scope_clauses.append("0")
                if date_from:
                    scope_clauses.append("(c.created_at = '' OR c.created_at >= ?)")
                    scope_params.append(date_from)
                if date_to_end:
                    scope_clauses.append("(c.created_at = '' OR c.created_at <= ?)")
                    scope_params.append(date_to_end)
                scope_sql = "".join(f" AND {clause}" for clause in scope_clauses)
                with self._connect() as conn:
                    try:
                        rows = conn.execute(
                            f"""
                            SELECT c.id,
                                   bm25(chunks_fts, 3.0, 2.0, 1.0) AS rank_score
                            FROM chunks_fts
                            JOIN chunks c ON c.id = chunks_fts.rowid
                            WHERE chunks_fts MATCH ?{scope_sql}
                            ORDER BY rank_score
                            LIMIT ?
                            """,
                            (*scope_params, candidate_k),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []

                for rank_pos, r in enumerate(rows, start=1):
                    cid = int(r["id"])
                    kw_ranks[cid] = rank_pos
                    kw_scores[cid] = float(-r["rank_score"])

        # 2. Semantic vector leg
        sem_ranks: dict[int, int] = {}
        sem_scores: dict[int, float] = {}
        q_vec: np.ndarray | None = None
        vector_cache: VectorCache | None = None
        if mode in ("hybrid", "semantic"):
            vector_cache = self._ensure_vector_cache()
            vec_ids, vec_mat = vector_cache.ids, vector_cache.matrix
            if vec_mat.shape[0] > 0:
                is_filtered = (
                    conv_uuid_filter is not None
                    or allowed_sources is not None
                    or bool(date_from)
                    or bool(date_to_end)
                )
                if is_filtered:
                    c_code: int | None = None
                    s_codes: list[int] | None = None
                    empty_match = False
                    if conv_uuid_filter is not None:
                        c_code = vector_cache.conv_vocab.get(conv_uuid_filter)
                        if c_code is None:
                            empty_match = True
                    if not empty_match and allowed_sources is not None:
                        s_codes = [
                            vector_cache.source_vocab[s]
                            for s in allowed_sources
                            if s in vector_cache.source_vocab
                        ]
                        if not s_codes:
                            empty_match = True

                    if empty_match:
                        valid_idx = np.empty(0, dtype=np.intp)
                    else:
                        mask = np.ones(len(vec_ids), dtype=bool)
                        if c_code is not None:
                            mask &= vector_cache.conv_codes == c_code
                        if s_codes is not None:
                            if len(s_codes) == 1:
                                mask &= vector_cache.source_codes == s_codes[0]
                            else:
                                mask &= np.isin(vector_cache.source_codes, s_codes)
                        if date_from:
                            mask &= (vector_cache.created_at == b"") | (
                                vector_cache.created_at >= date_from.encode("utf-8")
                            )
                        if date_to_end:
                            mask &= (vector_cache.created_at == b"") | (
                                vector_cache.created_at <= date_to_end.encode("utf-8")
                            )
                        valid_idx = np.flatnonzero(mask)
                else:
                    valid_idx = np.arange(len(vec_ids))

                if len(valid_idx) > 0:
                    q_vec = self._get_embedder(vector_cache.model_name).embed_query(query)
                    if not is_filtered:
                        sub_sims = vec_mat @ q_vec
                    elif len(valid_idx) * 8 < len(vec_ids):
                        sub_sims = vec_mat[valid_idx] @ q_vec
                    else:
                        sub_sims = (vec_mat @ q_vec)[valid_idx]

                    k_take = min(candidate_k, len(valid_idx))
                    if k_take < len(valid_idx):
                        part = np.argpartition(sub_sims, -k_take)[-k_take:]
                        ordered = part[np.argsort(sub_sims[part])[::-1]]
                    else:
                        ordered = np.argsort(sub_sims)[::-1]

                    for rank_pos, pos in enumerate(ordered, start=1):
                        orig_i = int(valid_idx[pos])
                        cid = int(vec_ids[orig_i])
                        sem_ranks[cid] = rank_pos
                        sem_scores[cid] = float(sub_sims[pos])

        # 3. Combine Stage-1 scores (RRF for hybrid)
        all_ids = set(kw_ranks.keys()) | set(sem_ranks.keys())
        rrf_k = 60.0
        stage1_scored: list[tuple[float, int]] = []
        for cid in all_ids:
            if mode == "semantic":
                s = sem_scores.get(cid, 0.0)
            elif mode == "keyword":
                s = kw_scores.get(cid, 0.0)
            else:
                s = 0.0
                if cid in sem_ranks:
                    s += 1.2 / (rrf_k + sem_ranks[cid])
                if cid in kw_ranks:
                    s += 1.0 / (rrf_k + kw_ranks[cid])
                if cid in sem_ranks and cid in kw_ranks:
                    s *= 1.15
            stage1_scored.append((s, cid))

        stage1_scored.sort(reverse=True)
        pool_size = rerank_candidates if rerank else max(top_k * 2, top_k)
        pool_ids = [cid for _, cid in stage1_scored[:pool_size]]
        if not pool_ids:
            return {
                "query": query,
                "mode": mode,
                "reranked": False,
                "residual_diversity": False,
                "turn_expansion": expand_turns,
                "sort_output": sort_output,
                "candidates_evaluated": 0,
                "results": [],
            }

        stage1_lookup = {cid: sc for sc, cid in stage1_scored[:pool_size]}

        placeholders = ",".join("?" for _ in pool_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, source_type, source_id, conversation_uuid, conversation_name,
                       message_uuid, message_index, sender, created_at, title, text
                FROM chunks
                WHERE id IN ({placeholders})
                """,
                pool_ids,
            ).fetchall()
        row_map = {int(r["id"]): dict(r) for r in rows}
        valid_pool_ids = [cid for cid in pool_ids if cid in row_map]

        # 4. Stage-2 Cross-Encoder Reranking (arXiv:2610.30755 Raw-RAG)
        rerank_scores: dict[int, float] = {}
        rerank_applied = False
        if rerank and len(valid_pool_ids) > 1:
            try:
                passages = [row_map[cid]["text"] for cid in valid_pool_ids]
                ce_scores = self._get_reranker().rerank(query, passages, batch_size=8)
                for cid, ce_sc in zip(valid_pool_ids, ce_scores):
                    rerank_scores[cid] = float(ce_sc)
                ranked_ids = sorted(
                    valid_pool_ids, key=lambda cid: rerank_scores[cid], reverse=True
                )
                rerank_applied = True
            except Exception:
                ranked_ids = valid_pool_ids
        else:
            ranked_ids = valid_pool_ids

        # 5. Source deduplication + residual complementary selection (arXiv:2610.15642)
        dedup_ids: list[int] = []
        seen_messages: set[str] = set()
        per_doc_counts: dict[tuple[str, str], int] = {}
        for cid in ranked_ids:
            row = row_map[cid]
            st = row["source_type"]
            if expand_turns and st == "message" and row["message_uuid"]:
                if row["message_uuid"] in seen_messages:
                    continue
                seen_messages.add(row["message_uuid"])
            elif st in ("attachment", "extracted_artifact"):
                dkey = (st, row["source_id"])
                if per_doc_counts.get(dkey, 0) >= 2:
                    continue
                per_doc_counts[dkey] = per_doc_counts.get(dkey, 0) + 1
            dedup_ids.append(cid)

        diversity_applied = False
        if (
            diverse
            and len(dedup_ids) > top_k
            and q_vec is not None
            and vector_cache is not None
            and all(cid in vector_cache.id_to_row for cid in dedup_ids)
        ):
            base_scores = np.array(
                [rerank_scores[cid] if rerank_applied else stage1_lookup[cid] for cid in dedup_ids],
                dtype=np.float64,
            )
            s_min, s_max = float(base_scores.min()), float(base_scores.max())
            norm_rel = (
                (base_scores - s_min) / (s_max - s_min)
                if (s_max - s_min) > 1e-9
                else np.ones_like(base_scores)
            )
            cand_vecs = np.vstack(
                [vector_cache.matrix[vector_cache.id_to_row[cid]] for cid in dedup_ids]
            ).astype(np.float64)

            chosen_idx: list[int] = [0]
            remaining = set(range(1, len(dedup_ids)))
            basis: list[np.ndarray] = [cand_vecs[0].copy()]
            residual = q_vec.astype(np.float64) - float(np.dot(q_vec, basis[0])) * basis[0]

            while len(chosen_idx) < top_k and remaining:
                r_norm = float(np.linalg.norm(residual))
                r_hat = (residual / r_norm) if r_norm > 1e-6 else np.zeros_like(residual)
                chosen_mat = cand_vecs[chosen_idx]

                best_i = -1
                best_obj = -1e18
                for idx in remaining:
                    v = cand_vecs[idx]
                    res_gain = max(0.0, float(np.dot(r_hat, v)))
                    max_sim = float(np.max(chosen_mat @ v))
                    redundancy_pen = max(0.0, max_sim - 0.72) / 0.28
                    obj = 0.68 * float(norm_rel[idx]) + 0.22 * res_gain - 0.22 * redundancy_pen
                    if obj > best_obj:
                        best_obj = obj
                        best_i = idx

                chosen_idx.append(best_i)
                remaining.remove(best_i)

                v_new = cand_vecs[best_i].copy()
                for u in basis:
                    v_new -= float(np.dot(v_new, u)) * u
                vn = float(np.linalg.norm(v_new))
                if vn > 1e-6:
                    u_new = v_new / vn
                    basis.append(u_new)
                    residual = residual - float(np.dot(residual, u_new)) * u_new

            selected_ids = [dedup_ids[i] for i in chosen_idx]
            diversity_applied = True
        else:
            selected_ids = dedup_ids[:top_k]

        # 6. Display-time complete-turn expansion (arXiv:2610.30755 Appendix B.1)
        expanded_msg_map: dict[str, dict[str, Any]] = {}
        if expand_turns:
            msg_uuids = [
                row_map[cid]["message_uuid"]
                for cid in selected_ids
                if row_map[cid]["source_type"] == "message" and row_map[cid]["message_uuid"]
            ]
            if msg_uuids:
                ph_m = ",".join("?" for _ in msg_uuids)
                with self._connect() as conn:
                    m_rows = conn.execute(
                        f"""
                        SELECT uuid, conversation_uuid, seq_index, main_turn_index,
                               is_main_branch, sender, text_clean
                        FROM messages
                        WHERE uuid IN ({ph_m})
                        """,
                        msg_uuids,
                    ).fetchall()
                    for mr in m_rows:
                        m_dict = dict(mr)
                        prev_prompt = ""
                        if m_dict["sender"] == "assistant":
                            if (
                                m_dict["is_main_branch"]
                                and m_dict["main_turn_index"]
                                and m_dict["main_turn_index"] > 1
                            ):
                                prow = conn.execute(
                                    """
                                    SELECT text_clean FROM messages
                                    WHERE conversation_uuid = ? AND is_main_branch = 1
                                      AND main_turn_index < ? AND sender = 'human'
                                    ORDER BY main_turn_index DESC LIMIT 1
                                    """,
                                    (m_dict["conversation_uuid"], m_dict["main_turn_index"]),
                                ).fetchone()
                            else:
                                prow = conn.execute(
                                    """
                                    SELECT text_clean FROM messages
                                    WHERE conversation_uuid = ? AND seq_index < ? AND sender = 'human'
                                    ORDER BY seq_index DESC LIMIT 1
                                    """,
                                    (m_dict["conversation_uuid"], m_dict["seq_index"]),
                                ).fetchone()
                            if prow and prow["text_clean"]:
                                ptxt = prow["text_clean"].strip()
                                prev_prompt = ptxt[:600] + ("..." if len(ptxt) > 600 else "")
                        m_dict["prev_human_prompt"] = prev_prompt
                        expanded_msg_map[m_dict["uuid"]] = m_dict

        results: list[dict[str, Any]] = []
        for rel_rank, cid in enumerate(selected_ids, start=1):
            row = row_map[cid]
            conv_uid = row["conversation_uuid"] or ""
            display_text = row["text"]
            turn_expanded = False
            prev_prompt_out: str | None = None

            if (
                expand_turns
                and row["source_type"] == "message"
                and row["message_uuid"] in expanded_msg_map
            ):
                em = expanded_msg_map[row["message_uuid"]]
                full_t = (em["text_clean"] or "").strip()
                if full_t:
                    turn_expanded = True
                    max_turn_chars = 2600
                    if len(full_t) > max_turn_chars:
                        chunk_body = row["text"]
                        display_text = (
                            f"[{row['conversation_name']}] ({(row['created_at'] or '')[:10]}, {row['sender']}, full turn {len(full_t)} chars — excerpt around match):\n"
                            f"{chunk_body}\n"
                            f"[... full turn truncated; call get_message_context(conversation_id='{conv_uid[:8]}', message_index={row['message_index']}) for complete {len(full_t)} chars]"
                        )
                    else:
                        display_text = f"[{row['conversation_name']}] ({(row['created_at'] or '')[:10]}, {row['sender']}): {full_t}"
                if em.get("prev_human_prompt"):
                    prev_prompt_out = em["prev_human_prompt"]

            final_score = (
                round(rerank_scores[cid], 5)
                if rerank_applied
                else round(stage1_lookup[cid], 5)
            )
            item: dict[str, Any] = {
                "chunk_id": cid,
                "relevance_rank": rel_rank,
                "score": final_score,
                "rerank_score": round(rerank_scores[cid], 5) if rerank_applied else None,
                "stage1_score": round(stage1_lookup[cid], 5),
                "semantic_cosine": round(sem_scores[cid], 4) if cid in sem_scores else None,
                "keyword_rank": kw_ranks.get(cid),
                "source_type": row["source_type"],
                "source_id": row["source_id"],
                "conversation_uuid": conv_uid,
                "conversation_short_id": conv_uid[:8] if conv_uid else "",
                "conversation_name": row["conversation_name"],
                "message_index": row["message_index"],
                "sender": row["sender"],
                "created_at": row["created_at"],
                "title": row["title"],
                "turn_expanded": turn_expanded,
                "text": display_text,
            }
            if prev_prompt_out:
                item["preceding_user_prompt"] = prev_prompt_out
            results.append(item)

        # 7. Chronological re-ordering (arXiv:2610.30755 Sec 5.2 / App B.1)
        if sort_output == "chronological" and len(results) > 1:
            results.sort(
                key=lambda r: (
                    r["created_at"] or "9999-99-99",
                    r["conversation_short_id"] or "",
                    r["message_index"] if r["message_index"] is not None else 0,
                    r["relevance_rank"],
                )
            )

        return {
            "query": query,
            "mode": mode,
            "reranked": rerank_applied,
            "rerank_model": DEFAULT_RERANK_MODEL if rerank_applied else None,
            "residual_diversity": diversity_applied,
            "turn_expansion": expand_turns,
            "sort_output": sort_output,
            "candidates_evaluated": len(valid_pool_ids),
            "results": results,
        }

    # ------------------------------------------------------------------
    # Conversation outline, full/paged continuation, context expansion
    # ------------------------------------------------------------------

    def get_conversation_outline(self, conversation_id: str) -> dict[str, Any]:
        conv = self.resolve_conversation(conversation_id)
        cid = conv["uuid"]
        with self._connect() as conn:
            human_msgs = conn.execute(
                """
                SELECT main_turn_index, seq_index, created_at, text_clean
                FROM messages
                WHERE conversation_uuid = ? AND is_main_branch = 1 AND sender = 'human'
                ORDER BY main_turn_index
                """,
                (cid,),
            ).fetchall()
            atts = conn.execute(
                """
                SELECT id, seq_index, file_name, file_type, file_size, LENGTH(extracted_content) AS content_chars
                FROM attachments
                WHERE conversation_uuid = ?
                ORDER BY id
                """,
                (cid,),
            ).fetchall()
            arts = conn.execute(
                """
                SELECT id, tool_name, title, file_path, char_len, created_at
                FROM extracted_artifacts
                WHERE conversation_uuid = ?
                ORDER BY id
                """,
                (cid,),
            ).fetchall()

        turns = []
        for m in human_msgs:
            snippet = (m["text_clean"] or "").replace("\n", " ").strip()
            if len(snippet) > 160:
                snippet = snippet[:160] + "..."
            turns.append(
                {
                    "turn": m["main_turn_index"],
                    "date": (m["created_at"] or "")[:10],
                    "prompt_preview": snippet or "(attachment / non-text turn)",
                }
            )

        return {
            "conversation": conv,
            "human_turns": turns,
            "attachments": [dict(a) for a in atts],
            "extracted_artifacts": [dict(a) for a in arts],
        }

    def get_conversation(
        self,
        conversation_id: str,
        mode: str = "range",
        start_turn: int = 1,
        limit_turns: int = 30,
        branch: str = "latest",
        include_attachments: bool = True,
        include_thinking: bool = False,
        include_tools: bool = False,
        max_chars: int = 60_000,
    ) -> dict[str, Any]:
        conv = self.resolve_conversation(conversation_id)
        cid = conv["uuid"]
        limit_turns = max(1, min(limit_turns, 200))
        start_turn = max(1, start_turn)
        max_chars = max(2000, min(max_chars, 200_000))

        with self._connect() as conn:
            if branch == "all":
                total_turns = conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_uuid = ?",
                    (cid,),
                ).fetchone()[0]
                offset = max(0, total_turns - limit_turns) if mode == "tail" else (start_turn - 1)
                msgs = conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_uuid = ?
                    ORDER BY seq_index
                    LIMIT ? OFFSET ?
                    """,
                    (cid, limit_turns, offset),
                ).fetchall()
            else:
                total_turns = conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_uuid = ? AND is_main_branch = 1",
                    (cid,),
                ).fetchone()[0]
                offset = max(0, total_turns - limit_turns) if mode == "tail" else (start_turn - 1)
                msgs = conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_uuid = ? AND is_main_branch = 1
                    ORDER BY main_turn_index
                    LIMIT ? OFFSET ?
                    """,
                    (cid, limit_turns, offset),
                ).fetchall()

            msg_uuids = [m["uuid"] for m in msgs]
            att_by_msg: dict[str, list[dict[str, Any]]] = {}
            if include_attachments and msg_uuids:
                ph = ",".join("?" for _ in msg_uuids)
                att_rows = conn.execute(
                    f"""
                    SELECT id, message_uuid, file_name, file_type, file_size, extracted_content
                    FROM attachments
                    WHERE message_uuid IN ({ph})
                    ORDER BY id
                    """,
                    msg_uuids,
                ).fetchall()
                for a in att_rows:
                    att_by_msg.setdefault(a["message_uuid"], []).append(dict(a))

        formatted_turns: list[dict[str, Any]] = []
        used_chars = 0
        truncated_by_chars = False
        actual_start = offset + 1
        last_returned_turn = actual_start - 1

        for i, m in enumerate(msgs):
            turn_num = (
                int(m["main_turn_index"])
                if (branch != "all" and m["main_turn_index"] is not None)
                else (offset + i + 1)
            )
            entry: dict[str, Any] = {
                "turn": turn_num,
                "sender": m["sender"],
                "created_at": m["created_at"],
                "is_main_branch": bool(m["is_main_branch"]),
                "text": m["text_clean"] or "",
            }
            if include_thinking and m["thinking"]:
                entry["thinking"] = m["thinking"]
            if include_tools and m["tool_summary"] and m["tool_summary"] != "[]":
                entry["tools"] = json.loads(m["tool_summary"])
            if include_attachments and m["uuid"] in att_by_msg:
                atts_out = []
                for a in att_by_msg[m["uuid"]]:
                    ec = a["extracted_content"] or ""
                    if len(ec) > 4000:
                        atts_out.append(
                            {
                                "attachment_id": a["id"],
                                "file_name": a["file_name"],
                                "file_type": a["file_type"],
                                "total_chars": len(ec),
                                "preview": ec[:4000]
                                + f"\n... [truncated; call get_attachment(attachment_id={a['id']}) for full {len(ec)} chars]",
                            }
                        )
                    else:
                        atts_out.append(
                            {
                                "attachment_id": a["id"],
                                "file_name": a["file_name"],
                                "file_type": a["file_type"],
                                "content": ec,
                            }
                        )
                entry["attachments"] = atts_out

            est_size = len(json.dumps(entry, ensure_ascii=False))
            if formatted_turns and used_chars + est_size > max_chars:
                truncated_by_chars = True
                break
            formatted_turns.append(entry)
            used_chars += est_size
            last_returned_turn = turn_num

        has_more = last_returned_turn < total_turns
        return {
            "conversation": conv,
            "branch_mode": branch,
            "total_turns_in_branch": int(total_turns),
            "returned_range": [actual_start, last_returned_turn] if formatted_turns else [],
            "truncated_by_max_chars": truncated_by_chars,
            "has_more": has_more,
            "next_start_turn": (last_returned_turn + 1) if has_more else None,
            "messages": formatted_turns,
        }

    def get_message_context(
        self,
        conversation_id: str,
        message_index: int,
        window: int = 3,
        include_attachments: bool = True,
    ) -> dict[str, Any]:
        window = max(0, min(window, 15))
        start = max(1, message_index - window)
        limit = window * 2 + 1
        return self.get_conversation(
            conversation_id=conversation_id,
            mode="range",
            start_turn=start,
            limit_turns=limit,
            branch="latest",
            include_attachments=include_attachments,
        )

    def get_attachment(
        self, attachment_id: int, offset: int = 0, max_chars: int = 30_000
    ) -> dict[str, Any]:
        offset = max(0, offset)
        max_chars = max(1000, min(max_chars, 120_000))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, c.name AS conversation_name, c.short_id
                FROM attachments a
                JOIN conversations c ON c.uuid = a.conversation_uuid
                WHERE a.id = ?
                """,
                (attachment_id,),
            ).fetchone()
        if not row:
            raise ValueError(f"Attachment {attachment_id} not found")
        full = row["extracted_content"] or ""
        chunk = full[offset : offset + max_chars]
        return {
            "attachment_id": row["id"],
            "conversation_short_id": row["short_id"],
            "conversation_name": row["conversation_name"],
            "file_name": row["file_name"],
            "file_type": row["file_type"],
            "total_chars": len(full),
            "offset": offset,
            "returned_chars": len(chunk),
            "has_more": (offset + len(chunk)) < len(full),
            "next_offset": (offset + len(chunk)) if (offset + len(chunk)) < len(full) else None,
            "content": chunk,
        }

    # ------------------------------------------------------------------
    # Exported archives & extracted artifacts
    # ------------------------------------------------------------------

    def list_exports(
        self, kind: str | None = None, keyword: str | None = None
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if keyword:
            clauses.append("(title LIKE ? OR description LIKE ? OR content LIKE ?)")
            pat = f"%{keyword}%"
            params.extend([pat, pat, pat])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM claude_exports {where_sql} ORDER BY kind, id", params
            ).fetchall()
        return {"count": len(rows), "exports": [dict(r) for r in rows]}

    def list_extracted_artifacts(
        self,
        conversation_id: str | None = None,
        keyword: str | None = None,
        limit: int = 40,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if conversation_id:
            conv = self.resolve_conversation(conversation_id)
            clauses.append("a.conversation_uuid = ?")
            params.append(conv["uuid"])
        if keyword:
            clauses.append("(a.title LIKE ? OR a.file_path LIKE ? OR a.content LIKE ?)")
            pat = f"%{keyword}%"
            params.extend([pat, pat, pat])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.id, a.conversation_uuid, c.short_id, c.name AS conversation_name,
                       a.tool_name, a.title, a.file_path, a.char_len, a.created_at
                FROM extracted_artifacts a
                JOIN conversations c ON c.uuid = a.conversation_uuid
                {where_sql}
                ORDER BY a.created_at DESC, a.id DESC
                LIMIT ?
                """,
                params + [max(1, min(limit, 150))],
            ).fetchall()
        return {"count": len(rows), "artifacts": [dict(r) for r in rows]}

    def get_extracted_artifact(
        self, artifact_id: int, offset: int = 0, max_chars: int = 30_000
    ) -> dict[str, Any]:
        offset = max(0, offset)
        max_chars = max(1000, min(max_chars, 120_000))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, c.short_id, c.name AS conversation_name
                FROM extracted_artifacts a
                JOIN conversations c ON c.uuid = a.conversation_uuid
                WHERE a.id = ?
                """,
                (artifact_id,),
            ).fetchone()
        if not row:
            raise ValueError(f"Extracted artifact {artifact_id} not found")
        full = row["content"] or ""
        chunk = full[offset : offset + max_chars]
        return {
            "artifact_id": row["id"],
            "conversation_short_id": row["short_id"],
            "conversation_name": row["conversation_name"],
            "tool_name": row["tool_name"],
            "title": row["title"],
            "file_path": row["file_path"],
            "total_chars": len(full),
            "offset": offset,
            "returned_chars": len(chunk),
            "has_more": (offset + len(chunk)) < len(full),
            "next_offset": (offset + len(chunk)) if (offset + len(chunk)) < len(full) else None,
            "content": chunk,
        }

    # ------------------------------------------------------------------
    # Writable persistent memory notes (living memory)
    # ------------------------------------------------------------------

    def add_memory_note(
        self,
        title: str,
        content: str,
        category: str = "general",
        tags: str = "",
        source: str = "agent",
    ) -> dict[str, Any]:
        title = title.strip()
        content = content.strip()
        if not title or not content:
            raise ValueError("title and content are required")
        now = datetime.now(timezone.utc).isoformat()
        pieces = chunk_text(content, max_chars=800, overlap=120)
        prefixed = [f"[Memory Note | {category} | {title}]: {p}" for p in pieces]

        for _ in range(3):
            with self._connect() as conn:
                meta = dict(conn.execute(
                    "SELECT key, value FROM meta WHERE key IN "
                    "('embedding_model', 'embedding_dim', 'built_at')"
                ))
            model_name = meta.get("embedding_model") or DEFAULT_EMBED_MODEL
            embedding_dim = int(meta.get("embedding_dim") or "0")
            blobs: list[bytes | None] = [None] * len(prefixed)
            if embedding_dim > 0 and prefixed:
                mat = self._get_embedder(model_name).embed_passages(prefixed)
                if mat.shape != (len(prefixed), embedding_dim):
                    raise ValueError("Embedding model dimension differs from the index")
                blobs = [mat[i].tobytes() for i in range(len(prefixed))]

            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                current = dict(conn.execute(
                    "SELECT key, value FROM meta WHERE key IN "
                    "('embedding_model', 'embedding_dim', 'built_at')"
                ))
                if current != meta:
                    conn.rollback()
                    continue
                cur = conn.execute(
                    """
                    INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (title, category.strip() or "general", tags.strip(), content, source, now, now),
                )
                note_id = int(cur.lastrowid)
                for i, txt in enumerate(prefixed):
                    conn.execute(
                        """
                        INSERT INTO chunks(
                            source_type, source_id, conversation_uuid, conversation_name,
                            message_uuid, message_index, sender, created_at, title, text,
                            fts_tokens, embedding
                        ) VALUES (?, ?, '', ?, '', NULL, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "memory_note",
                            str(note_id),
                            f"Memory Note: {title}",
                            source,
                            now,
                            title,
                            txt,
                            tokenize_for_fts(txt),
                            blobs[i],
                        ),
                    )
                conn.commit()
            break
        else:
            raise RuntimeError("Index generation changed while embedding the note; retry the write")

        return {
            "note_id": note_id,
            "title": title,
            "category": category,
            "tags": tags,
            "chunks_indexed": len(prefixed),
            "created_at": now,
        }

    def list_memory_notes(
        self, category: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM memory_notes WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_notes ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return {"count": len(rows), "notes": [dict(r) for r in rows]}

    def delete_memory_note(self, note_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memory_notes WHERE id = ?", (note_id,))
            deleted = cur.rowcount
            conn.execute(
                "DELETE FROM chunks WHERE source_type = 'memory_note' AND source_id = ?",
                (str(note_id),),
            )
            conn.commit()
        return {"note_id": note_id, "deleted": deleted > 0}
