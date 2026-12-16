"""Local ONNX bi-encoder embedding engine and Cross-Encoder reranker (offline-first when cached)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Iterable

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from runtime_env import configure_blas_threads

configure_blas_threads()

import numpy as np

from config import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, MODEL_CACHE_DIR


class EmbeddingEngine:
    """Lazy-loading local ONNX embedding model with automatic E5 prefixing and L2 normalization."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        cache_dir: Path = MODEL_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._model = None
        self._load_lock = threading.Lock()

    @property
    def is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def _ensure_loaded(self):
        model = self._model
        if model is not None:
            return model
        with self._load_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                if any(self.cache_dir.iterdir()):
                    try:
                        self._model = TextEmbedding(
                            model_name=self.model_name,
                            cache_dir=str(self.cache_dir),
                            local_files_only=True,
                        )
                        return self._model
                    except Exception:
                        pass
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                )
            return self._model

    def embed_passages(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        model = self._ensure_loaded()
        prepared = [f"passage: {t}" if self.is_e5 else t for t in texts]
        if not prepared:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = list(model.embed(prepared, batch_size=batch_size))
        arr = np.asarray(vecs, dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._ensure_loaded()
        prepared = f"query: {query}" if self.is_e5 else query
        vec = next(iter(model.embed([prepared])))
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr


from typing import Any

from config import RERANK_MAX_QUEUE, RERANK_QUEUE_TIMEOUT, RERANK_THREADS


class RerankQueueFullError(RuntimeError):
    """Raised when the bounded Cross-Encoder rerank queue has no free slots."""


class RerankQueueTimeoutError(TimeoutError):
    """Raised when a queued Cross-Encoder rerank request times out waiting for inference."""


class RerankEngine:
    """Lazy-loading local ONNX Cross-Encoder reranker (arXiv:2610.30755 Raw-RAG stage 2)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        cache_dir: Path = MODEL_CACHE_DIR,
        threads: int | None = None,
        max_queue: int = RERANK_MAX_QUEUE,
        queue_timeout: float = RERANK_QUEUE_TIMEOUT,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.threads = (
            int(threads)
            if (threads is not None and int(threads) > 0)
            else (
                RERANK_THREADS
                if RERANK_THREADS > 0
                else max(4, min(8, (os.cpu_count() or 4)))
            )
        )
        self.max_queue = max(1, int(max_queue))
        self.queue_timeout = max(0.01, float(queue_timeout))
        self._model = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._queue_slots = threading.BoundedSemaphore(self.max_queue)
        self._stats_lock = threading.Lock()
        self._active = 0
        self._queued = 0
        self._completed = 0
        self._rejected = 0
        self._timed_out = 0

    def _ensure_loaded(self):
        model = self._model
        if model is not None:
            return model
        with self._load_lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                if any(self.cache_dir.iterdir()):
                    try:
                        self._model = TextCrossEncoder(
                            model_name=self.model_name,
                            cache_dir=str(self.cache_dir),
                            local_files_only=True,
                            threads=self.threads,
                        )
                        return self._model
                    except Exception:
                        pass
                self._model = TextCrossEncoder(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                    threads=self.threads,
                )
            return self._model

    def rerank(
        self, query: str, passages: list[str], batch_size: int = 8, max_chars: int = 650
    ) -> list[float]:
        if not passages:
            return []
        if not self._queue_slots.acquire(blocking=False):
            with self._stats_lock:
                self._rejected += 1
            raise RerankQueueFullError(f"Rerank queue full (max_queue={self.max_queue})")
        try:
            model = self._ensure_loaded()
            trimmed = [p[:max_chars] for p in passages]
            with self._stats_lock:
                self._queued += 1
            try:
                acquired = self._infer_lock.acquire(timeout=self.queue_timeout)
            finally:
                with self._stats_lock:
                    self._queued -= 1
            if not acquired:
                with self._stats_lock:
                    self._timed_out += 1
                raise RerankQueueTimeoutError(
                    f"Rerank request timed out after {self.queue_timeout:.2f}s"
                )
            try:
                with self._stats_lock:
                    self._active += 1
                try:
                    scores = list(model.rerank(query, trimmed, batch_size=batch_size))
                    result = [float(s) for s in scores]
                finally:
                    with self._stats_lock:
                        self._active -= 1
            finally:
                self._infer_lock.release()
            with self._stats_lock:
                self._completed += 1
            return result
        finally:
            self._queue_slots.release()

    def queue_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "threads": self.threads,
                "max_queue": self.max_queue,
                "queue_timeout": self.queue_timeout,
                "active": self._active,
                "queued": self._queued,
                "completed": self._completed,
                "rejected": self._rejected,
                "timed_out": self._timed_out,
            }

    @staticmethod
    def default_queue_stats() -> dict[str, Any]:
        default_threads = (
            RERANK_THREADS if RERANK_THREADS > 0 else max(4, min(8, (os.cpu_count() or 4)))
        )
        return {
            "threads": default_threads,
            "max_queue": RERANK_MAX_QUEUE,
            "queue_timeout": RERANK_QUEUE_TIMEOUT,
            "active": 0,
            "queued": 0,
            "completed": 0,
            "rejected": 0,
            "timed_out": 0,
        }


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm up and cache local ONNX models.")
    parser.add_argument("--warmup-embedder", action="store_true")
    parser.add_argument("--warmup-reranker", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=MODEL_CACHE_DIR)
    args = parser.parse_args()

    if not args.warmup_embedder and not args.warmup_reranker:
        args.warmup_embedder = True
        args.warmup_reranker = True

    if args.warmup_embedder:
        t0 = time.time()
        emb = EmbeddingEngine(cache_dir=args.cache_dir)
        vec = emb.embed_query("warmup test")
        print(f"[warmup] Embedder {emb.model_name} ready (dim={len(vec)}) in {time.time()-t0:.2f}s")

    if args.warmup_reranker:
        t0 = time.time()
        rr = RerankEngine(cache_dir=args.cache_dir)
        sc = rr.rerank("warmup test", ["relevant passage", "unrelated text"])
        print(f"[warmup] Reranker {rr.model_name} ready (scores={sc}) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
