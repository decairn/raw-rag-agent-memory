"""Provider selection and recovery tests; no model download or GPU required."""

import sys
import types

import numpy as np

import embeddings


def test_embedding_inference_falls_back_and_reports_actual_provider(tmp_path, monkeypatch):
    calls = []

    class Session:
        def __init__(self, provider):
            self.provider = provider

        def get_providers(self):
            return [self.provider]

    class TextEmbedding:
        def __init__(self, **kwargs):
            provider = kwargs["providers"][0]
            calls.append(kwargs)
            self.model = Session(provider)

        def embed(self, texts, **kwargs):
            if self.model.provider != "CPUExecutionProvider":
                raise RuntimeError("GPU out of memory")
            return iter([np.array([3, 4], dtype=np.float32) for _ in texts])

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    engine = embeddings.EmbeddingEngine(cache_dir=tmp_path)
    assert np.allclose(engine.embed_query("x"), [0.6, 0.8])
    assert [c["providers"][0] for c in calls] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert engine.provider_stats()["providers"] == ["CPUExecutionProvider"]


def test_reranker_init_falls_back_and_keeps_threads_queue(tmp_path, monkeypatch):
    calls = []

    class TextCrossEncoder:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs["providers"][0] == "DmlExecutionProvider":
                raise RuntimeError("DML allocation failed")
            self.model = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

        def rerank(self, query, passages, **kwargs):
            return iter([0.5] * len(passages))

    monkeypatch.setitem(sys.modules, "fastembed.rerank", types.ModuleType("fastembed.rerank"))
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", types.SimpleNamespace(TextCrossEncoder=TextCrossEncoder))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    engine = embeddings.RerankEngine(cache_dir=tmp_path, threads=2)
    assert engine.rerank("x", ["y"]) == [0.5]
    assert [c["providers"][0] for c in calls] == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert all(c["threads"] == 2 for c in calls)
    assert engine.queue_stats()["completed"] == 1
    assert engine.provider_stats()["providers"] == ["CPUExecutionProvider"]


def test_stats_do_not_load_models(tmp_path):
    engine = embeddings.EmbeddingEngine(cache_dir=tmp_path)
    assert engine.provider_stats() == {"loaded": False, "providers": [], "model_name": engine.model_name}


def test_reranker_inference_failure_retries_cpu_once(tmp_path, monkeypatch):
    calls = []

    class TextCrossEncoder:
        def __init__(self, **kwargs):
            provider = kwargs["providers"][0]
            calls.append(provider)
            self.model = types.SimpleNamespace(get_providers=lambda: [provider])

        def rerank(self, query, passages, **kwargs):
            if self.model.get_providers()[0] != "CPUExecutionProvider":
                raise RuntimeError("device removed")
            return iter([0.2] * len(passages))

    monkeypatch.setitem(sys.modules, "fastembed.rerank", types.ModuleType("fastembed.rerank"))
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", types.SimpleNamespace(TextCrossEncoder=TextCrossEncoder))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    engine = embeddings.RerankEngine(cache_dir=tmp_path)
    assert engine.rerank("q", ["a", "b"]) == [0.2, 0.2]
    assert calls == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert engine.provider_stats()["providers"] == ["CPUExecutionProvider"]


def test_offline_cache_and_silent_ort_fallback(tmp_path, monkeypatch):
    (tmp_path / "cache-entry").touch()
    calls = []

    class TextEmbedding:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.model = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

        def embed(self, texts, **kwargs):
            return iter([np.array([1, 0], dtype=np.float32) for _ in texts])

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    engine = embeddings.EmbeddingEngine(cache_dir=tmp_path)
    engine.embed_query("q")
    assert calls[0]["local_files_only"] is True
    assert engine.provider_stats()["providers"] == ["CPUExecutionProvider"]


def test_gpu_disabled_skips_cuda_preload(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "false")
    monkeypatch.setattr(embeddings, "_preload_cuda", lambda: (_ for _ in ()).throw(AssertionError("preloaded")))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["CPUExecutionProvider"])

    class TextEmbedding:
        def __init__(self, **kwargs):
            self.model = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    embeddings.EmbeddingEngine(cache_dir=tmp_path)._ensure_loaded()


def test_nested_fastembed_session_and_selected_cuda_preload(tmp_path, monkeypatch):
    preloads = []
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(preload_dlls=lambda **kwargs: preloads.append(kwargs)))
    monkeypatch.setattr(embeddings, "resolve_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    class TextEmbedding:
        def __init__(self, **kwargs):
            session = types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.model = types.SimpleNamespace(model=session)

        def embed(self, texts, **kwargs):
            return iter([np.array([1, 0], dtype=np.float32) for _ in texts])

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    engine = embeddings.EmbeddingEngine(cache_dir=tmp_path)
    engine.embed_query("x")
    assert preloads == [{"directory": ""}]
    assert engine.provider_stats()["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
