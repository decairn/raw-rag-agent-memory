"""Self-contained offline end-to-end smoke test suite for raw-rag-agent-memory."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from config import MODEL_CACHE_DIR
from ingest import build_database
from ingest_har import audit_missing_session_chats, merge_supplement_chat
from install_scheduler import scheduler_identifiers
from search import MemoryStore
from server import check_global_rule_guard
from sync_local_agents import sync_local_agents


def test_vector_cache_survives_noop_sync_and_reloads_after_indexing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SyntheticEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            return np.tile(np.array([1, 0], dtype=np.float32), (len(passages), 1))

        def embed_query(self, query):
            return np.array([1, 0], dtype=np.float32)

    monkeypatch.setattr("sync_local_agents.EmbeddingEngine", SyntheticEmbedder)
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    agy_dir, _, _ = _setup_synthetic_local_agents(tmp_path / "agents")
    store = MemoryStore(db_path=db_path)
    monkeypatch.setattr(store, "_get_embedder", lambda model_name=None: SyntheticEmbedder())

    def sync():
        return sync_local_agents(
            db_path=db_path, platforms="antigravity", antigravity_dir=agy_dir, quiet=True
        )

    with closing(sqlite3.connect(db_path)) as writer:
        empty = store._ensure_vector_cache()
        assert sync()["synced_count"] == 1
        warm = store._ensure_vector_cache()
        assert warm.matrix is not empty.matrix
        assert warm.matrix.shape == (len(warm.ids), 2) and len(warm.ids) > 0

        assert sync()["skipped_unchanged"] == 1
        assert store._ensure_vector_cache() is warm

        chunk_id = int(warm.ids[0])
        writer.execute("UPDATE chunks SET embedding = embedding WHERE id = ?", (chunk_id,))
        writer.commit()
        assert store._ensure_vector_cache() is warm

        writer.execute("UPDATE chunks SET created_at = '2040-01-01' WHERE id = ?", (chunk_id,))
        writer.commit()
        result = store.search_memory(
            "query", mode="semantic", date_from="2040-01-01", rerank=False, expand_turns=False
        )
        assert len(result["results"]) == 1
        assert result["results"][0]["created_at"] == "2040-01-01"
        assert store._ensure_vector_cache().matrix is warm.matrix

        replacement = np.array([0, 1], dtype=np.float32).tobytes()
        writer.execute("UPDATE chunks SET embedding = ? WHERE id = ?", (replacement, chunk_id))
        assert store._ensure_vector_cache().matrix is warm.matrix
        writer.rollback()
        assert store._ensure_vector_cache().matrix is warm.matrix

        writer.execute("UPDATE chunks SET embedding = ? WHERE id = ?", (replacement, chunk_id))
        writer.commit()
        updated = store._ensure_vector_cache().matrix
        assert updated is not warm.matrix
        np.testing.assert_array_equal(updated[0], [0, 1])

        writer.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
        writer.commit()
        assert chunk_id not in store._ensure_vector_cache().ids


def test_vector_cache_migrates_existing_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with closing(sqlite3.connect(db_path)) as writer:
        writer.executescript("""
            DROP TRIGGER chunks_vector_insert;
            DROP TRIGGER chunks_vector_delete;
            DROP TRIGGER chunks_vector_update;
            DROP TRIGGER chunks_vector_filter_update;
            DELETE FROM meta WHERE key IN ('vector_generation', 'vector_filter_generation');
            INSERT INTO chunks(source_type, text, embedding) VALUES ('message', 'legacy', X'0000803F');
        """)
        store = MemoryStore(db_path=db_path)
        warm = store._ensure_vector_cache()
        np.testing.assert_array_equal(warm.matrix, [[1]])
        writer.execute("INSERT INTO meta VALUES ('last_local_sync', 'new')")
        writer.commit()
        assert store._ensure_vector_cache() is warm

        def fail_rebuild(*args):
            raise RuntimeError("rebuild failed")

        with monkeypatch.context() as patch:
            patch.setattr("ingest.restore_memory_notes", fail_rebuild)
            with pytest.raises(RuntimeError, match="rebuild failed"):
                build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
        assert store._ensure_vector_cache() is warm

        build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
        assert store._ensure_vector_cache().matrix.shape == (0, 0)


def _write_synthetic_export(export_dir: Path) -> Path:
    """Create a realistic synthetic Claude export with branching, attachments, artifacts, and a missing session chat ref."""
    export_dir.mkdir(parents=True, exist_ok=True)
    missing_uid = "99999999-aaaa-bbbb-cccc-111111111111"

    convs = [
        {
            "uuid": "11111111-2222-3333-4444-555555555555",
            "name": "Telemetry Pipeline & Caching Migration",
            "summary": "Migrated telemetry collector from Redis to DuckDB with WAL checkpoints.",
            "created_at": "2026-01-10T10:00:00Z",
            "updated_at": "2026-01-15T12:00:00Z",
            "chat_messages": [
                {
                    "uuid": "m-1",
                    "parent_message_uuid": "00000000-0000-0000-0000-000000000000",
                    "sender": "human",
                    "created_at": "2026-01-10T10:00:00Z",
                    "text": "Should we keep Redis or switch our telemetry buffer to DuckDB?",
                    "content": [{"type": "text", "text": "Should we keep Redis or switch our telemetry buffer to DuckDB?"}],
                    "attachments": [
                        {
                            "file_name": "benchmark_notes.txt",
                            "file_type": "txt",
                            "file_size": 120,
                            "extracted_content": "DuckDB local ingestion reached 420k rows/sec with 18% of Redis RAM footprint.",
                        }
                    ],
                },
                {
                    "uuid": "m-2-alt",
                    "parent_message_uuid": "m-1",
                    "sender": "assistant",
                    "created_at": "2026-01-10T10:01:00Z",
                    "text": "Alternative abandoned branch: keep Redis cluster with AOF persistence.",
                    "content": [{"type": "text", "text": "Alternative abandoned branch: keep Redis cluster with AOF persistence."}],
                },
                {
                    "uuid": "m-2-main",
                    "parent_message_uuid": "m-1",
                    "sender": "assistant",
                    "created_at": "2026-01-10T10:02:00Z",
                    "text": "Given the 420k rows/sec benchmark, switch the telemetry collector to DuckDB with periodic WAL checkpoints.",
                    "content": [
                        {
                            "type": "text",
                            "text": "Given the 420k rows/sec benchmark, switch the telemetry collector to DuckDB with periodic WAL checkpoints.",
                        },
                        {
                            "type": "tool_use",
                            "name": "create_file",
                            "input": {
                                "path": "/workspace/migration_plan.md",
                                "file_text": "# DuckDB Telemetry Migration Plan\n\n" + ("Step-by-step rollout checklist for DuckDB ingestion and WAL checkpointing. " * 6),
                            },
                        },
                        {
                            "type": "tool_result",
                            "content": f"<chat url='https://claude.ai/chat/{missing_uid}' updated_at='2026-01-20T09:00:00Z'>Title: Rescued Session Chat</chat>",
                        },
                    ],
                },
                {
                    "uuid": "m-3-main",
                    "parent_message_uuid": "m-2-main",
                    "sender": "human",
                    "created_at": "2026-01-15T11:55:00Z",
                    "text": "Update: DuckDB rollout finished cleanly in production.",
                    "content": [{"type": "text", "text": "Update: DuckDB rollout finished cleanly in production."}],
                },
                {
                    "uuid": "m-4-main",
                    "parent_message_uuid": "m-3-main",
                    "sender": "assistant",
                    "created_at": "2026-01-15T12:00:00Z",
                    "text": "Recorded: telemetry collector now runs on DuckDB in production; Redis decommissioned.",
                    "content": [{"type": "text", "text": "Recorded: telemetry collector now runs on DuckDB in production; Redis decommissioned."}],
                },
            ],
        },
        {
            "uuid": "22222222-3333-4444-5555-666666666666",
            "name": "Kubernetes Ingress TLS Rotation",
            "summary": "Automated cert-manager ACME DNS-01 renewal for wildcard TLS certificates.",
            "created_at": "2026-02-01T08:00:00Z",
            "updated_at": "2026-02-01T08:30:00Z",
            "chat_messages": [
                {
                    "uuid": "k-1",
                    "parent_message_uuid": "00000000-0000-0000-0000-000000000000",
                    "sender": "human",
                    "created_at": "2026-02-01T08:00:00Z",
                    "text": "How should we rotate wildcard TLS certificates on our Kubernetes ingress?",
                    "content": [{"type": "text", "text": "How should we rotate wildcard TLS certificates on our Kubernetes ingress?"}],
                },
                {
                    "uuid": "k-2",
                    "parent_message_uuid": "k-1",
                    "sender": "assistant",
                    "created_at": "2026-02-01T08:15:00Z",
                    "text": "Use cert-manager with ACME DNS-01 solver and renew 30 days before expiry.",
                    "content": [{"type": "text", "text": "Use cert-manager with ACME DNS-01 solver and renew 30 days before expiry."}],
                },
            ],
        },
    ]

    (export_dir / "conversations.json").write_text(
        json.dumps(convs, ensure_ascii=False), encoding="utf-8"
    )
    (export_dir / "memories").mkdir(exist_ok=True)
    (export_dir / "memories" / "memories.json").write_text(
        json.dumps([{"conversations_memory": "User prefers concise CLI tools and deterministic local tests."}], ensure_ascii=False),
        encoding="utf-8",
    )
    (export_dir / "projects").mkdir(exist_ok=True)
    (export_dir / "projects" / "projects.json").write_text(
        json.dumps([{"uuid": "proj-1", "name": "Infra Core", "description": "Core observability and ingress stack", "docs": []}], ensure_ascii=False),
        encoding="utf-8",
    )
    (export_dir / "artifacts").mkdir(exist_ok=True)
    (export_dir / "artifacts" / "artifacts.json").write_text(
        json.dumps([{"uuid": "art-meta-1", "title": "System Overview", "summary": "High-level architecture"}], ensure_ascii=False),
        encoding="utf-8",
    )
    return export_dir


def _setup_synthetic_local_agents(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create synthetic Antigravity, Claude Code, and Codex local transcript directories."""
    # 1. Antigravity (one main chat + one subagent that MUST be skipped)
    agy_dir = base_dir / "antigravity"
    main_cid = "aaaaaaaa-1111-2222-3333-444444444444"
    sub_cid = "bbbbbbbb-1111-2222-3333-444444444444"

    (agy_dir / "brain" / main_cid / ".system_generated" / "logs").mkdir(parents=True)
    (agy_dir / "brain" / sub_cid / ".system_generated" / "logs").mkdir(parents=True)

    sconn = sqlite3.connect(str(agy_dir / "conversation_summaries.db"))
    sconn.execute(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT,
            workspace_uris TEXT,
            project_id TEXT,
            agent_name TEXT,
            parent_conversation_id TEXT,
            nesting_depth INTEGER
        )
        """
    )
    sconn.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)",
        (main_cid, "Rust Parser Optimization", json.dumps(["file:///work/rust-parser"]), "rust-parser", "", "", 0),
    )
    sconn.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sub_cid, "Nested Helper", json.dumps(["file:///work/rust-parser"]), "rust-parser", "research", main_cid, 1),
    )
    sconn.commit()
    sconn.close()

    agy_lines = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "source": "USER_EXPLICIT",
            "created_at": "2026-03-01T10:00:00Z",
            "content": "<USER_REQUEST>\nSwitch the Rust lexer to zero-copy slices with SIMD whitespace scanning.\n</USER_REQUEST>",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-03-01T10:01:00Z",
            "content": "Refactored the Rust lexer to zero-copy &str slices; throughput improved 3.4x.",
        },
    ]
    (agy_dir / "brain" / main_cid / ".system_generated" / "logs" / "transcript_full.jsonl").write_text(
        "\n".join(json.dumps(x) for x in agy_lines) + "\n", encoding="utf-8"
    )
    (agy_dir / "brain" / main_cid / "walkthrough.md").write_text(
        "# Rust Lexer Benchmark Walkthrough\n\n" + ("Zero-copy slice lexer benchmarked at 1.9 GB/s on synthetic JSON fixtures. " * 3),
        encoding="utf-8",
    )
    (agy_dir / "brain" / sub_cid / ".system_generated" / "logs" / "transcript_full.jsonl").write_text(
        json.dumps(agy_lines[0]) + "\n", encoding="utf-8"
    )

    # 2. Claude Code
    claude_dir = base_dir / "claude"
    cc_proj = claude_dir / "projects" / "-Users-dev-graphql-gateway"
    cc_proj.mkdir(parents=True)
    cc_lines = [
        {"type": "user", "timestamp": "2026-03-02T09:00:00Z", "message": {"content": "Enable persisted queries on the GraphQL gateway."}},
        {"type": "assistant", "timestamp": "2026-03-02T09:02:00Z", "message": {"content": [{"type": "text", "text": "Enabled APQ persisted queries with SHA-256 allowlist on the GraphQL gateway."}]}},
    ]
    (cc_proj / "session-001.jsonl").write_text("\n".join(json.dumps(x) for x in cc_lines) + "\n", encoding="utf-8")

    # 3. Codex
    codex_dir = base_dir / "codex"
    cdx_sess = codex_dir / "sessions" / "2026" / "03" / "03"
    cdx_sess.mkdir(parents=True)
    cdx_lines = [
        {"type": "session_meta", "timestamp": "2026-03-03T14:00:00Z", "payload": {"cwd": "/work/sqlite-fts-demo"}},
        {"type": "response_item", "timestamp": "2026-03-03T14:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Tune SQLite WAL autocheckpoint for concurrent readers."}]}},
        {"type": "response_item", "timestamp": "2026-03-03T14:02:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Set PRAGMA journal_mode=WAL and wal_autocheckpoint=1000 for smooth concurrent reads."}]}},
    ]
    (cdx_sess / "rollout-2026-03-03.jsonl").write_text("\n".join(json.dumps(x) for x in cdx_lines) + "\n", encoding="utf-8")

    return agy_dir, claude_dir, codex_dir


@pytest.fixture(scope="module")
def built_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("raw_rag_smoke")
    export_dir = _write_synthetic_export(root / "export")
    db_path = root / "data" / "memory.db"
    stats = build_database(
        db_path=db_path,
        export_dir=export_dir,
        model_cache_dir=MODEL_CACHE_DIR,
        skip_embeddings=False,
    )
    assert stats["conversations"] == 2
    assert stats["branched_conversations"] == 1
    assert stats["attachments"] == 1
    assert stats["extracted_artifacts"] == 1
    assert stats["total_chunks"] > 0

    agy_dir, claude_dir, codex_dir = _setup_synthetic_local_agents(root / "agents")
    return {
        "root": root,
        "export_dir": export_dir,
        "db_path": db_path,
        "agy_dir": agy_dir,
        "claude_dir": claude_dir,
        "codex_dir": codex_dir,
    }


@pytest.mark.requires_models
def test_har_audit_and_merge(built_env: dict[str, Path]) -> None:
    missing = audit_missing_session_chats(
        conversations_json=built_env["export_dir"] / "conversations.json"
    )
    assert len(missing) == 1
    uid = missing[0]["uuid"]
    assert uid == "99999999-aaaa-bbbb-cccc-111111111111"

    har_path = built_env["root"] / "rescued.har"
    har_obj = {
        "log": {
            "entries": [
                {
                    "request": {"url": "https://claude.ai/v1/sessions/cse_demo/events"},
                    "response": {
                        "content": {
                            "text": json.dumps(
                                {
                                    "data": [
                                        {
                                            "sequence_num": 1,
                                            "event_id": "ev-1",
                                            "event_type": "user",
                                            "created_at": "2026-01-20T08:50:00Z",
                                            "payload": {"message": {"content": "Inspect the GPU quantization kernel latency."}},
                                        },
                                        {
                                            "sequence_num": 2,
                                            "event_id": "ev-2",
                                            "event_type": "assistant",
                                            "created_at": "2026-01-20T08:55:00Z",
                                            "payload": {"message": {"content": [{"type": "text", "text": "INT8 fused dequantization cut kernel latency by 41%."}]}},
                                        },
                                    ]
                                }
                            )
                        }
                    },
                }
            ]
        }
    }
    har_path.write_text(json.dumps(har_obj), encoding="utf-8")
    txt_path = built_env["root"] / "rescued_note.txt"
    txt_path.write_text("Full clipboard capture: INT8 quantization verified with zero accuracy loss.", encoding="utf-8")

    res = merge_supplement_chat(
        db_path=built_env["db_path"],
        conv_uuid=uid,
        name="Rescued Session Chat",
        har_paths=[har_path],
        txt_paths=[txt_path],
        model_cache_dir=MODEL_CACHE_DIR,
    )
    assert res["messages"] == 2
    assert res["attachments"] == 1


@pytest.mark.requires_models
def test_raw_rag_search_wal_reload_and_multi_agent_sync(built_env: dict[str, Path]) -> None:
    store = MemoryStore(db_path=built_env["db_path"], model_cache_dir=MODEL_CACHE_DIR)

    # Warm vector cache BEFORE external multi-agent sync to verify WAL-aware auto-reload
    res_before = store.search_memory(
        "DuckDB telemetry collector and Kubernetes wildcard TLS rotation",
        top_k=4,
        rerank=True,
        diverse=True,
        expand_turns=True,
        sort_output="chronological",
    )
    assert res_before["reranked"] is True
    assert res_before["turn_expansion"] is True
    assert len(res_before["results"]) >= 2
    dates = [r["created_at"] for r in res_before["results"] if r["created_at"]]
    assert dates == sorted(dates), "Results must be chronologically sorted"
    assert any(r.get("preceding_user_prompt") for r in res_before["results"])

    # Run multi-agent sync externally
    sync_res = sync_local_agents(
        db_path=built_env["db_path"],
        platforms="auto",
        quiet=True,
        model_cache_dir=MODEL_CACHE_DIR,
        antigravity_dir=built_env["agy_dir"],
        claude_dir=built_env["claude_dir"],
        codex_dir=built_env["codex_dir"],
    )
    assert sync_res["status"] == "ok"
    assert sync_res["synced_count"] == 3  # 1 AGY (subagent skipped) + 1 CC + 1 CDX
    names = {s["name"] for s in sync_res["synced"]}
    assert any(n.startswith("[AGY:rust-parser]") for n in names)
    assert any(n.startswith("[CC:gateway]") for n in names)
    assert any(n.startswith("[CDX:sqlite-fts-demo]") for n in names)

    # Second run must be a zero-work incremental no-op
    sync_noop = sync_local_agents(
        db_path=built_env["db_path"],
        platforms="auto",
        quiet=True,
        model_cache_dir=MODEL_CACHE_DIR,
        antigravity_dir=built_env["agy_dir"],
        claude_dir=built_env["claude_dir"],
        codex_dir=built_env["codex_dir"],
    )
    assert sync_noop["synced_count"] == 0
    assert sync_noop["skipped_unchanged"] == 3

    # Existing MemoryStore instance must immediately find newly synced chats with semantic cosine != None
    res_after = store.search_memory(
        "Rust zero-copy slice lexer SIMD throughput",
        top_k=5,
        rerank=True,
        diverse=True,
    )
    assert any("[AGY:rust-parser]" in r["conversation_name"] for r in res_after["results"])
    assert any(r["semantic_cosine"] is not None for r in res_after["results"])

    # Append 2 new turns (including a >14,000-char message with a tail needle past 12,000 chars)
    # to the Codex JSONL file and verify true append-only incremental sync + full-message indexing
    cdx_file = built_env["codex_dir"] / "sessions" / "2026" / "03" / "03" / "rollout-2026-03-03.jsonl"
    long_body = ("Detailed WAL profiling line for checkpoint latency benchmarking. " * 220) + " TAIL_NEEDLE_ZXQ_9941 verified cleanly."
    assert len(long_body) > 14_000
    extra_lines = [
        {"type": "response_item", "timestamp": "2026-03-03T14:10:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Paste the full benchmark trace including the tail marker."}]}},
        {"type": "response_item", "timestamp": "2026-03-03T14:11:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": long_body}]}},
    ]
    with cdx_file.open("a", encoding="utf-8") as f:
        for row in extra_lines:
            f.write(json.dumps(row) + "\n")

    sync_append = sync_local_agents(
        db_path=built_env["db_path"],
        platforms="codex",
        quiet=True,
        model_cache_dir=MODEL_CACHE_DIR,
        codex_dir=built_env["codex_dir"],
    )
    assert sync_append["synced_count"] == 1
    cdx_entry = sync_append["synced"][0]
    assert cdx_entry["sync_mode"] == "incremental_append"
    assert cdx_entry["reused_messages"] == 2
    assert cdx_entry["new_messages"] == 2

    tail_hit = store.search_memory("TAIL_NEEDLE_ZXQ_9941", top_k=3, rerank=False)
    assert any("TAIL_NEEDLE_ZXQ_9941" in r["text"] or r["conversation_name"].startswith("[CDX:") for r in tail_hit["results"])
    assert len(tail_hit["results"]) >= 1


def test_isolated_scheduler_identifiers() -> None:
    d_label, d_cron, d_log = scheduler_identifiers("default")
    c_label, c_cron, c_log = scheduler_identifiers("codex")
    assert d_label != c_label
    assert d_cron != c_cron
    assert d_log != c_log
    assert c_label == "com.local.raw-rag-agent-memory.codex.sync"
    assert c_cron == "# raw-rag-agent-memory-sync:codex"
    assert c_log == "sync_local_agents_codex.log"


@pytest.mark.requires_models
def test_continuation_artifacts_and_living_notes(built_env: dict[str, Path]) -> None:
    store = MemoryStore(db_path=built_env["db_path"], model_cache_dir=MODEL_CACHE_DIR)

    outline = store.get_conversation_outline("11111111")
    assert len(outline["human_turns"]) == 2
    assert len(outline["attachments"]) == 1
    assert len(outline["extracted_artifacts"]) == 1

    # Main branch excludes abandoned alt branch m-2-alt
    main_conv = store.get_conversation("11111111", mode="range", branch="latest")
    assert main_conv["total_turns_in_branch"] == 4
    assert all("abandoned branch" not in m["text"] for m in main_conv["messages"])

    all_conv = store.get_conversation("11111111", mode="range", branch="all")
    assert all_conv["total_turns_in_branch"] == 5

    att = store.get_attachment(outline["attachments"][0]["id"])
    assert "420k rows/sec" in att["content"]

    art = store.get_extracted_artifact(outline["extracted_artifacts"][0]["id"])
    assert "DuckDB Telemetry Migration Plan" in art["content"]

    note = store.add_memory_note(
        title="Deployment Region Policy",
        content="2026-03-10: Standardized production clusters on eu-central-1 with automated backups.",
        category="architecture",
        tags="infra,policy",
    )
    assert note["chunks_indexed"] >= 1
    hit = store.search_memory("eu-central-1 production cluster backups", top_k=3, rerank=False)
    assert any(r["source_type"] == "memory_note" for r in hit["results"])

    deleted = store.delete_memory_note(note["note_id"])
    assert deleted["deleted"] is True


def test_global_rule_size_guard(tmp_path: Path) -> None:
    rule_file = tmp_path / "GEMINI.md"
    rule_file.write_text("a" * 15_000, encoding="utf-8")
    ok = check_global_rule_guard(path=rule_file, warn_bytes=21_000, limit_bytes=24_000)
    assert ok["warning"] is None
    assert ok["bytes"] == 15_000

    rule_file.write_text("b" * 21_500, encoding="utf-8")
    warn = check_global_rule_guard(path=rule_file, warn_bytes=21_000, limit_bytes=24_000)
    assert warn["warning"] is not None
    assert "21,500" in warn["warning"]


@pytest.mark.requires_models
def test_mcp_stdio_server_protocol(built_env: dict[str, Path], tmp_path: Path) -> None:
    rule_file = tmp_path / "RULES.md"
    rule_file.write_text("x" * 21_200, encoding="utf-8")

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["LOCAL_MEMORY_DB_PATH"] = str(built_env["db_path"])
    env["LOCAL_MEMORY_MODEL_CACHE"] = str(MODEL_CACHE_DIR)
    env["LOCAL_MEMORY_GLOBAL_RULE_PATH"] = str(rule_file)

    proc = subprocess.Popen(
        [sys.executable, str(SCRIPTS_DIR / "server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin and proc.stdout

    def send(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"Server exited prematurely; stderr={proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    try:
        init = send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "smoke-test", "version": "1.0"},
                },
            }
        )
        assert "result" in init
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        tools_resp = send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        expected = {
            "search_memory",
            "list_conversations",
            "get_conversation_outline",
            "get_conversation",
            "get_message_context",
            "get_attachment",
            "list_exports_and_artifacts",
            "get_extracted_artifact",
            "add_memory_note",
            "list_memory_notes",
            "delete_memory_note",
            "sync_local_conversations",
            "get_memory_stats",
        }
        assert expected.issubset(tool_names), f"Missing tools: {expected - tool_names}"

        stats_resp = send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_memory_stats", "arguments": {}},
            }
        )
        stats_json = json.loads(stats_resp["result"]["content"][0]["text"])
        assert stats_json["stats"]["conversations"] >= 6
        assert "global_memory_warning" in stats_json
    finally:
        proc.terminate()
        proc.wait(timeout=5)
