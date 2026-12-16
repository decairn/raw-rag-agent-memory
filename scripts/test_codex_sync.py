"""Regression tests for Codex boilerplate filtering and cross-event deduplication (#26)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import sync_local_agents as sync_module
from ingest import build_database


class StubEmbedder:
    def __init__(self, **kwargs):
        pass

    def embed_passages(self, passages, **kwargs):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(passages), 1))


def _write_codex_session(root: Path, name: str, records: list[dict]) -> Path:
    path = root / "sessions" / "2026" / "04" / "10" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    return path


def _make_item(path: Path, conv_id: str = "11111111-2222-3333-4444-555555555555") -> dict:
    return {
        "platform": "codex",
        "prefix": "CDX",
        "conv_id": conv_id,
        "title": "",
        "workspace": "codex",
        "path": path,
        "sig": {"file": path.name, "mtime_ns": path.stat().st_mtime_ns, "size": path.stat().st_size},
    }


def test_boilerplate_user_blocks_filtered_and_real_title_used(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sync_module, "EmbeddingEngine", StubEmbedder)
    codex_dir = tmp_path / "codex"
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    records = [
        {
            "type": "session_meta",
            "timestamp": "2026-04-10T10:00:00Z",
            "payload": {"cwd": "/work/demo-repo"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "# AGENTS.md instructions for /work/demo-repo\n\n<INSTRUCTIONS>\nFollow strict style rules.\n</INSTRUCTIONS>",
                    },
                    {
                        "type": "input_text",
                        "text": "<environment_context>\n  <cwd>/work/demo-repo</cwd>\n</environment_context>",
                    },
                    {
                        "type": "input_text",
                        "text": "<skill>\n<name>tdd</name>\n<path>/skills/tdd/SKILL.md</path>\n</skill>",
                    },
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:02Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "<permissions instructions>Allow reads</permissions instructions>"},
                    {"type": "input_text", "text": "<collaboration_mode>default</collaboration_mode>"},
                    {"type": "input_text", "text": "<turn_aborted>interrupted</turn_aborted>"},
                    {"type": "input_text", "text": "<INSTRUCTIONS>standalone</INSTRUCTIONS>"},
                    {"type": "input_text", "text": "# AGENTS.md instructions for /work/demo-repo\n<INSTRUCTIONS>\nunclosed tail"},
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:05Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Fix the SQLite WAL lock contention bug."}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T10:00:10Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Switched the write path to BEGIN IMMEDIATE."}],
            },
        },
    ]
    path = _write_codex_session(codex_dir, "rollout-boilerplate", records)

    # Pure boilerplate-only session should produce 0 messages and 0 chunks
    boilerplate_only_path = _write_codex_session(codex_dir, "rollout-only-boilerplate", records[:3])
    only_msgs, _ = sync_module.parse_codex_item(_make_item(boilerplate_only_path))
    assert only_msgs == []

    msgs, _ = sync_module.parse_codex_item(_make_item(path))
    assert len(msgs) == 2
    assert msgs[0]["sender"] == "human"
    assert msgs[0]["text_clean"] == "Fix the SQLite WAL lock contention bug."
    assert msgs[1]["sender"] == "assistant"

    res = sync_module.sync_local_agents(
        db_path=db_path,
        platforms="codex",
        codex_dir=codex_dir,
        quiet=True,
    )
    assert res["synced_count"] == 1
    synced_name = res["synced"][0]["name"]
    assert synced_name == "[CDX:demo-repo] Fix the SQLite WAL lock contention bug."
    assert "# AGENTS.md" not in synced_name
    assert "<environment_context>" not in synced_name

    with sqlite3.connect(db_path) as conn:
        chunk_texts = [row[0] for row in conn.execute("SELECT text FROM chunks")]
    assert len(chunk_texts) == 2
    assert all("Follow strict style rules" not in t for t in chunk_texts)
    assert all("<environment_context>" not in t for t in chunk_texts)
    assert all("<skill>" not in t for t in chunk_texts)


def test_mixed_boilerplate_and_real_prompt_keeps_only_real_prompt(tmp_path: Path) -> None:
    codex_dir = tmp_path / "codex"
    records = [
        {
            "type": "response_item",
            "timestamp": "2026-04-10T11:00:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "# AGENTS.md instructions for /repo\n\n<INSTRUCTIONS>\nBoilerplate block.\n</INSTRUCTIONS>",
                    },
                    {"type": "input_text", "text": "Refactor the retry loop in worker.py."},
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T11:01:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": "<environment_context>\n  <shell>pwsh</shell>\n</environment_context>\n<skill>meta</skill>\nReal question about indexing.",
            },
        },
    ]
    path = _write_codex_session(codex_dir, "rollout-mixed", records)
    msgs, _ = sync_module.parse_codex_item(_make_item(path))

    assert [m["text_clean"] for m in msgs] == [
        "Refactor the retry loop in worker.py.",
        "Real question about indexing.",
    ]


def test_assistant_quotes_and_mid_sentence_user_mentions_preserved(tmp_path: Path) -> None:
    codex_dir = tmp_path / "codex"
    user_mid = "Please update AGENTS.md and check if <skill>custom</skill> is referenced correctly."
    asst_quote = "# AGENTS.md instructions\n\n<INSTRUCTIONS>\nQuoted example.\n</INSTRUCTIONS>\n<skill>quoted</skill>"
    records = [
        {
            "type": "response_item",
            "timestamp": "2026-04-10T12:00:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": user_mid}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T12:00:05Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": asst_quote}],
            },
        },
    ]
    path = _write_codex_session(codex_dir, "rollout-preserve", records)
    msgs, _ = sync_module.parse_codex_item(_make_item(path))

    assert len(msgs) == 2
    assert msgs[0]["text_clean"] == user_mid
    assert msgs[1]["text_clean"] == asst_quote


def test_cross_event_echoes_deduplicated_but_repeated_same_source_turn_kept(tmp_path: Path) -> None:
    codex_dir = tmp_path / "codex"
    records = [
        # Turn 1: user via response_item, then assistant intervenes, then user echo via event_msg
        {
            "type": "response_item",
            "timestamp": "2026-04-10T13:00:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "continue"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T13:00:01Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Finished step 1."}],
            },
        },
        {
            "type": "event_msg",
            "timestamp": "2026-04-10T13:00:02Z",
            "payload": {"type": "user_message", "message": "continue"},
        },
        # Intervening user turn 2 legitimately repeats "continue" via response_item
        {
            "type": "response_item",
            "timestamp": "2026-04-10T13:00:03Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "continue"}],
            },
        },
        # Non-adjacent assistant echo from turn 1 arriving via event_msg after user turn 2
        {
            "type": "event_msg",
            "timestamp": "2026-04-10T13:00:04Z",
            "payload": {"type": "agent_message", "message": "Finished step 1."},
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-10T13:00:05Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Finished step 2."}],
            },
        },
    ]
    path = _write_codex_session(codex_dir, "rollout-dedup", records)
    msgs, _ = sync_module.parse_codex_item(_make_item(path))

    assert [(m["sender"], m["text_clean"]) for m in msgs] == [
        ("human", "continue"),
        ("assistant", "Finished step 1."),
        ("human", "continue"),
        ("assistant", "Finished step 2."),
    ]
