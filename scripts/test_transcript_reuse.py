"""Regression checks for local transcript preparation and publication."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import sync_local_agents as sync_module
from ingest import build_database


def _write_codex(root: Path, name: str, turns: list[str]) -> Path:
    path = root / "sessions" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for index, text in enumerate(turns):
            role = "user" if index % 2 == 0 else "assistant"
            stream.write(json.dumps({"role": role, "content": text,
                                     "timestamp": f"2026-03-03T14:{index:02d}:00Z"}) + "\n")
    return path


def _sync(db: Path, root: Path, **kwargs):
    return sync_module.sync_local_agents(db_path=db, codex_dir=root, platforms="codex",
                                         quiet=True, **kwargs)


class CountingEmbedder:
    inputs: list[str] = []
    during_embed = None

    def __init__(self, **kwargs):
        pass

    def embed_passages(self, passages, **kwargs):
        self.inputs.extend(passages)
        if type(self).during_embed:
            type(self).during_embed()
        return np.tile(np.array([1, 0], dtype=np.float32), (len(passages), 1))


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "memory.db"
    root = tmp_path / "codex"
    build_database(db_path=db, init_empty=True, skip_embeddings=True)
    CountingEmbedder.inputs = []
    CountingEmbedder.during_embed = None
    monkeypatch.setattr(sync_module, "EmbeddingEngine", CountingEmbedder)
    return db, root


def test_changed_earlier_turn_reuses_unchanged_embedding_inputs(env):
    db, root = env
    path = _write_codex(root, "first", ["Fixed title", "A" * 1800, "Question", "B" * 1800])
    _sync(db, root)
    first_count = len(CountingEmbedder.inputs)
    assert first_count > 4
    with sqlite3.connect(db) as conn:
        original_rows = conn.execute("SELECT text, embedding FROM chunks WHERE source_type = 'message' ORDER BY message_index, id").fetchall()
    CountingEmbedder.inputs = []
    _write_codex(root, "first", ["Fixed title", "C" * 1800, "Question", "B" * 1800])
    result = _sync(db, root)
    assert result["synced"][0]["sync_mode"] == "incremental_append"
    assert len(CountingEmbedder.inputs) == 2  # Changed turn only; prior path embedded 7 suffix chunks.
    assert all("B" * 100 not in text for text in CountingEmbedder.inputs)
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT text, embedding FROM chunks WHERE source_type = 'message' ORDER BY message_index, id").fetchall()
    assert len(rows) == len(original_rows)
    assert all(blob for _, blob in rows)
    assert path.exists()


def test_other_writer_can_commit_while_embedding(env):
    db, root = env
    _write_codex(root, "first", ["Fixed title", "A" * 1800])

    def write_note():
        with sqlite3.connect(db, timeout=0.05) as writer:
            writer.execute("INSERT INTO memory_notes(title, content, created_at, updated_at) VALUES ('other', 'note', 'now', 'now')")

    CountingEmbedder.during_embed = write_note
    _sync(db, root)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1


def test_force_reembeds_and_keeps_exact_chunk_input(env, monkeypatch):
    db, root = env
    monkeypatch.setattr(sync_module, "MAX_MSG_INDEX_CHARS", 5)
    _write_codex(root, "first", ["Title and hidden tail", "A" * 100])
    _sync(db, root)
    with sqlite3.connect(db) as conn:
        original = conn.execute("SELECT text FROM chunks ORDER BY id").fetchall()
    assert [text for (text,) in original] == CountingEmbedder.inputs
    assert [text.rsplit(": ", 1)[-1] for (text,) in original] == ["Title", "AAAAA"]
    CountingEmbedder.inputs = []
    result = _sync(db, root, force=True)
    assert result["synced"][0]["sync_mode"] == "full_rebuild"
    assert CountingEmbedder.inputs == [text for (text,) in original]


def test_changed_timestamp_updates_message_and_chunk_metadata(env):
    db, root = env
    path = _write_codex(root, "first", ["Title", "Answer"])
    _sync(db, root)
    lines = path.read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[1])
    second["timestamp"] = "2027-04-05T14:01:00Z"
    lines[1] = json.dumps(second)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    CountingEmbedder.inputs = []
    _sync(db, root)
    with sqlite3.connect(db) as conn:
        message = conn.execute("SELECT created_at FROM messages WHERE seq_index = 1").fetchone()[0]
        chunk = conn.execute("SELECT created_at, text FROM chunks WHERE message_index = 2").fetchone()
    assert message == second["timestamp"]
    assert chunk[0] == second["timestamp"]
    assert "(2027-04-05, assistant)" in chunk[1]
    assert CountingEmbedder.inputs == [chunk[1]]


def test_artifact_metadata_changes_rebuild_rows_and_dated_vectors(env, monkeypatch):
    db, _ = env
    item = {"platform": "antigravity", "prefix": "AGY", "conv_id": "artifact-conversation",
            "title": "Stable title", "workspace": "test", "sig": {"version": 1}}
    message = {"uuid": "first", "sender": "human", "created_at": "2026-03-03T10:00:00Z",
               "text_clean": "Prompt", "thinking": "", "tool_summary": []}
    artifact = {"file_path": "note.md", "title": "Note", "content": "Artifact body " * 20,
                "tool_name": "first tool", "created_at": "2026-03-03T10:00:00Z"}
    monkeypatch.setattr(sync_module, "discover_antigravity_chats", lambda unused: [item])
    monkeypatch.setattr(sync_module, "parse_antigravity_item", lambda unused: ([message], [artifact]))
    def sync():
        return sync_module.sync_local_agents(db_path=db, platforms="antigravity", quiet=True)
    sync()
    CountingEmbedder.inputs = []
    item["sig"] = {"version": 2}
    artifact["tool_name"] = "second tool"
    sync()
    assert CountingEmbedder.inputs == []
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT tool_name FROM extracted_artifacts").fetchone()[0] == "second tool"
    item["sig"] = {"version": 3}
    artifact["created_at"] = "2027-04-05T10:00:00Z"
    sync()
    with sqlite3.connect(db) as conn:
        art_row = conn.execute("SELECT message_uuid, created_at FROM extracted_artifacts").fetchone()
        chunk = conn.execute("SELECT message_uuid, created_at, text FROM chunks WHERE source_type = 'extracted_artifact'").fetchone()
    assert art_row == ("first", artifact["created_at"])
    assert chunk[:2] == art_row
    assert "(2027-04-05)" in chunk[2]
    assert CountingEmbedder.inputs == [chunk[2]]
    item["sig"] = {"version": 4}
    message["uuid"] = "new-first"
    sync()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT message_uuid FROM extracted_artifacts").fetchone()[0] == "new-first"


def test_failed_second_transcript_does_not_publish_first(env):
    db, root = env
    _write_codex(root, "a", ["First", "A" * 80])
    _write_codex(root, "b", ["Second", "B" * 80])
    def fail_second():
        if any("B" * 40 in text for text in CountingEmbedder.inputs):
            raise ValueError("embedding failure")
    CountingEmbedder.during_embed = fail_second
    with pytest.raises(ValueError, match="embedding failure"):
        _sync(db, root)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert conn.execute("SELECT value FROM meta WHERE key = ?", (sync_module.SYNC_STATE_KEY,)).fetchone() is None


def test_failed_publication_rolls_back_all_transcripts(env, monkeypatch):
    db, root = env
    _write_codex(root, "a", ["First", "A" * 80])
    _write_codex(root, "b", ["Second", "B" * 80])
    original = sync_module.upsert_synced_conversation
    calls = 0
    def fail_after_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("publication failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(sync_module, "upsert_synced_conversation", fail_after_first)
    with pytest.raises(ValueError, match="publication failure"):
        _sync(db, root)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert conn.execute("SELECT value FROM meta WHERE key = ?", (sync_module.SYNC_STATE_KEY,)).fetchone() is None


def test_rebuild_during_preparation_prevents_publication(env):
    db, root = env
    _write_codex(root, "first", ["Title", "A" * 80])
    def rebuild_metadata():
        with sqlite3.connect(db, timeout=0.05) as writer:
            writer.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('built_at', 'new index')")
    CountingEmbedder.during_embed = rebuild_metadata
    with pytest.raises(RuntimeError, match="Embedding index changed"):
        _sync(db, root)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
