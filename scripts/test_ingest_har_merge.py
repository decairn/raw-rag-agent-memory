"""Regression coverage for incremental rescued HAR imports."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingest_har
from ingest import SCHEMA_SQL


class StubEmbedder:
    def __init__(self, **kwargs):
        pass

    def embed_passages(self, passages, **kwargs):
        return np.ones((len(passages), 2), dtype=np.float32)


def _event(seq, role, text, *, artifact=False):
    content = [{"type": "text", "text": text}]
    if artifact:
        content.append({"type": "tool_use", "name": "Write", "input": {"file_path": "plan.md", "content": "Plan details " * 20}})
    return {"sequence_num": seq, "event_id": f"ev-{seq}", "event_type": role,
            "created_at": f"2026-01-01T00:0{seq}:00Z", "payload": {"message": {"content": content}}}


def _har(path, events):
    path.write_text(json.dumps({"log": {"entries": [{"request": {"url": "https://claude.ai/v1/sessions/cse_test/events"},
        "response": {"content": {"text": json.dumps({"data": events})}}}]}}), encoding="utf-8")


def test_partial_overlapping_repeated_import_preserves_records_and_search(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_har, "EmbeddingEngine", StubEmbedder)
    db = tmp_path / "memory.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA_SQL)
    first = tmp_path / "first.har"
    second = tmp_path / "second.har"
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Original transcript needle", encoding="utf-8")
    _har(first, [_event(1, "user", "Original prompt needle"), _event(2, "assistant", "Original answer needle", artifact=True)])
    _har(second, [_event(2, "assistant", "Original answer needle", artifact=True), _event(3, "user", "New prompt needle")])

    ingest_har.merge_supplement_chat(db, "conversation-1", "Rescue", [first], [transcript])
    ingest_har.merge_supplement_chat(db, "conversation-1", "Rescue", [second], [])
    ingest_har.merge_supplement_chat(db, "conversation-1", "Rescue", [second], [transcript])

    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT uuid FROM messages WHERE conversation_uuid = ? ORDER BY seq_index", ("conversation-1",)).fetchall() == [("ev-1",), ("ev-2",), ("ev-3",)]
        assert conn.execute("SELECT COUNT(*) FROM attachments WHERE conversation_uuid = ?", ("conversation-1",)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM extracted_artifacts WHERE conversation_uuid = ?", ("conversation-1",)).fetchone()[0] == 1
        for needle in ("Original prompt needle", "Original answer needle", "New prompt needle", "Original transcript needle", "Plan details"):
            assert conn.execute("SELECT COUNT(*) FROM chunks WHERE conversation_uuid = ? AND text LIKE ?", ("conversation-1", f"%{needle}%")).fetchone()[0] >= 1
        for term in ("Original", "New", "transcript", "Plan"):
            assert conn.execute("""SELECT COUNT(*) FROM chunks_fts JOIN chunks ON chunks.id = chunks_fts.rowid
                WHERE chunks.conversation_uuid = ? AND chunks_fts MATCH ?""", ("conversation-1", term)).fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE conversation_uuid = ?", ("conversation-1",)).fetchone()[0] == 5
        assert conn.execute("SELECT message_count, attachment_count, artifact_count FROM conversations WHERE uuid = ?", ("conversation-1",)).fetchone() == (3, 1, 1)


def test_earlier_page_and_adjacent_assistant_events_keep_stable_identities(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_har, "EmbeddingEngine", StubEmbedder)
    db = tmp_path / "memory.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA_SQL)
    later = tmp_path / "later.har"
    earlier = tmp_path / "earlier.har"
    _har(later, [_event(2, "assistant", "Middle answer"), _event(3, "assistant", "Final answer")])
    _har(earlier, [_event(1, "user", "Initial prompt"), _event(2, "assistant", "Middle answer")])
    ingest_har.merge_supplement_chat(db, "conversation-2", "Rescue", [later], [])
    ingest_har.merge_supplement_chat(db, "conversation-2", "Rescue", [earlier], [])
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT uuid, main_turn_index FROM messages WHERE conversation_uuid = ? ORDER BY seq_index", ("conversation-2",)).fetchall() == [("ev-1", 1), ("ev-2", 2), ("ev-3", 3)]
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE conversation_uuid = ? AND source_type = 'message'", ("conversation-2",)).fetchone()[0] == 3
