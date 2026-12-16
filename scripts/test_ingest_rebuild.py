"""Regression coverage for rebuilding a disposable memory database."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from ingest import build_database, init_db


class FakeEmbedder:
    def __init__(self, model_name, **kwargs):
        self.value = 1 if model_name == "old" else 2

    def embed_passages(self, passages, **kwargs):
        return np.full((len(passages), 2), self.value, dtype=np.float32)

    def embed_query(self, query):
        return np.full(2, self.value, dtype=np.float32)


def seed(db_path: Path):
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        for cid, name, summary in (
            ("synced", "[CDX:work] Local", "codex conversation | workspace=work | id=synced"),
            ("rescued", "Rescued", "Imported from rescued session HAR + companion transcript"),
        ):
            conn.execute("INSERT INTO conversations(uuid, short_id, name, summary) VALUES (?, ?, ?, ?)", (cid, cid[:8], name, summary))
            conn.execute("INSERT INTO messages(uuid, conversation_uuid, seq_index, sender, text_clean) VALUES (?, ?, 0, 'human', ?)", (cid + '-msg', cid, name))
            conn.execute("INSERT INTO attachments(conversation_uuid, message_uuid, seq_index, file_name, extracted_content) VALUES (?, ?, 0, 'note.txt', ?)", (cid, cid + '-msg', name))
            conn.execute("INSERT INTO chunks(source_type, source_id, conversation_uuid, text, fts_tokens, embedding) VALUES ('message', ?, ?, ?, ?, X'0000803F0000803F')", (cid + '-msg', cid, name, name))
            aid = conn.execute("SELECT id FROM attachments WHERE conversation_uuid = ?", (cid,)).fetchone()[0]
            conn.execute("INSERT INTO chunks(source_type, source_id, conversation_uuid, text, fts_tokens) VALUES ('attachment', ?, ?, ?, ?)", (str(aid), cid, name + ' attachment', name))
            artifact_id = conn.execute("INSERT INTO extracted_artifacts(conversation_uuid, message_uuid, tool_name, title, content) VALUES (?, ?, 'tool', 'artifact', ?)", (cid, cid + '-msg', name)).lastrowid
            conn.execute("INSERT INTO chunks(source_type, source_id, conversation_uuid, text, fts_tokens) VALUES ('extracted_artifact', ?, ?, ?, ?)", (str(artifact_id), cid, name + ' artifact', name))
        conn.execute("INSERT INTO meta(key, value) VALUES ('local_agents_sync_state', ?)", (json.dumps({"synced": "signature"}),))
        conn.execute("INSERT INTO meta(key, value) VALUES ('last_local_sync', 'yesterday')")
        conn.execute("INSERT INTO memory_notes(title, content, created_at, updated_at) VALUES ('Keep', 'note body', 'today', 'today')")


def test_failed_rebuild_keeps_committed_rows(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    with pytest.raises(FileNotFoundError):
        build_database(db_path=db_path, export_dir=tmp_path / "missing", skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 2


def test_rebuild_preserves_other_sources_and_reembeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr("ingest.EmbeddingEngine", FakeEmbedder)
    build_database(db_path=db_path, export_dir=export, embed_model="new")
    build_database(db_path=db_path, export_dir=export, embed_model="new")
    with sqlite3.connect(db_path) as conn:
        assert {r[0] for r in conn.execute("SELECT uuid FROM conversations")} == {"synced", "rescued"}
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM extracted_artifacts").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1
        assert conn.execute("SELECT value FROM meta WHERE key='last_local_sync'").fetchone()[0] == "yesterday"
        assert json.loads(conn.execute("SELECT value FROM meta WHERE key='local_agents_sync_state'").fetchone()[0]) == {"synced": "signature"}
        rows = conn.execute("SELECT text, embedding FROM chunks WHERE source_type='message'").fetchall()
        assert {r[0] for r in rows} == {"[CDX:work] Local", "Rescued"}
        assert all(np.array_equal(np.frombuffer(r[1], dtype=np.float32), [2, 2]) for r in rows)
        assert conn.execute("SELECT COUNT(*) FROM chunks c JOIN attachments a ON a.id = CAST(c.source_id AS INTEGER) AND a.conversation_uuid = c.conversation_uuid WHERE c.source_type='attachment'").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunks c JOIN extracted_artifacts a ON a.id = CAST(c.source_id AS INTEGER) AND a.conversation_uuid = c.conversation_uuid WHERE c.source_type='extracted_artifact'").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'Rescued'").fetchone()[0] >= 1


def test_rebuild_with_nonempty_export_preserves_local_history_without_id_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    message_cols = (
        "uuid, conversation_uuid, parent_message_uuid, seq_index, "
        "is_main_branch, main_turn_index, sender, created_at, updated_at, "
        "text_clean, thinking, tool_summary, files_json"
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE messages
            SET parent_message_uuid = 'root-parent',
                is_main_branch = 0,
                main_turn_index = 7,
                created_at = '2026-01-02T03:04:05Z',
                updated_at = '2026-01-02T03:05:06Z',
                thinking = 'preserved reasoning',
                tool_summary = '[{"name":"read_file"}]',
                files_json = '["notes.md"]'
            WHERE uuid = 'synced-msg'
            """
        )
        expected_preserved_messages = conn.execute(
            f"SELECT {message_cols} FROM messages ORDER BY id"
        ).fetchall()
    export = tmp_path / "export"
    export.mkdir()
    exported_conversations = [
        {
            "uuid": "exported-conv",
            "name": "Exported Session",
            "summary": "Claude web export",
            "created_at": "2026-01-01T10:00:00Z",
            "updated_at": "2026-01-01T10:05:00Z",
            "chat_messages": [
                {
                    "uuid": "exp-msg-1",
                    "parent_message_uuid": None,
                    "sender": "human",
                    "created_at": "2026-01-01T10:00:00Z",
                    "updated_at": "2026-01-01T10:00:00Z",
                    "content": [{"type": "text", "text": "Please review the exported design document."}],
                    "attachments": [
                        {
                            "file_name": "design.md",
                            "file_type": "text/markdown",
                            "file_size": 128,
                            "extracted_content": "Exported attachment content for rebuild verification.",
                        }
                    ],
                },
                {
                    "uuid": "exp-msg-2",
                    "parent_message_uuid": "exp-msg-1",
                    "sender": "assistant",
                    "created_at": "2026-01-01T10:05:00Z",
                    "updated_at": "2026-01-01T10:05:00Z",
                    "content": [
                        {"type": "text", "text": "Here is the generated specification artifact."},
                        {
                            "type": "tool_use",
                            "name": "create_file",
                            "input": {
                                "path": "docs/spec.md",
                                "file_text": "Exported artifact specification body " + ("detail " * 15),
                            },
                        },
                    ],
                },
            ],
        }
    ]
    (export / "conversations.json").write_text(json.dumps(exported_conversations), encoding="utf-8")
    monkeypatch.setattr("ingest.EmbeddingEngine", FakeEmbedder)

    build_database(db_path=db_path, export_dir=export, embed_model="new")
    build_database(db_path=db_path, export_dir=export, embed_model="new")

    with sqlite3.connect(db_path) as conn:
        assert {r[0] for r in conn.execute("SELECT uuid FROM conversations")} == {
            "exported-conv",
            "synced",
            "rescued",
        }
        messages = conn.execute(
            "SELECT uuid, conversation_uuid, parent_message_uuid, seq_index, sender, text_clean FROM messages ORDER BY id"
        ).fetchall()
        assert len(messages) == 4
        assert {r[0] for r in messages} == {"exp-msg-1", "exp-msg-2", "synced-msg", "rescued-msg"}
        restored_preserved_messages = conn.execute(
            f"SELECT {message_cols} FROM messages WHERE conversation_uuid IN ('synced', 'rescued') ORDER BY id"
        ).fetchall()
        assert restored_preserved_messages == expected_preserved_messages
        assert conn.execute(
            "SELECT COUNT(*) FROM messages m JOIN conversations c ON c.uuid = m.conversation_uuid"
        ).fetchone()[0] == 4

        assert conn.execute(
            "SELECT COUNT(*) FROM attachments a JOIN messages m ON m.uuid = a.message_uuid AND m.conversation_uuid = a.conversation_uuid"
        ).fetchone()[0] == 3
        assert conn.execute(
            "SELECT COUNT(*) FROM extracted_artifacts a JOIN messages m ON m.uuid = a.message_uuid AND m.conversation_uuid = a.conversation_uuid"
        ).fetchone()[0] == 3

        assert conn.execute(
            "SELECT COUNT(*) FROM chunks c JOIN messages m ON m.uuid = c.source_id AND m.conversation_uuid = c.conversation_uuid WHERE c.source_type='message'"
        ).fetchone()[0] == 4
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks c JOIN attachments a ON a.id = CAST(c.source_id AS INTEGER) AND a.conversation_uuid = c.conversation_uuid WHERE c.source_type='attachment'"
        ).fetchone()[0] == 3
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks c JOIN extracted_artifacts a ON a.id = CAST(c.source_id AS INTEGER) AND a.conversation_uuid = c.conversation_uuid WHERE c.source_type='extracted_artifact'"
        ).fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1

        chunk_embeddings = conn.execute("SELECT embedding FROM chunks").fetchall()
        assert len(chunk_embeddings) == 11
        assert all(np.array_equal(np.frombuffer(r[0], dtype=np.float32), [2, 2]) for r in chunk_embeddings)

        for term in ("exported", "verification", "specification", "Local", "Rescued"):
            assert conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (term,)
            ).fetchone()[0] >= 1

        stats = json.loads(conn.execute("SELECT value FROM meta WHERE key='stats_json'").fetchone()[0])
        assert stats["conversations"] == 3
        assert stats["messages"] == 4
        assert stats["attachments"] == 3
        assert stats["extracted_artifacts"] == 3


def test_embedding_failure_rolls_back_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations.json").write_text("[]", encoding="utf-8")

    class BrokenEmbedder(FakeEmbedder):
        def embed_passages(self, passages, **kwargs):
            raise RuntimeError("embedding failed")

    monkeypatch.setattr("ingest.EmbeddingEngine", BrokenEmbedder)
    with pytest.raises(RuntimeError, match="embedding failed"):
        build_database(db_path=db_path, export_dir=export, embed_model="new")
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 6
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1


def test_note_committed_just_before_write_lock_survives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    original_connect = sqlite3.connect
    inserted = False

    class ConcurrentNoteConnection(sqlite3.Connection):
        def executescript(self, script):
            nonlocal inserted
            if not inserted and "DROP TABLE IF EXISTS memory_notes" in script:
                inserted = True
                with original_connect(db_path) as writer:
                    writer.execute("INSERT INTO memory_notes(title, content, created_at, updated_at) VALUES ('Concurrent', 'new note', 'today', 'today')")
            return super().executescript(script)

    monkeypatch.setattr("ingest.sqlite3.connect", lambda path: original_connect(path, factory=ConcurrentNoteConnection))
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    assert inserted
    with original_connect(db_path) as conn:
        assert {row[0] for row in conn.execute("SELECT title FROM memory_notes")} == {"Keep", "Concurrent"}


def test_note_snapshot_read_error_aborts_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    original_connect = sqlite3.connect

    class FailingNoteConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            if "SELECT * FROM memory_notes" in sql:
                raise sqlite3.OperationalError("synthetic note read failure")
            return super().execute(sql, *args)

        def executescript(self, script):
            if "CREATE TEMP TABLE preserved_notes" in script:
                raise sqlite3.OperationalError("synthetic note read failure")
            return super().executescript(script)

    monkeypatch.setattr("ingest.sqlite3.connect", lambda path: original_connect(path, factory=FailingNoteConnection))
    with pytest.raises(sqlite3.OperationalError, match="synthetic note read failure"):
        build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with original_connect(db_path) as conn:
        assert conn.execute("SELECT title FROM memory_notes").fetchall() == [("Keep",)]


def test_init_db_does_not_commit_callers_transaction(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    seed(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO memory_notes(title, content, created_at, updated_at) VALUES ('Uncommitted', 'body', 'today', 'today')")
        with pytest.raises(sqlite3.ProgrammingError, match="active transaction"):
            init_db(conn)
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0] == 1
