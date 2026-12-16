"""Regression tests verifying embeddings run outside SQLite write locks (#30)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import ingest
import ingest_har


def _write_export_dir(export_dir: Path) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_conversations = [
        {
            "uuid": "exported-conv-30",
            "name": "Exported Locking Session",
            "summary": "Claude web export",
            "created_at": "2026-04-01T10:00:00Z",
            "updated_at": "2026-04-01T10:05:00Z",
            "chat_messages": [
                {
                    "uuid": "exp-msg-1",
                    "parent_message_uuid": None,
                    "sender": "human",
                    "created_at": "2026-04-01T10:00:00Z",
                    "updated_at": "2026-04-01T10:00:00Z",
                    "content": [{"type": "text", "text": "Exported user prompt for lock testing."}],
                },
                {
                    "uuid": "exp-msg-2",
                    "parent_message_uuid": "exp-msg-1",
                    "sender": "assistant",
                    "created_at": "2026-04-01T10:05:00Z",
                    "updated_at": "2026-04-01T10:05:00Z",
                    "content": [{"type": "text", "text": "Exported assistant answer for lock testing."}],
                },
            ],
        }
    ]
    (export_dir / "conversations.json").write_text(
        json.dumps(exported_conversations), encoding="utf-8"
    )


def _seed_db_with_note_and_preserved_chat(db_path: Path) -> None:
    ingest.build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conversations(uuid, short_id, name, summary)
            VALUES ('synced-local-1', 'synced-l', '[CDX:work] Local Session', 'codex conversation | workspace=work | id=synced-local-1')
            """
        )
        conn.execute(
            """
            INSERT INTO messages(uuid, conversation_uuid, seq_index, sender, text_clean)
            VALUES ('synced-msg-1', 'synced-local-1', 0, 'human', 'Preserved local conversation content')
            """
        )
        conn.execute(
            """
            INSERT INTO chunks(source_type, source_id, conversation_uuid, text, fts_tokens)
            VALUES ('message', 'synced-msg-1', 'synced-local-1', 'Preserved local conversation content', 'preserved local conversation content')
            """
        )
        conn.execute(
            """
            INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
            VALUES ('Keep', 'general', '', 'Keep note body before rebuild', 'agent', '2026-04-01T00:00:00Z', '2026-04-01T00:00:00Z')
            """
        )


def _write_har(path: Path, events: list[dict]) -> None:
    payload = {
        "log": {
            "entries": [
                {
                    "request": {"url": "https://claude.ai/v1/sessions/cse_test/events"},
                    "response": {"content": {"text": json.dumps({"data": events})}},
                }
            ]
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _har_event(seq: int, role: str, text: str, *, artifact: bool = False) -> dict:
    content: list[dict] = [{"type": "text", "text": text}]
    if artifact:
        content.append(
            {
                "type": "tool_use",
                "name": "Write",
                "input": {
                    "file_path": "docs/plan.md",
                    "content": "Recovered architecture plan details " * 10,
                },
            }
        )
    return {
        "sequence_num": seq,
        "event_id": f"har-ev-{seq}",
        "event_type": role,
        "created_at": f"2026-04-02T10:0{seq}:00Z",
        "payload": {"message": {"content": content}},
    }


def test_build_database_allows_concurrent_writer_during_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    export_dir = tmp_path / "export"
    _seed_db_with_note_and_preserved_chat(db_path)
    _write_export_dir(export_dir)

    inserted = False

    class ConcurrentWriterEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            nonlocal inserted
            if not inserted:
                inserted = True
                with sqlite3.connect(db_path, timeout=0.05) as writer:
                    writer.execute(
                        """
                        INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
                        VALUES ('DuringRebuild', 'ops', 'concurrent', 'Written concurrently during ONNX embedding', 'agent', '2026-04-01T12:00:00Z', '2026-04-01T12:00:00Z')
                        """
                    )
            return np.full((len(passages), 4), 0.5, dtype=np.float32)

        def embed_query(self, query):
            return np.full(4, 0.5, dtype=np.float32)

    monkeypatch.setattr(ingest, "EmbeddingEngine", ConcurrentWriterEmbedder)

    stats = ingest.build_database(
        db_path=db_path,
        export_dir=export_dir,
        embed_model="stub-model",
    )

    assert inserted is True
    assert stats["restored_notes"] == 2
    assert stats["conversations"] == 2

    with sqlite3.connect(db_path) as conn:
        note_titles = {row[0] for row in conn.execute("SELECT title FROM memory_notes")}
        assert note_titles == {"Keep", "DuringRebuild"}

        conv_ids = {row[0] for row in conn.execute("SELECT uuid FROM conversations")}
        assert conv_ids == {"exported-conv-30", "synced-local-1"}

        note_chunks = conn.execute(
            "SELECT title, text, embedding FROM chunks WHERE source_type = 'memory_note'"
        ).fetchall()
        assert {row[0] for row in note_chunks} == {"Keep", "DuringRebuild"}
        assert all(row[2] is not None and len(row[2]) == 4 * 4 for row in note_chunks)

        all_chunks = conn.execute("SELECT embedding FROM chunks").fetchall()
        assert len(all_chunks) == 5  # 2 exported + 1 preserved + 2 notes
        assert all(row[0] is not None and len(row[0]) == 4 * 4 for row in all_chunks)

        assert conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'concurrently'"
        ).fetchone()[0] >= 1
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_dim'"
        ).fetchone()[0] == "4"


def test_build_database_init_empty_allows_concurrent_writer_during_embed_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    ingest.build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    inserted = False

    class QueryPhaseWriterEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            return np.full((len(passages), 3), 1.0, dtype=np.float32)

        def embed_query(self, query):
            nonlocal inserted
            if not inserted:
                inserted = True
                with sqlite3.connect(db_path, timeout=0.05) as writer:
                    writer.execute(
                        """
                        INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
                        VALUES ('DuringInitEmpty', 'general', '', 'Arrived during embed_query', 'agent', '2026-04-01T12:00:00Z', '2026-04-01T12:00:00Z')
                        """
                    )
            return np.full(3, 1.0, dtype=np.float32)

    monkeypatch.setattr(ingest, "EmbeddingEngine", QueryPhaseWriterEmbedder)
    stats = ingest.build_database(db_path=db_path, init_empty=True, embed_model="stub-model")

    assert inserted is True
    assert stats["restored_notes"] == 1
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT title, embedding FROM chunks WHERE source_type = 'memory_note'"
        ).fetchone()
        assert row is not None
        assert row[0] == "DuringInitEmpty"
        assert row[1] is not None and len(row[1]) == 3 * 4
        assert conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()[0] == "3"


def test_merge_supplement_chat_allows_concurrent_writer_during_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    ingest.build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    har_path = tmp_path / "session.har"
    txt_path = tmp_path / "transcript.txt"
    txt_path.write_text("Companion rescued transcript text", encoding="utf-8")
    _write_har(
        har_path,
        [
            _har_event(1, "user", "Rescued prompt during concurrent write test"),
            _har_event(2, "assistant", "Rescued answer with artifact", artifact=True),
        ],
    )

    inserted = False

    class ConcurrentWriterEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            nonlocal inserted
            if not inserted:
                inserted = True
                with sqlite3.connect(db_path, timeout=0.05) as writer:
                    writer.execute(
                        """
                        INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
                        VALUES ('DuringHarMerge', 'ops', '', 'Concurrent note while HAR embeds', 'agent', '2026-04-02T11:00:00Z', '2026-04-02T11:00:00Z')
                        """
                    )
            return np.full((len(passages), 4), 0.25, dtype=np.float32)

    monkeypatch.setattr(ingest_har, "EmbeddingEngine", ConcurrentWriterEmbedder)

    conv_uuid = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    result = ingest_har.merge_supplement_chat(
        db_path=db_path,
        conv_uuid=conv_uuid,
        name="Rescued Lock Test",
        har_paths=[har_path],
        txt_paths=[txt_path],
    )

    assert inserted is True
    assert result["chunks"] == 4  # 2 messages + 1 txt attachment + 1 artifact
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT title FROM memory_notes"
        ).fetchall() == [("DuringHarMerge",)]
        har_chunks = conn.execute(
            "SELECT source_type, embedding FROM chunks WHERE conversation_uuid = ?",
            (conv_uuid,),
        ).fetchall()
        assert len(har_chunks) == 4
        assert {r[0] for r in har_chunks} == {"message", "attachment", "extracted_artifact"}
        assert all(r[1] is not None and len(r[1]) == 4 * 4 for r in har_chunks)
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'Rescued'"
        ).fetchone()[0] >= 1


def test_merge_supplement_chat_rejects_index_rebuild_during_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    ingest.build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    har_path = tmp_path / "session.har"
    _write_har(har_path, [_har_event(1, "user", "Should be rejected after rebuild")])

    class RebuildingEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            with sqlite3.connect(db_path, timeout=0.05) as writer:
                writer.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('built_at', '2099-01-01T00:00:00Z')"
                )
            return np.full((len(passages), 4), 0.5, dtype=np.float32)

    monkeypatch.setattr(ingest_har, "EmbeddingEngine", RebuildingEmbedder)

    conv_uuid = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    with pytest.raises(RuntimeError, match="Embedding index changed"):
        ingest_har.merge_supplement_chat(
            db_path=db_path,
            conv_uuid=conv_uuid,
            name="Rejected Merge",
            har_paths=[har_path],
            txt_paths=[],
        )

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_build_database_concurrent_preserved_conversation_during_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    export_dir = tmp_path / "export"
    _seed_db_with_note_and_preserved_chat(db_path)
    _write_export_dir(export_dir)

    inserted = False

    class ConcurrentConvEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            nonlocal inserted
            if not inserted:
                inserted = True
                with sqlite3.connect(db_path, timeout=0.05) as writer:
                    writer.execute(
                        """
                        INSERT INTO conversations(uuid, short_id, name, summary)
                        VALUES ('synced-local-2', 'synced-2', '[CDX:work] Concurrent Chat', 'codex conversation | workspace=work | id=synced-local-2')
                        """
                    )
                    writer.execute(
                        """
                        INSERT INTO messages(uuid, conversation_uuid, seq_index, sender, text_clean)
                        VALUES ('synced-msg-2', 'synced-local-2', 0, 'human', 'Arrived during rebuild embedding')
                        """
                    )
                    writer.execute(
                        """
                        INSERT INTO chunks(source_type, source_id, conversation_uuid, text, fts_tokens)
                        VALUES ('message', 'synced-msg-2', 'synced-local-2', 'Arrived during rebuild embedding', 'arrived during rebuild embedding')
                        """
                    )
            return np.full((len(passages), 4), 0.75, dtype=np.float32)

        def embed_query(self, query):
            return np.full(4, 0.75, dtype=np.float32)

    monkeypatch.setattr(ingest, "EmbeddingEngine", ConcurrentConvEmbedder)
    stats = ingest.build_database(db_path=db_path, export_dir=export_dir, embed_model="stub-model")

    assert inserted is True
    assert stats["conversations"] == 3
    with sqlite3.connect(db_path) as conn:
        assert {r[0] for r in conn.execute("SELECT uuid FROM conversations")} == {
            "exported-conv-30",
            "synced-local-1",
            "synced-local-2",
        }
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE conversation_uuid = 'synced-local-2'"
        ).fetchone()
        assert row is not None and row[0] is not None and len(row[0]) == 4 * 4


def test_build_database_aborts_cleanly_after_repeated_concurrent_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed_db_with_note_and_preserved_chat(db_path)
    counter = 0

    class AlwaysMutatingEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            nonlocal counter
            counter += 1
            with sqlite3.connect(db_path, timeout=0.05) as writer:
                writer.execute(
                    """
                    INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
                    VALUES (?, 'ops', '', ?, 'agent', '2026-04-01T12:00:00Z', '2026-04-01T12:00:00Z')
                    """,
                    (f"Concurrent-{counter}", f"Mutated body {counter}"),
                )
            return np.full((len(passages), 4), 0.5, dtype=np.float32)

        def embed_query(self, query):
            return np.full(4, 0.5, dtype=np.float32)

    monkeypatch.setattr(ingest, "EmbeddingEngine", AlwaysMutatingEmbedder)
    with pytest.raises(RuntimeError, match="changed repeatedly"):
        ingest.build_database(db_path=db_path, init_empty=True, embed_model="stub-model")

    with sqlite3.connect(db_path) as conn:
        titles = {r[0] for r in conn.execute("SELECT title FROM memory_notes")}
        assert "Keep" in titles
        assert len(titles) == 1 + counter


def test_merge_supplement_chat_handles_concurrent_overlapping_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    ingest.build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    har_path = tmp_path / "session.har"
    _write_har(
        har_path,
        [
            _har_event(1, "user", "First concurrent message"),
            _har_event(2, "assistant", "Second concurrent message"),
        ],
    )
    conv_uuid = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    inserted = False

    class OverlappingWriterEmbedder:
        def __init__(self, **kwargs):
            pass

        def embed_passages(self, passages, **kwargs):
            nonlocal inserted
            if not inserted:
                inserted = True
                with sqlite3.connect(db_path, timeout=0.05) as writer:
                    writer.execute(
                        """
                        INSERT INTO conversations(uuid, short_id, name, summary)
                        VALUES (?, ?, 'Rescued Overlap', 'Imported from rescued session HAR + companion transcript')
                        """,
                        (conv_uuid, conv_uuid[:8]),
                    )
                    writer.execute(
                        """
                        INSERT INTO messages(
                            uuid, conversation_uuid, parent_message_uuid, seq_index,
                            is_main_branch, main_turn_index, sender, created_at, updated_at,
                            text_clean, thinking, tool_summary, files_json
                        ) VALUES ('har-ev-1', ?, NULL, 0, 1, 1, 'human', '2026-04-02T10:01:00Z', '2026-04-02T10:01:00Z', 'First concurrent message', '', '[]', '[]')
                        """,
                        (conv_uuid,),
                    )
            return np.full((len(passages), 4), 0.5, dtype=np.float32)

    monkeypatch.setattr(ingest_har, "EmbeddingEngine", OverlappingWriterEmbedder)
    res = ingest_har.merge_supplement_chat(
        db_path=db_path,
        conv_uuid=conv_uuid,
        name="Rescued Overlap",
        har_paths=[har_path],
        txt_paths=[],
    )

    assert inserted is True
    assert res["messages"] == 2
    assert res["chunks"] == 1  # Only har-ev-2 was newly inserted during publish
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT uuid, main_turn_index FROM messages WHERE conversation_uuid = ? ORDER BY seq_index",
            (conv_uuid,),
        ).fetchall()
        assert rows == [("har-ev-1", 1), ("har-ev-2", 2)]
        chunks = conn.execute(
            "SELECT message_uuid, message_index, embedding FROM chunks WHERE conversation_uuid = ?",
            (conv_uuid,),
        ).fetchall()
        assert len(chunks) == 1
        assert chunks[0][0] == "har-ev-2"
        assert chunks[0][1] == 2
        assert chunks[0][2] is not None and len(chunks[0][2]) == 4 * 4

