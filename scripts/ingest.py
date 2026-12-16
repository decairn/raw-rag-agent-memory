"""Ingest exported Claude archives (or initialize an empty local memory SQLite database)."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_env import configure_blas_threads

configure_blas_threads()

from config import (
    ARTIFACTS_JSON,
    CONVERSATIONS_JSON,
    CONVERSATIONS_ZIP,
    DATA_DIR,
    DB_PATH,
    DEFAULT_EMBED_MODEL,
    MAX_ARTIFACT_INDEX_CHARS,
    MEMORIES_DIR,
    MODEL_CACHE_DIR,
    PROJECTS_DIR,
)
from embeddings import EmbeddingEngine
from text_utils import (
    chunk_text,
    clean_message_content,
    extract_tool_artifacts,
    resolve_main_branch,
    tokenize_for_fts,
)

INDEXABLE_ARTIFACT_EXTS = {
    ".md", ".txt", ".tex", ".bib", ".rst", ".org", ".json", ".yaml", ".yml", ".py", ".r", ".jl", ""
}
MAX_ATTACHMENT_INDEX_CHARS = 80_000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    uuid TEXT PRIMARY KEY,
    short_id TEXT NOT NULL,
    name TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    message_count INTEGER NOT NULL DEFAULT 0,
    main_branch_count INTEGER NOT NULL DEFAULT 0,
    has_branches INTEGER NOT NULL DEFAULT 0,
    total_text_chars INTEGER NOT NULL DEFAULT 0,
    attachment_count INTEGER NOT NULL DEFAULT 0,
    artifact_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_conv_short ON conversations(short_id);
CREATE INDEX IF NOT EXISTS idx_conv_updated ON conversations(updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT UNIQUE NOT NULL,
    conversation_uuid TEXT NOT NULL,
    parent_message_uuid TEXT,
    seq_index INTEGER NOT NULL,
    is_main_branch INTEGER NOT NULL DEFAULT 1,
    main_turn_index INTEGER,
    sender TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    text_clean TEXT NOT NULL DEFAULT '',
    thinking TEXT NOT NULL DEFAULT '',
    tool_summary TEXT NOT NULL DEFAULT '[]',
    files_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (conversation_uuid) REFERENCES conversations(uuid)
);
CREATE INDEX IF NOT EXISTS idx_msg_conv_seq ON messages(conversation_uuid, seq_index);
CREATE INDEX IF NOT EXISTS idx_msg_conv_main ON messages(conversation_uuid, is_main_branch, main_turn_index);

CREATE TABLE IF NOT EXISTS attachments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_uuid TEXT NOT NULL,
    message_uuid TEXT NOT NULL,
    seq_index INTEGER NOT NULL,
    file_name TEXT NOT NULL DEFAULT '',
    file_type TEXT NOT NULL DEFAULT '',
    file_size INTEGER NOT NULL DEFAULT 0,
    extracted_content TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (conversation_uuid) REFERENCES conversations(uuid)
);
CREATE INDEX IF NOT EXISTS idx_att_conv ON attachments(conversation_uuid);
CREATE INDEX IF NOT EXISTS idx_att_msg ON attachments(message_uuid);

CREATE TABLE IF NOT EXISTS extracted_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_uuid TEXT NOT NULL,
    message_uuid TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    title TEXT NOT NULL,
    file_path TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    char_len INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (conversation_uuid) REFERENCES conversations(uuid)
);
CREATE INDEX IF NOT EXISTS idx_eart_conv ON extracted_artifacts(conversation_uuid);

CREATE TABLE IF NOT EXISTS claude_exports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_exports_kind ON claude_exports(kind);

CREATE TABLE IF NOT EXISTS memory_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    tags TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'agent',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL DEFAULT '',
    conversation_uuid TEXT NOT NULL DEFAULT '',
    conversation_name TEXT NOT NULL DEFAULT '',
    message_uuid TEXT NOT NULL DEFAULT '',
    message_index INTEGER,
    sender TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    fts_tokens TEXT NOT NULL DEFAULT '',
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_conv ON chunks(conversation_uuid);
CREATE INDEX IF NOT EXISTS idx_chunks_src ON chunks(source_type, source_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    conversation_name,
    fts_tokens,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, conversation_name, fts_tokens)
    VALUES (new.id, new.title, new.conversation_name, new.fts_tokens);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, conversation_name, fts_tokens)
    VALUES ('delete', old.id, old.title, old.conversation_name, old.fts_tokens);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, conversation_name, fts_tokens)
    VALUES ('delete', old.id, old.title, old.conversation_name, old.fts_tokens);
    INSERT INTO chunks_fts(rowid, title, conversation_name, fts_tokens)
    VALUES (new.id, new.title, new.conversation_name, new.fts_tokens);
END;
"""

# Triggers update generations in the same transaction as the indexed rows.
# Random tokens also distinguish a rebuilt database from its predecessor.
VECTOR_CACHE_SCHEMA_SQL = """
INSERT OR IGNORE INTO meta(key, value) VALUES
    ('vector_generation', hex(randomblob(16))),
    ('vector_filter_generation', hex(randomblob(16))),
    ('vector_rewrite_generation', hex(randomblob(16)));

DROP TRIGGER IF EXISTS chunks_vector_insert;
DROP TRIGGER IF EXISTS chunks_vector_delete;
DROP TRIGGER IF EXISTS chunks_vector_update;
DROP TRIGGER IF EXISTS chunks_vector_filter_update;

CREATE TRIGGER chunks_vector_insert AFTER INSERT ON chunks
WHEN new.embedding IS NOT NULL BEGIN
    UPDATE meta SET value = hex(randomblob(16)) WHERE key = 'vector_generation';
    UPDATE meta SET value = hex(randomblob(16))
    WHERE key = 'vector_rewrite_generation'
      AND EXISTS (SELECT 1 FROM chunks WHERE id > new.id AND embedding IS NOT NULL);
END;

CREATE TRIGGER chunks_vector_delete AFTER DELETE ON chunks
WHEN old.embedding IS NOT NULL BEGIN
    UPDATE meta SET value = hex(randomblob(16))
    WHERE key IN ('vector_generation', 'vector_rewrite_generation');
END;

CREATE TRIGGER chunks_vector_update AFTER UPDATE ON chunks
WHEN old.embedding IS NOT new.embedding OR (old.id != new.id AND new.embedding IS NOT NULL) BEGIN
    UPDATE meta SET value = hex(randomblob(16))
    WHERE key IN ('vector_generation', 'vector_rewrite_generation');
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


def refresh_meta_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    stats = {
        "conversations": conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
        "messages": conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
        "branched_conversations": conn.execute(
            "SELECT COUNT(*) FROM conversations WHERE has_branches = 1"
        ).fetchone()[0],
        "attachments": conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0],
        "extracted_artifacts": conn.execute(
            "SELECT COUNT(*) FROM extracted_artifacts"
        ).fetchone()[0],
        "total_chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "restored_notes": conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0],
    }
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('stats_json', ?)",
        (json.dumps(stats, ensure_ascii=False),),
    )
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('updated_at', ?)",
        (datetime.now(timezone.utc).isoformat(),),
    )
    return stats


_PRESERVED_CONVERSATION_WHERE = """
            summary LIKE 'antigravity conversation |%'
               OR summary LIKE 'claude-code conversation |%'
               OR summary LIKE 'codex conversation |%'
               OR summary = 'Imported from rescued session HAR + companion transcript'
"""

_STAGE_COPY_TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "claude_exports",
        ("id", "kind", "key", "title", "description", "content", "updated_at"),
    ),
    (
        "conversations",
        (
            "uuid",
            "short_id",
            "name",
            "summary",
            "created_at",
            "updated_at",
            "message_count",
            "main_branch_count",
            "has_branches",
            "total_text_chars",
            "attachment_count",
            "artifact_count",
        ),
    ),
    (
        "messages",
        (
            "id",
            "uuid",
            "conversation_uuid",
            "parent_message_uuid",
            "seq_index",
            "is_main_branch",
            "main_turn_index",
            "sender",
            "created_at",
            "updated_at",
            "text_clean",
            "thinking",
            "tool_summary",
            "files_json",
        ),
    ),
    (
        "attachments",
        (
            "id",
            "conversation_uuid",
            "message_uuid",
            "seq_index",
            "file_name",
            "file_type",
            "file_size",
            "extracted_content",
        ),
    ),
    (
        "extracted_artifacts",
        (
            "id",
            "conversation_uuid",
            "message_uuid",
            "tool_name",
            "title",
            "file_path",
            "content",
            "char_len",
            "created_at",
        ),
    ),
)


def init_db(conn: sqlite3.Connection, preserve_notes: bool = True) -> list[dict[str, Any]]:
    """Recreate the schema inside the transaction that will publish the rebuilt index."""
    if conn.in_transaction:
        raise sqlite3.ProgrammingError("init_db requires a connection without an active transaction")

    existing_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    note_snapshot_sql = (
        "CREATE TEMP TABLE preserved_notes AS SELECT * FROM memory_notes ORDER BY id;"
        if preserve_notes and "memory_notes" in existing_tables
        else ""
    )
    history_tables = {"conversations", "messages", "attachments", "extracted_artifacts", "chunks", "meta"}
    snapshot_sql = ""
    if history_tables <= existing_tables:
        snapshot_sql = f"""
        CREATE TEMP TABLE preserved_ids AS
            SELECT uuid FROM conversations
            WHERE {_PRESERVED_CONVERSATION_WHERE};
        CREATE TEMP TABLE preserved_conversations AS SELECT * FROM conversations WHERE uuid IN (SELECT uuid FROM preserved_ids);
        CREATE TEMP TABLE preserved_messages AS SELECT * FROM messages WHERE conversation_uuid IN (SELECT uuid FROM preserved_ids);
        CREATE TEMP TABLE preserved_attachments AS SELECT * FROM attachments WHERE conversation_uuid IN (SELECT uuid FROM preserved_ids);
        CREATE TEMP TABLE preserved_artifacts AS SELECT * FROM extracted_artifacts WHERE conversation_uuid IN (SELECT uuid FROM preserved_ids);
        CREATE TEMP TABLE preserved_chunks AS SELECT * FROM chunks WHERE conversation_uuid IN (SELECT uuid FROM preserved_ids);
        CREATE TEMP TABLE preserved_meta AS SELECT * FROM meta WHERE key IN ('local_agents_sync_state', 'last_local_sync');
        """

    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        BEGIN IMMEDIATE;
        """
        + note_snapshot_sql
        + snapshot_sql
        + """
        DROP TRIGGER IF EXISTS chunks_ai;
        DROP TRIGGER IF EXISTS chunks_ad;
        DROP TRIGGER IF EXISTS chunks_au;
        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS attachments;
        DROP TABLE IF EXISTS extracted_artifacts;
        DROP TABLE IF EXISTS messages;
        DROP TABLE IF EXISTS conversations;
        DROP TABLE IF EXISTS claude_exports;
        DROP TABLE IF EXISTS memory_notes;
        DROP TABLE IF EXISTS meta;
        """
        + SCHEMA_SQL
        + VECTOR_CACHE_SCHEMA_SQL
    )
    if not conn.in_transaction:
        raise sqlite3.ProgrammingError("schema rebuild ended its transaction before publication")
    if not note_snapshot_sql:
        return []
    conn.row_factory = sqlite3.Row
    return [dict(row) for row in conn.execute("SELECT * FROM preserved_notes ORDER BY id")]


def restore_preserved_history(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Restore locally owned conversations and return their chunks for fresh indexing."""
    if not conn.execute("SELECT 1 FROM sqlite_temp_master WHERE name = 'preserved_ids'").fetchone():
        return []
    conn.execute("CREATE TEMP TABLE restore_ids AS SELECT uuid FROM preserved_ids WHERE uuid NOT IN (SELECT uuid FROM conversations)")
    conn.execute("INSERT INTO conversations SELECT * FROM preserved_conversations WHERE uuid IN (SELECT uuid FROM restore_ids)")
    conn.execute("""
        INSERT INTO messages(
            uuid, conversation_uuid, parent_message_uuid, seq_index,
            is_main_branch, main_turn_index, sender, created_at, updated_at,
            text_clean, thinking, tool_summary, files_json
        )
        SELECT
            uuid, conversation_uuid, parent_message_uuid, seq_index,
            is_main_branch, main_turn_index, sender, created_at, updated_at,
            text_clean, thinking, tool_summary, files_json
        FROM preserved_messages
        WHERE conversation_uuid IN (SELECT uuid FROM restore_ids)
        ORDER BY id
    """)
    attachment_offset = conn.execute("SELECT COALESCE(MAX(id), 0) FROM attachments").fetchone()[0]
    artifact_offset = conn.execute("SELECT COALESCE(MAX(id), 0) FROM extracted_artifacts").fetchone()[0]
    conn.execute("""
        INSERT INTO attachments
        SELECT id + ?, conversation_uuid, message_uuid, seq_index, file_name, file_type, file_size, extracted_content
        FROM preserved_attachments WHERE conversation_uuid IN (SELECT uuid FROM restore_ids)
    """, (attachment_offset,))
    conn.execute("""
        INSERT INTO extracted_artifacts
        SELECT id + ?, conversation_uuid, message_uuid, tool_name, title, file_path, content, char_len, created_at
        FROM preserved_artifacts WHERE conversation_uuid IN (SELECT uuid FROM restore_ids)
    """, (artifact_offset,))
    conn.execute("INSERT OR REPLACE INTO meta SELECT * FROM preserved_meta")

    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM preserved_chunks WHERE conversation_uuid IN (SELECT uuid FROM restore_ids) ORDER BY id").fetchall()
    chunks = []
    for row in rows:
        chunk = dict(row)
        if chunk["source_type"] == "attachment":
            chunk["source_id"] = str(int(chunk["source_id"]) + attachment_offset)
        elif chunk["source_type"] == "extracted_artifact":
            chunk["source_id"] = str(int(chunk["source_id"]) + artifact_offset)
        chunks.append(chunk)
    return chunks


def ingest_claude_exports(
    conn: sqlite3.Connection,
    memories_dir: Path = MEMORIES_DIR,
    projects_dir: Path = PROJECTS_DIR,
    artifacts_json: Path = ARTIFACTS_JSON,
) -> list[dict[str, Any]]:
    """Import memories/*.json, projects/*.json, and artifacts/artifacts.json if present."""
    chunk_rows: list[dict[str, Any]] = []

    if memories_dir.exists():
        for mf in sorted(memories_dir.glob("*.json")):
            obj = json.loads(mf.read_text(encoding="utf-8"))
            mem_items: list[dict[str, Any]] = []
            if isinstance(obj, dict):
                mem_items = list(obj.get("memory_files", []))
                if not mem_items and obj.get("conversations_memory"):
                    mem_items = [{"path": mf.name, "content": obj["conversations_memory"], "updated_at": obj.get("updated_at", "")}]
            elif isinstance(obj, list):
                for idx, entry in enumerate(obj):
                    if isinstance(entry, dict):
                        txt = entry.get("content") or entry.get("conversations_memory") or ""
                        if txt:
                            mem_items.append(
                                {
                                    "path": entry.get("path") or f"{mf.stem}_{idx}",
                                    "content": txt,
                                    "updated_at": entry.get("updated_at", ""),
                                }
                            )
            for item in mem_items:
                path = item.get("path", "")
                content = item.get("content", "")
                upd = item.get("updated_at", "")
                cur = conn.execute(
                    """
                    INSERT INTO claude_exports(kind, key, title, description, content, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    ("memory_file", path, path.lstrip("/"), "Exported memory file", content, upd),
                )
                eid = str(cur.lastrowid)
                for piece in chunk_text(content, max_chars=800, overlap=120):
                    chunk_rows.append(
                        {
                            "source_type": "claude_memory",
                            "source_id": eid,
                            "conversation_uuid": "",
                            "conversation_name": f"Exported Memory: {path}",
                            "message_uuid": "",
                            "message_index": None,
                            "sender": "memory",
                            "created_at": upd,
                            "title": f"Exported Memory {path}",
                            "text": piece,
                        }
                    )

    if projects_dir.exists():
        for pf in sorted(projects_dir.glob("*.json")):
            raw_p = json.loads(pf.read_text(encoding="utf-8"))
            proj_objs = raw_p if isinstance(raw_p, list) else [raw_p]
            for obj in proj_objs:
                if not isinstance(obj, dict):
                    continue
                name = obj.get("name", pf.stem)
                desc = obj.get("description", "")
                body = json.dumps(
                    {
                        "name": name,
                        "description": desc,
                        "prompt_template": obj.get("prompt_template", ""),
                        "docs": obj.get("docs", []),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                conn.execute(
                    """
                    INSERT INTO claude_exports(kind, key, title, description, content, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    ("project", obj.get("uuid", pf.stem), name, desc, body, obj.get("updated_at", "")),
                )

    if artifacts_json.exists():
        obj = json.loads(artifacts_json.read_text(encoding="utf-8"))
        art_list = obj if isinstance(obj, list) else obj.get("artifacts", [])
        for art in art_list:
            if not isinstance(art, dict):
                continue
            conn.execute(
                """
                INSERT INTO claude_exports(kind, key, title, description, content, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "artifact_meta",
                    art.get("id") or art.get("uuid") or "",
                    art.get("title", ""),
                    art.get("description") or art.get("summary") or "",
                    art.get("link", ""),
                    art.get("updated_at", ""),
                ),
            )

    return chunk_rows


def ingest_conversations(
    conn: sqlite3.Connection,
    conversations_json: Path = CONVERSATIONS_JSON,
    conversations_zip: Path = CONVERSATIONS_ZIP,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Import conversations.json (or conversations-000.zip fallback) into SQLite."""
    t0 = time.time()
    if conversations_json.exists():
        print(f"[ingest] Loading {conversations_json} ...", flush=True)
        with conversations_json.open("r", encoding="utf-8") as f:
            convs = json.load(f)
    elif conversations_zip.exists():
        print(f"[ingest] Loading conversations.json from {conversations_zip} ...", flush=True)
        with zipfile.ZipFile(conversations_zip) as zf:
            with zf.open("conversations.json") as f:
                convs = json.loads(f.read().decode("utf-8"))
    else:
        raise FileNotFoundError(
            f"Neither {conversations_json} nor {conversations_zip} exists (use --init-empty to create a fresh DB)."
        )
    print(f"[ingest] Loaded {len(convs)} conversations in {time.time() - t0:.2f}s", flush=True)

    chunk_rows: list[dict[str, Any]] = []
    stats = {
        "conversations": 0,
        "messages": 0,
        "branched_conversations": 0,
        "attachments": 0,
        "extracted_artifacts": 0,
    }

    for conv in convs:
        cid = conv["uuid"]
        short_id = cid[:8]
        cname = (conv.get("name") or "").strip() or "(Untitled)"
        summary = (conv.get("summary") or "").strip()
        c_created = conv.get("created_at") or ""
        c_updated = conv.get("updated_at") or ""
        msgs = conv.get("chat_messages") or []

        main_uuids = resolve_main_branch(msgs)
        has_branches = 1 if (len(msgs) > len(main_uuids) and len(main_uuids) > 0) else 0
        if has_branches:
            stats["branched_conversations"] += 1

        total_text_chars = 0
        att_count = 0
        main_turn_counter = 0
        conv_artifacts: dict[tuple[str, str], dict[str, Any]] = {}

        conn.execute(
            """
            INSERT INTO conversations(
                uuid, short_id, name, summary, created_at, updated_at,
                message_count, main_branch_count, has_branches,
                total_text_chars, attachment_count, artifact_count
            ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, 0, 0, 0)
            """,
            (cid, short_id, cname, summary, c_created, c_updated, has_branches),
        )

        for seq_idx, m in enumerate(msgs):
            muid = m["uuid"]
            parent_uid = m.get("parent_message_uuid")
            sender = m.get("sender") or "unknown"
            m_created = m.get("created_at") or c_created
            m_updated = m.get("updated_at") or m_created
            is_main = 1 if (not main_uuids or muid in main_uuids) else 0
            if is_main:
                main_turn_counter += 1
                main_turn_idx: int | None = main_turn_counter
            else:
                main_turn_idx = None

            text_clean, thinking, tool_summaries = clean_message_content(m)
            total_text_chars += len(text_clean)

            conn.execute(
                """
                INSERT INTO messages(
                    uuid, conversation_uuid, parent_message_uuid, seq_index,
                    is_main_branch, main_turn_index, sender, created_at, updated_at,
                    text_clean, thinking, tool_summary, files_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    muid,
                    cid,
                    parent_uid,
                    seq_idx,
                    is_main,
                    main_turn_idx,
                    sender,
                    m_created,
                    m_updated,
                    text_clean,
                    thinking,
                    json.dumps(tool_summaries, ensure_ascii=False),
                    json.dumps(m.get("files") or [], ensure_ascii=False),
                ),
            )
            stats["messages"] += 1

            if text_clean:
                prefix = f"[{cname}] ({m_created[:10]}, {sender}): "
                for piece in chunk_text(text_clean, max_chars=750, overlap=120):
                    chunk_rows.append(
                        {
                            "source_type": "message",
                            "source_id": muid,
                            "conversation_uuid": cid,
                            "conversation_name": cname,
                            "message_uuid": muid,
                            "message_index": main_turn_idx if main_turn_idx is not None else seq_idx + 1,
                            "sender": sender,
                            "created_at": m_created,
                            "title": cname,
                            "text": f"{prefix}{piece}",
                        }
                    )

            for att in m.get("attachments") or []:
                if not isinstance(att, dict):
                    continue
                fname = att.get("file_name") or ""
                ftype = att.get("file_type") or ""
                fsize = int(att.get("file_size") or 0)
                ec = (att.get("extracted_content") or "").strip()
                cur = conn.execute(
                    """
                    INSERT INTO attachments(
                        conversation_uuid, message_uuid, seq_index,
                        file_name, file_type, file_size, extracted_content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, muid, seq_idx, fname, ftype, fsize, ec),
                )
                att_id = str(cur.lastrowid)
                att_count += 1
                stats["attachments"] += 1
                if ec:
                    ec_indexable = ec[:MAX_ATTACHMENT_INDEX_CHARS]
                    label = fname or f"attachment_{att_id}.{ftype or 'txt'}"
                    prefix = f"[{cname} | Attachment: {label}] ({m_created[:10]}): "
                    for piece in chunk_text(ec_indexable, max_chars=800, overlap=120):
                        chunk_rows.append(
                            {
                                "source_type": "attachment",
                                "source_id": att_id,
                                "conversation_uuid": cid,
                                "conversation_name": cname,
                                "message_uuid": muid,
                                "message_index": main_turn_idx if main_turn_idx is not None else seq_idx + 1,
                                "sender": sender,
                                "created_at": m_created,
                                "title": f"{cname} — Attachment: {label}",
                                "text": f"{prefix}{piece}",
                            }
                        )

            for art in extract_tool_artifacts(m):
                dedup_key = (art["file_path"] or art["title"], art["tool_name"])
                conv_artifacts[dedup_key] = {
                    **art,
                    "message_uuid": muid,
                    "message_index": main_turn_idx if main_turn_idx is not None else seq_idx + 1,
                    "created_at": m_created,
                }

        art_count = 0
        for art in conv_artifacts.values():
            body = art["content"]
            cur = conn.execute(
                """
                INSERT INTO extracted_artifacts(
                    conversation_uuid, message_uuid, tool_name,
                    title, file_path, content, char_len, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    art["message_uuid"],
                    art["tool_name"],
                    art["title"],
                    art["file_path"],
                    body,
                    len(body),
                    art["created_at"],
                ),
            )
            eart_id = str(cur.lastrowid)
            art_count += 1
            stats["extracted_artifacts"] += 1

            ext = Path(art["file_path"]).suffix.lower() if art["file_path"] else ""
            if ext in INDEXABLE_ARTIFACT_EXTS and ext not in (".html", ".js", ".mjs", ".css"):
                indexable = (
                    body[:MAX_ARTIFACT_INDEX_CHARS]
                    if MAX_ARTIFACT_INDEX_CHARS > 0
                    else body
                )
                prefix = f"[{cname} | Artifact: {art['title']}] ({art['created_at'][:10]}): "
                for piece in chunk_text(indexable, max_chars=850, overlap=120):
                    chunk_rows.append(
                        {
                            "source_type": "extracted_artifact",
                            "source_id": eart_id,
                            "conversation_uuid": cid,
                            "conversation_name": cname,
                            "message_uuid": art["message_uuid"],
                            "message_index": art["message_index"],
                            "sender": "assistant",
                            "created_at": art["created_at"],
                            "title": f"{cname} — {art['title']}",
                            "text": f"{prefix}{piece}",
                        }
                    )

        conn.execute(
            """
            UPDATE conversations
            SET message_count = ?, main_branch_count = ?, total_text_chars = ?,
                attachment_count = ?, artifact_count = ?
            WHERE uuid = ?
            """,
            (len(msgs), main_turn_counter, total_text_chars, att_count, art_count, cid),
        )
        stats["conversations"] += 1

    return chunk_rows, stats


def _note_chunk_texts(note: dict[str, Any]) -> list[str]:
    prefix = f"[Memory Note | {note['category']} | {note['title']}]: "
    return [
        f"{prefix}{piece}"
        for piece in chunk_text(note["content"], max_chars=800, overlap=120)
    ]


def restore_memory_notes(
    conn: sqlite3.Connection, saved_notes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    chunk_rows: list[dict[str, Any]] = []
    for note in saved_notes:
        cur = conn.execute(
            """
            INSERT INTO memory_notes(title, category, tags, content, source, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                note["title"],
                note["category"],
                note["tags"],
                note["content"],
                note["source"],
                note["created_at"],
                note["updated_at"],
            ),
        )
        nid = str(cur.lastrowid)
        for text in _note_chunk_texts(note):
            chunk_rows.append(
                {
                    "source_type": "memory_note",
                    "source_id": nid,
                    "conversation_uuid": "",
                    "conversation_name": f"Memory Note: {note['title']}",
                    "message_uuid": "",
                    "message_index": None,
                    "sender": note["source"],
                    "created_at": note["updated_at"],
                    "title": note["title"],
                    "text": text,
                }
            )
    return chunk_rows


def _copy_stage_tables(stage: sqlite3.Connection, conn: sqlite3.Connection) -> None:
    for table, cols in _STAGE_COPY_TABLES:
        col_list = ", ".join(cols)
        rows = stage.execute(f"SELECT {col_list} FROM {table}").fetchall()
        if rows:
            placeholders = ", ".join(["?"] * len(cols))
            conn.executemany(
                f"INSERT INTO {table}({col_list}) VALUES ({placeholders})",
                rows,
            )


def _snapshot_candidate_texts(
    conn: sqlite3.Connection,
    *,
    preserve_notes: bool,
    staged_conv_uuids: set[str],
) -> list[str]:
    """Read preserved notes and history chunk texts without holding a write lock."""
    candidate_texts: list[str] = []
    prev_factory = conn.row_factory
    try:
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if preserve_notes and "memory_notes" in existing_tables:
            conn.row_factory = sqlite3.Row
            saved_notes = [
                dict(row)
                for row in conn.execute("SELECT * FROM memory_notes ORDER BY id").fetchall()
            ]
            for note in saved_notes:
                candidate_texts.extend(_note_chunk_texts(note))

        if {"conversations", "chunks"} <= existing_tables:
            conn.row_factory = None
            preserved_rows = conn.execute(
                f"""
                SELECT c.conversation_uuid, c.text
                FROM chunks c
                JOIN conversations conv ON conv.uuid = c.conversation_uuid
                WHERE {_PRESERVED_CONVERSATION_WHERE}
                ORDER BY c.id
                """
            ).fetchall()
            for conv_uuid, text in preserved_rows:
                if conv_uuid not in staged_conv_uuids:
                    candidate_texts.append(text)
    finally:
        conn.row_factory = prev_factory
        if conn.in_transaction:
            conn.rollback()
    return candidate_texts


def _embed_texts_into(
    engine: EmbeddingEngine,
    texts: list[str],
    prepared_embeddings: dict[str, bytes],
    expected_dim: int = 0,
    *,
    log_progress: bool = False,
) -> int:
    if not texts:
        return expected_dim
    t_emb = time.time()
    batch_size = 256
    total = len(texts)
    embed_dim = expected_dim
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = texts[start:end]
        mat = engine.embed_passages(batch, batch_size=64)
        for offset, text in enumerate(batch):
            blob = mat[offset].tobytes()
            vec_dim = len(blob) // 4
            if vec_dim <= 0:
                raise RuntimeError("Embedding engine returned an empty vector during ingest")
            if embed_dim == 0:
                embed_dim = vec_dim
            elif vec_dim != embed_dim:
                raise RuntimeError(
                    f"Inconsistent embedding dimensions produced during ingest: expected {embed_dim}, got {vec_dim}"
                )
            prepared_embeddings[text] = blob
        if log_progress and (end == total or (start // batch_size) % 10 == 0):
            print(
                f"[ingest] Embedded {end}/{total} chunks ({100.0 * end / total:.1f}%)",
                flush=True,
            )
    if log_progress:
        print(
            f"[ingest] Finished embeddings (dim={embed_dim}) in {time.time() - t_emb:.2f}s",
            flush=True,
        )
    return embed_dim


def ensure_private_file(path: Path) -> None:
    """Create or tighten a local memory file before writing sensitive content."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        else:
            path.chmod(0o600)
    finally:
        os.close(fd)


def build_database(
    db_path: Path = DB_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    model_cache_dir: Path = MODEL_CACHE_DIR,
    export_dir: Path | None = None,
    init_empty: bool = False,
    skip_embeddings: bool = False,
    preserve_notes: bool = True,
) -> dict[str, Any]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_private_file(db_path)

    stage: sqlite3.Connection | None = None
    conn: sqlite3.Connection | None = None
    try:
        export_chunks: list[dict[str, Any]] = []
        conv_chunks: list[dict[str, Any]] = []
        staged_conv_uuids: set[str] = set()

        if not init_empty:
            stage = sqlite3.Connection(":memory:")
            stage.executescript(SCHEMA_SQL)
            base = Path(export_dir) if export_dir else CONVERSATIONS_JSON.parent
            export_chunks = ingest_claude_exports(
                stage,
                memories_dir=base / "memories",
                projects_dir=base / "projects",
                artifacts_json=base / "artifacts" / "artifacts.json",
            )
            conv_chunks, _ = ingest_conversations(
                stage,
                conversations_json=base / "conversations.json",
                conversations_zip=base / "conversations-000.zip",
            )
            staged_conv_uuids = {
                row[0] for row in stage.execute("SELECT uuid FROM conversations").fetchall()
            }

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA busy_timeout = 30000")

        preserved_candidate_texts = _snapshot_candidate_texts(
            conn,
            preserve_notes=preserve_notes,
            staged_conv_uuids=staged_conv_uuids,
        )
        candidate_texts = (
            [c["text"] for c in export_chunks]
            + [c["text"] for c in conv_chunks]
            + preserved_candidate_texts
        )
        unique_candidate_texts = list(dict.fromkeys(candidate_texts))
        prepared_fts: dict[str, str] = {
            text: tokenize_for_fts(text) for text in unique_candidate_texts
        }
        prepared_embeddings: dict[str, bytes] = {}
        embed_dim = 0
        engine: EmbeddingEngine | None = None

        if not skip_embeddings:
            engine = EmbeddingEngine(model_name=embed_model, cache_dir=model_cache_dir)
            if unique_candidate_texts:
                embed_dim = _embed_texts_into(
                    engine,
                    unique_candidate_texts,
                    prepared_embeddings,
                    expected_dim=0,
                    log_progress=True,
                )
            else:
                # Warm embedder to record dimension cleanly even for --init-empty
                embed_dim = int(len(engine.embed_query("init")))

        for attempt in range(4):
            saved_notes = init_db(conn, preserve_notes=preserve_notes)
            if stage is not None:
                _copy_stage_tables(stage, conn)

            history_chunks = restore_preserved_history(conn)
            note_chunks = restore_memory_notes(conn, saved_notes)
            all_chunks = export_chunks + conv_chunks + history_chunks + note_chunks

            missing_fts_texts = list(
                dict.fromkeys(c["text"] for c in all_chunks if c["text"] not in prepared_fts)
            )
            missing_emb_texts = (
                []
                if skip_embeddings
                else list(
                    dict.fromkeys(
                        c["text"] for c in all_chunks if c["text"] not in prepared_embeddings
                    )
                )
            )

            if missing_emb_texts:
                conn.rollback()
                if attempt == 3:
                    raise RuntimeError(
                        "Database contents changed repeatedly during rebuild embedding; retry build_database"
                    )
                for text in missing_fts_texts:
                    prepared_fts[text] = tokenize_for_fts(text)
                assert engine is not None
                embed_dim = _embed_texts_into(
                    engine,
                    missing_emb_texts,
                    prepared_embeddings,
                    expected_dim=embed_dim,
                    log_progress=False,
                )
                continue

            for text in missing_fts_texts:
                prepared_fts[text] = tokenize_for_fts(text)

            conn.executemany(
                """
                INSERT INTO chunks(
                    source_type, source_id, conversation_uuid, conversation_name,
                    message_uuid, message_index, sender, created_at, title, text,
                    fts_tokens, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["source_type"],
                        c["source_id"],
                        c["conversation_uuid"],
                        c["conversation_name"],
                        c["message_uuid"],
                        c["message_index"],
                        c["sender"],
                        c["created_at"],
                        c["title"],
                        c["text"],
                        prepared_fts[c["text"]],
                        prepared_embeddings[c["text"]] if not skip_embeddings else None,
                    )
                    for c in all_chunks
                ],
            )

            built_at = datetime.now(timezone.utc).isoformat()
            conn.executemany(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                [
                    ("embedding_model", embed_model),
                    ("embedding_dim", str(embed_dim)),
                    ("built_at", built_at),
                ],
            )
            stats = refresh_meta_stats(conn)
            conn.commit()
            return stats

        raise RuntimeError(
            "Database contents changed repeatedly during rebuild embedding; retry build_database"
        )
    finally:
        if conn is not None:
            conn.close()
        if stage is not None:
            stage.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Claude exports into local Raw-RAG SQLite DB (or initialize empty DB)."
    )
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--init-empty", action="store_true", help="Create empty schema ready for local agent sync")
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--reset-notes", action="store_true")
    args = parser.parse_args()

    stats = build_database(
        db_path=args.db,
        embed_model=args.model,
        export_dir=args.export_dir,
        init_empty=args.init_empty,
        skip_embeddings=args.no_embeddings,
        preserve_notes=not args.reset_notes,
    )
    print("[ingest] DONE:", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
