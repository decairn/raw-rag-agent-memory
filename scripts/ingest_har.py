"""Generic CLI to audit missing Claude Session chats and incrementally merge rescued .har + .txt files."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sqlite3
import sys
import time
import uuid as uuid_mod
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_env import configure_blas_threads

configure_blas_threads()

from config import (
    CONVERSATIONS_JSON,
    CONVERSATIONS_ZIP,
    DATA_DIR,
    DB_PATH,
    DEFAULT_EMBED_MODEL,
    MAX_MSG_INDEX_CHARS,
    MODEL_CACHE_DIR,
)
from embeddings import EmbeddingEngine
from ingest import ensure_private_file, refresh_meta_stats
from text_utils import chunk_text, tokenize_for_fts

NORMALIZED_DIR = DATA_DIR / "supplement_normalized"


def audit_missing_session_chats(
    conversations_json: Path = CONVERSATIONS_JSON,
    conversations_zip: Path = CONVERSATIONS_ZIP,
) -> list[dict[str, str]]:
    """Scan Claude export tool_result logs for chat UUIDs absent from conversations.json."""
    if conversations_json.exists():
        convs = json.loads(conversations_json.read_text(encoding="utf-8"))
    elif conversations_zip.exists():
        with zipfile.ZipFile(conversations_zip) as zf:
            with zf.open("conversations.json") as f:
                convs = json.loads(f.read().decode("utf-8"))
    else:
        raise FileNotFoundError("No conversations.json or conversations-000.zip found to audit.")

    all_uuids = {c["uuid"] for c in convs}
    missing: dict[str, dict[str, str]] = {}
    pat = re.compile(
        r"<chat\s+[^>]*claude\.ai/chat/([0-9a-f-]{36})[^>]*>.*?</chat>", re.S
    )
    title_pat = re.compile(r"Title:\s*([^<\n]+)")
    upd_pat = re.compile(r"updated_at=['\"]([^'\"]+)['\"]")

    for c in convs:
        for msg in c.get("chat_messages") or []:
            for b in msg.get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    s = json.dumps(b, ensure_ascii=False)
                    for m in pat.finditer(s):
                        uid = m.group(1)
                        if uid in all_uuids:
                            continue
                        tag = m.group(0)
                        tm = title_pat.search(tag)
                        um = upd_pat.search(tag)
                        missing[uid] = {
                            "uuid": uid,
                            "short_id": uid[:8],
                            "title": tm.group(1).strip() if tm else "(Unknown)",
                            "updated_at": um.group(1) if um else "",
                            "url": f"https://claude.ai/chat/{uid}",
                        }
    return sorted(missing.values(), key=lambda x: x["updated_at"], reverse=True)


def parse_har_events(har_paths: list[Path]) -> list[dict[str, Any]]:
    """Extract and deduplicate Claude Session events by sequence_num across one or more HAR files."""
    by_seq: dict[int, dict[str, Any]] = {}
    for hp in har_paths:
        if not hp.exists():
            continue
        har = json.loads(hp.read_text(encoding="utf-8", errors="replace"))
        for entry in har.get("log", {}).get("entries", []):
            url = entry.get("request", {}).get("url", "")
            if "/events" not in url:
                continue
            content = entry.get("response", {}).get("content", {})
            raw = content.get("text")
            if not raw:
                continue
            if content.get("encoding") == "base64":
                raw = base64.b64decode(raw).decode("utf-8", errors="replace")
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for ev in obj.get("data", []):
                if not isinstance(ev, dict):
                    continue
                sn = int(ev.get("sequence_num", 0))
                by_seq[sn] = ev
    return [by_seq[k] for k in sorted(by_seq)]


def events_to_messages_and_artifacts(
    events: list[dict[str, Any]], conv_uuid: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = []
    artifacts_map: dict[tuple[str, str], dict[str, Any]] = {}

    for ev in events:
        et = ev.get("event_type")
        if et not in ("user", "assistant"):
            continue
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        msg = payload.get("message")
        if not isinstance(msg, dict):
            continue

        seq = int(ev.get("sequence_num", 0))
        ev_id = str(ev.get("event_id") or payload.get("uuid") or f"{conv_uuid}-seq-{seq}")
        created_at = ev.get("created_at") or ""
        mc = msg.get("content")

        if et == "user":
            text_parts: list[str] = []
            if isinstance(mc, str):
                t = mc.strip()
                if t and not t.startswith("<system-reminder>"):
                    text_parts.append(t)
            elif isinstance(mc, list):
                for blk in mc:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        t = (blk.get("text") or "").strip()
                        if t and not t.startswith("<system-reminder>") and not t.startswith("<agent-message "):
                            text_parts.append(t)
            clean_text = "\n\n".join(text_parts).strip()
            if not clean_text:
                continue
            messages.append(
                {
                    "uuid": ev_id,
                    "sender": "human",
                    "created_at": created_at,
                    "text_clean": clean_text,
                    "thinking": "",
                    "tool_summary": [],
                    "seq_num": seq,
                }
            )
        elif et == "assistant":
            text_parts = []
            thinking_parts: list[str] = []
            tool_summaries: list[dict[str, Any]] = []
            if isinstance(mc, str) and mc.strip():
                text_parts.append(mc.strip())
            elif isinstance(mc, list):
                for blk in mc:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        t = (blk.get("text") or "").strip()
                        if t:
                            text_parts.append(t)
                    elif btype == "thinking":
                        th = (blk.get("thinking") or blk.get("text") or "").strip()
                        if th:
                            thinking_parts.append(th)
                    elif btype == "tool_use":
                        tname = blk.get("name") or "unknown_tool"
                        inp = blk.get("input") or {}
                        summary: dict[str, Any] = {"name": tname}
                        if isinstance(inp, dict):
                            for key in ("path", "file_path", "title", "name", "query", "description", "command"):
                                val = inp.get(key)
                                if isinstance(val, str) and val.strip():
                                    summary[key] = val.strip()[:200]
                                    if len(summary) >= 3:
                                        break
                        tool_summaries.append(summary)
                        if tname in ("Write", "create_file") and isinstance(inp, dict):
                            fp = str(inp.get("file_path") or inp.get("path") or "")
                            body = inp.get("content") or inp.get("file_text") or ""
                            if isinstance(body, str) and len(body.strip()) >= 120:
                                title = fp.rstrip("/").split("/")[-1] if fp else tname
                                artifacts_map[(fp or title, tname)] = {
                                    "message_uuid": ev_id,
                                    "tool_name": tname,
                                    "title": title,
                                    "file_path": fp,
                                    "content": body,
                                    "created_at": created_at,
                                }

            clean_text = "\n\n".join(text_parts).strip()
            thinking_text = "\n\n".join(thinking_parts).strip()
            if not clean_text and not thinking_text and not tool_summaries:
                continue
            messages.append(
                {
                    "uuid": ev_id,
                    "sender": "assistant",
                    "created_at": created_at,
                    "text_clean": clean_text,
                    "thinking": thinking_text,
                    "tool_summary": tool_summaries,
                    "seq_num": seq,
                }
            )

    return messages, list(artifacts_map.values())


def _har_message_chunk_texts(name: str, message: dict[str, Any]) -> list[str]:
    txt_idx = (
        message["text_clean"][:MAX_MSG_INDEX_CHARS]
        if MAX_MSG_INDEX_CHARS > 0
        else message["text_clean"]
    )
    if not txt_idx:
        return []
    prefix = f"[{name}] ({message['created_at'][:10]}, {message['sender']}): "
    return [f"{prefix}{piece}" for piece in chunk_text(txt_idx, max_chars=800, overlap=120)]


def _har_attachment_chunk_texts(name: str, attachment: dict[str, Any]) -> list[str]:
    prefix = f"[{name} | Transcript: {attachment['file_name']}]: "
    return [
        f"{prefix}{piece}"
        for piece in chunk_text(attachment["extracted_content"], max_chars=850, overlap=120)
    ]


def _har_artifact_chunk_texts(name: str, artifact: dict[str, Any]) -> list[str]:
    ext = Path(artifact["file_path"]).suffix.lower() if artifact["file_path"] else ""
    if ext not in (".md", ".txt", ".tex", ""):
        return []
    prefix = f"[{name} | Artifact: {artifact['title']}] ({artifact['created_at'][:10]}): "
    return [
        f"{prefix}{piece}"
        for piece in chunk_text(artifact["content"][:25_000], max_chars=850, overlap=120)
    ]


def _embed_har_texts_into(
    embedder: EmbeddingEngine,
    texts: list[str],
    prepared_embeddings: dict[str, bytes],
    expected_dim: int = 0,
) -> int:
    dim = expected_dim
    for start in range(0, len(texts), 256):
        end = min(start + 256, len(texts))
        batch = texts[start:end]
        mat = embedder.embed_passages(batch, batch_size=64)
        for i, text in enumerate(batch):
            blob = mat[i].tobytes()
            vec_dim = len(blob) // 4
            if dim == 0:
                dim = vec_dim
            elif vec_dim != dim:
                raise RuntimeError("Inconsistent embedding dimensions produced during HAR merge")
            prepared_embeddings[text] = blob
    return dim


def merge_supplement_chat(
    db_path: Path,
    conv_uuid: str,
    name: str,
    har_paths: list[Path],
    txt_paths: list[Path],
    model_cache_dir: Path = MODEL_CACHE_DIR,
) -> dict[str, Any]:
    try:
        conv_uuid = str(uuid_mod.UUID(conv_uuid))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError("Conversation ID must be a valid UUID") from exc
    short_id = conv_uuid[:8]
    events = parse_har_events(har_paths)
    messages, artifacts = events_to_messages_and_artifacts(events, conv_uuid)

    txt_attachments: list[dict[str, Any]] = []
    for tp in txt_paths:
        if tp.exists():
            body = tp.read_text(encoding="utf-8", errors="replace").strip()
            if body:
                txt_attachments.append(
                    {
                        "file_name": tp.name,
                        "file_type": "txt",
                        "file_size": tp.stat().st_size,
                        "extracted_content": body,
                    }
                )

    if not messages and not txt_attachments:
        raise ValueError(f"No HAR events or TXT content found for {name} ({short_id})")

    if not messages and txt_attachments:
        now_iso = datetime.now(timezone.utc).isoformat()
        messages.append(
            {
                "uuid": f"{conv_uuid}-txt-full",
                "sender": "human",
                "created_at": now_iso,
                "text_clean": txt_attachments[0]["extracted_content"],
                "thinking": "",
                "tool_summary": [],
                "seq_num": 1,
            }
        )

    created_at = next((m["created_at"] for m in messages if m["created_at"]), datetime.now(timezone.utc).isoformat())
    updated_at = next((m["created_at"] for m in reversed(messages) if m["created_at"]), created_at)

    norm_dir = Path(db_path).resolve().parent / "supplement_normalized"
    norm_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        norm_dir.chmod(0o700)
    safe_name = re.sub(r"[^\w\-\u4e00-\u9fff]+", "_", name).strip("_") or short_id
    norm_path = norm_dir / f"{short_id}_{safe_name}.json"
    sidecar = json.dumps(
        {
            "uuid": conv_uuid,
            "name": name,
            "created_at": created_at,
            "updated_at": updated_at,
            "message_count": len(messages),
            "messages": messages,
            "companion_transcripts": [a["file_name"] for a in txt_attachments],
            "artifact_count": len(artifacts),
        },
        ensure_ascii=False,
        indent=2,
    )
    fd = os.open(norm_path, os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        else:
            norm_path.chmod(0o600)
        os.ftruncate(fd, 0)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(sidecar)
    finally:
        if fd != -1:
            os.close(fd)

    ensure_private_file(Path(db_path))
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        # Read-only snapshot without holding any write lock during tokenization/embedding.
        index_meta = dict(
            conn.execute(
                "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_dim', 'built_at')"
            ).fetchall()
        )
        existing_uuids_snap = {
            row[0]
            for row in conn.execute(
                "SELECT uuid FROM messages WHERE conversation_uuid = ?", (conv_uuid,)
            ).fetchall()
        }
        existing_attachments_snap = {
            (row[0], row[1])
            for row in conn.execute(
                "SELECT file_name, extracted_content FROM attachments WHERE conversation_uuid = ?",
                (conv_uuid,),
            ).fetchall()
        }
        existing_artifacts_snap = {
            (row[0], row[1], row[2], row[3])
            for row in conn.execute(
                """SELECT message_uuid, tool_name, file_path, content
                   FROM extracted_artifacts WHERE conversation_uuid = ?""",
                (conv_uuid,),
            ).fetchall()
        }
        if conn.in_transaction:
            conn.rollback()

        candidate_texts: list[str] = []
        seen_uuids = set(existing_uuids_snap)
        for m in messages:
            if m["uuid"] in seen_uuids:
                continue
            seen_uuids.add(m["uuid"])
            candidate_texts.extend(_har_message_chunk_texts(name, m))

        seen_attachments = set(existing_attachments_snap)
        for att in txt_attachments:
            att_key = (att["file_name"], att["extracted_content"])
            if att_key in seen_attachments:
                continue
            seen_attachments.add(att_key)
            candidate_texts.extend(_har_attachment_chunk_texts(name, att))

        seen_artifacts = set(existing_artifacts_snap)
        for art in artifacts:
            art_key = (art["message_uuid"], art["tool_name"], art["file_path"], art["content"])
            if art_key in seen_artifacts:
                continue
            seen_artifacts.add(art_key)
            candidate_texts.extend(_har_artifact_chunk_texts(name, art))

        t0 = time.time()
        model_name = index_meta.get("embedding_model") or DEFAULT_EMBED_MODEL
        embedder = EmbeddingEngine(model_name=model_name, cache_dir=model_cache_dir)

        unique_candidates = list(dict.fromkeys(candidate_texts))
        prepared_fts: dict[str, str] = {
            text: tokenize_for_fts(text) for text in unique_candidates
        }
        prepared_embeddings: dict[str, bytes] = {}
        actual_dim = _embed_har_texts_into(
            embedder, unique_candidates, prepared_embeddings, expected_dim=0
        )

        total_text_chars = sum(len(m["text_clean"]) for m in messages)
        chunk_rows: list[dict[str, Any]] = []
        counts = (0, created_at, updated_at, 0)
        attachment_count = 0
        artifact_count = 0
        stats: dict[str, Any] = {}

        for attempt in range(4):
            conn.execute("BEGIN IMMEDIATE")
            current_meta = dict(
                conn.execute(
                    "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_dim', 'built_at')"
                ).fetchall()
            )
            if (
                current_meta.get("embedding_model"),
                current_meta.get("built_at"),
            ) != (
                index_meta.get("embedding_model"),
                index_meta.get("built_at"),
            ):
                conn.rollback()
                raise RuntimeError(
                    "Embedding index changed while HAR vectors were prepared; retry merge"
                )

            conn.execute(
                """
                INSERT INTO conversations(
                    uuid, short_id, name, summary, created_at, updated_at,
                    message_count, main_branch_count, has_branches,
                    total_text_chars, attachment_count, artifact_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                ON CONFLICT(uuid) DO NOTHING
                """,
                (
                    conv_uuid,
                    short_id,
                    name,
                    "Imported from rescued session HAR + companion transcript",
                    created_at,
                    updated_at,
                    len(messages),
                    len(messages),
                    total_text_chars,
                    len(txt_attachments),
                    len(artifacts),
                ),
            )

            chunk_rows = []
            existing_uuids = {
                row[0]
                for row in conn.execute(
                    "SELECT uuid FROM messages WHERE conversation_uuid = ?", (conv_uuid,)
                )
            }
            for m in messages:
                if m["uuid"] in existing_uuids:
                    continue
                existing_uuids.add(m["uuid"])
                turn_idx = m["seq_num"]
                conn.execute(
                    """
                    INSERT INTO messages(
                        uuid, conversation_uuid, parent_message_uuid, seq_index,
                        is_main_branch, main_turn_index, sender, created_at, updated_at,
                        text_clean, thinking, tool_summary, files_json
                    ) VALUES (?, ?, NULL, ?, 1, ?, ?, ?, ?, ?, ?, ?, '[]')
                    """,
                    (
                        m["uuid"],
                        conv_uuid,
                        turn_idx,
                        turn_idx,
                        m["sender"],
                        m["created_at"],
                        m["created_at"],
                        m["text_clean"],
                        m["thinking"],
                        json.dumps(m["tool_summary"], ensure_ascii=False),
                    ),
                )
                for text in _har_message_chunk_texts(name, m):
                    chunk_rows.append(
                        {
                            "source_type": "message",
                            "source_id": m["uuid"],
                            "conversation_uuid": conv_uuid,
                            "conversation_name": name,
                            "message_uuid": m["uuid"],
                            "message_index": turn_idx,
                            "sender": m["sender"],
                            "created_at": m["created_at"],
                            "title": name,
                            "text": text,
                        }
                    )

            # A partial import may begin in the middle of a conversation.
            first_msg_uuid = conn.execute(
                "SELECT uuid FROM messages WHERE conversation_uuid = ? ORDER BY created_at, seq_index, id LIMIT 1",
                (conv_uuid,),
            ).fetchone()[0]
            for att in txt_attachments:
                if conn.execute(
                    "SELECT 1 FROM attachments WHERE conversation_uuid = ? AND file_name = ? AND extracted_content = ?",
                    (conv_uuid, att["file_name"], att["extracted_content"]),
                ).fetchone():
                    continue
                cur = conn.execute(
                    """
                    INSERT INTO attachments(
                        conversation_uuid, message_uuid, seq_index,
                        file_name, file_type, file_size, extracted_content
                    ) VALUES (?, ?, 0, ?, ?, ?, ?)
                    """,
                    (
                        conv_uuid,
                        first_msg_uuid,
                        att["file_name"],
                        att["file_type"],
                        att["file_size"],
                        att["extracted_content"],
                    ),
                )
                att_id = str(cur.lastrowid)
                for text in _har_attachment_chunk_texts(name, att):
                    chunk_rows.append(
                        {
                            "source_type": "attachment",
                            "source_id": att_id,
                            "conversation_uuid": conv_uuid,
                            "conversation_name": name,
                            "message_uuid": first_msg_uuid,
                            "message_index": 1,
                            "sender": "human",
                            "created_at": updated_at,
                            "title": f"{name} — {att['file_name']}",
                            "text": text,
                        }
                    )

            for art in artifacts:
                body = art["content"]
                if conn.execute(
                    """SELECT 1 FROM extracted_artifacts
                       WHERE conversation_uuid = ? AND message_uuid = ? AND tool_name = ?
                         AND file_path = ? AND content = ?""",
                    (conv_uuid, art["message_uuid"], art["tool_name"], art["file_path"], body),
                ).fetchone():
                    continue
                cur = conn.execute(
                    """
                    INSERT INTO extracted_artifacts(
                        conversation_uuid, message_uuid, tool_name,
                        title, file_path, content, char_len, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conv_uuid,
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
                for text in _har_artifact_chunk_texts(name, art):
                    chunk_rows.append(
                        {
                            "source_type": "extracted_artifact",
                            "source_id": eart_id,
                            "conversation_uuid": conv_uuid,
                            "conversation_name": name,
                            "message_uuid": art["message_uuid"],
                            "message_index": None,
                            "sender": "assistant",
                            "created_at": art["created_at"],
                            "title": f"{name} — {art['title']}",
                            "text": text,
                        }
                    )

            # Reorder recovered turns when an earlier page arrives after a later one.
            ordered = conn.execute(
                "SELECT uuid FROM messages WHERE conversation_uuid = ? AND is_main_branch = 1 ORDER BY created_at, seq_index, id",
                (conv_uuid,),
            ).fetchall()
            for idx, (message_uuid,) in enumerate(ordered):
                conn.execute(
                    """UPDATE messages SET seq_index = ?, main_turn_index = ?
                       WHERE uuid = ? AND (seq_index != ? OR main_turn_index IS NOT ?)""",
                    (idx, idx + 1, message_uuid, idx, idx + 1),
                )
                conn.execute(
                    """UPDATE chunks SET message_index = ? WHERE conversation_uuid = ?
                       AND message_uuid = ? AND source_type = 'message' AND message_index IS NOT ?""",
                    (idx + 1, conv_uuid, message_uuid, idx + 1),
                )
            message_indices = {row[0]: idx + 1 for idx, row in enumerate(ordered)}
            for chunk in chunk_rows:
                if chunk["source_type"] == "message":
                    chunk["message_index"] = message_indices[chunk["message_uuid"]]

            missing_emb_texts = list(
                dict.fromkeys(
                    c["text"] for c in chunk_rows if c["text"] not in prepared_embeddings
                )
            )
            if missing_emb_texts:
                conn.rollback()
                if attempt == 3:
                    raise RuntimeError(
                        "Database contents changed repeatedly during HAR embedding; retry merge"
                    )
                for text in missing_emb_texts:
                    if text not in prepared_fts:
                        prepared_fts[text] = tokenize_for_fts(text)
                actual_dim = _embed_har_texts_into(
                    embedder, missing_emb_texts, prepared_embeddings, expected_dim=actual_dim
                )
                continue

            for c in chunk_rows:
                if c["text"] not in prepared_fts:
                    prepared_fts[c["text"]] = tokenize_for_fts(c["text"])

            if chunk_rows:
                chunk_dims = {len(prepared_embeddings[c["text"]]) // 4 for c in chunk_rows}
                if len(chunk_dims) > 1:
                    conn.rollback()
                    raise RuntimeError("Inconsistent embedding dimensions produced during HAR merge")
                publish_dim = next(iter(chunk_dims), 0)
                if publish_dim > 0:
                    existing_dim = int(current_meta.get("embedding_dim") or "0")
                    if existing_dim == 0:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)",
                            (str(publish_dim),),
                        )
                        if not current_meta.get("embedding_model"):
                            conn.execute(
                                "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                                (model_name,),
                            )
                    elif existing_dim != publish_dim:
                        conn.rollback()
                        raise RuntimeError(
                            f"Embedding dimension mismatch: index expects {existing_dim}, got {publish_dim}"
                        )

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
                        prepared_embeddings[c["text"]],
                    )
                    for c in chunk_rows
                ],
            )
            counts = conn.execute(
                """SELECT COUNT(*), MIN(created_at), MAX(created_at), COALESCE(SUM(LENGTH(text_clean)), 0)
                   FROM messages WHERE conversation_uuid = ?""",
                (conv_uuid,),
            ).fetchone()
            attachment_count = conn.execute(
                "SELECT COUNT(*) FROM attachments WHERE conversation_uuid = ?", (conv_uuid,)
            ).fetchone()[0]
            artifact_count = conn.execute(
                "SELECT COUNT(*) FROM extracted_artifacts WHERE conversation_uuid = ?", (conv_uuid,)
            ).fetchone()[0]
            main_branch_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_uuid = ? AND is_main_branch = 1",
                (conv_uuid,),
            ).fetchone()[0]
            conn.execute(
                """UPDATE conversations SET message_count = ?, main_branch_count = ?,
                   created_at = ?, updated_at = ?, total_text_chars = ?, attachment_count = ?, artifact_count = ?
                   WHERE uuid = ?""",
                (
                    counts[0],
                    main_branch_count,
                    counts[1],
                    counts[2],
                    counts[3],
                    attachment_count,
                    artifact_count,
                    conv_uuid,
                ),
            )
            stats = refresh_meta_stats(conn)
            conn.commit()
            break
    finally:
        conn.close()

    return {
        "uuid": conv_uuid,
        "name": name,
        "messages": counts[0],
        "attachments": attachment_count,
        "artifacts": artifact_count,
        "chunks": len(chunk_rows),
        "elapsed_seconds": round(time.time() - t0, 2),
        "normalized_backup": str(norm_path),
        "updated_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit or merge rescued Claude Session HAR + TXT transcripts.")
    parser.add_argument("--audit-missing", action="store_true", help="List missing session chats referenced in export logs")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--uuid", type=str, default=None, help="Canonical chat UUID (auto-generated if omitted)")
    parser.add_argument("--name", type=str, default=None, help="Conversation title")
    parser.add_argument("--har", type=Path, action="append", default=[], help="HAR file(s) to merge")
    parser.add_argument("--txt", type=Path, action="append", default=[], help="Companion TXT transcript(s)")
    args = parser.parse_args()

    if args.audit_missing:
        missing = audit_missing_session_chats()
        print(json.dumps({"missing_count": len(missing), "missing_chats": missing}, ensure_ascii=False, indent=2))
        return

    if not args.har and not args.txt:
        parser.error("Provide at least one --har or --txt file, or pass --audit-missing.")

    conv_uuid = args.uuid or str(uuid_mod.uuid4())
    name = args.name or (args.har[0].stem if args.har else args.txt[0].stem)
    res = merge_supplement_chat(
        db_path=args.db,
        conv_uuid=conv_uuid,
        name=name,
        har_paths=args.har,
        txt_paths=args.txt,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
