"""Incrementally sync local AI coding-agent conversations (Antigravity primary, plus Claude Code & Codex) into SQLite."""

from __future__ import annotations

import argparse
import errno
import hashlib
import inspect
import json
import os
import re
import sqlite3
import stat
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_env import configure_blas_threads

configure_blas_threads()

from config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_SYNC_PLATFORMS,
    MAX_ARTIFACT_INDEX_CHARS,
    MAX_MSG_INDEX_CHARS,
    MODEL_CACHE_DIR,
    default_orca_antigravity_sessions_dir,
    parse_antigravity_dirs,
)
from embeddings import EmbeddingEngine
from ingest import refresh_meta_stats
from text_utils import chunk_text, tokenize_for_fts

SYNC_STATE_KEY = "local_agents_sync_state"
USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
CODEX_USER_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"# AGENTS\.md instructions[^\n]*\n+\s*<INSTRUCTIONS>.*?</INSTRUCTIONS>"
    r"|<environment_context>.*?</environment_context>"
    r"|<skill>.*?</skill>"
    r"|<permissions\s+instructions>.*?</permissions\s+instructions>"
    r"|<collaboration_mode>.*?</collaboration_mode>"
    r"|<turn_aborted>.*?</turn_aborted>"
    r"|<INSTRUCTIONS>.*?</INSTRUCTIONS>"
    r")\s*",
    re.S,
)


def _iso_from_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _stable_uuid(prefix: str, raw_id: str) -> str:
    if len(raw_id) == 36 and raw_id.count("-") == 4:
        return raw_id
    digest = hashlib.sha1(f"{prefix}:{raw_id}".encode("utf-8")).hexdigest()
    return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


def _record_fs_error(
    errors: list[dict[str, str]] | None,
    platform: str,
    path: Path,
    exc: OSError,
    *,
    conv_id: str = "",
) -> None:
    if errors is not None:
        errors.append(
            {
                "platform": platform,
                "conv_id": conv_id,
                "path": str(path),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


def _error_path(exc: OSError, fallback: Path) -> Path:
    if isinstance(exc.filename, (str, bytes, os.PathLike)) and exc.filename:
        return Path(os.fsdecode(exc.filename))
    return fallback


def _iter_matching_files(
    root: Path,
    suffix: str,
    *,
    platform: str,
    errors: list[dict[str, str]] | None = None,
) -> list[Path]:
    matches: list[Path] = []

    def _on_walk_error(exc: OSError) -> None:
        _record_fs_error(errors, platform, _error_path(exc, root), exc)

    try:
        for dirpath, dirnames, filenames in os.walk(root, onerror=_on_walk_error, followlinks=False):
            dirnames.sort()
            base = Path(dirpath)
            for filename in filenames:
                if filename.endswith(suffix):
                    matches.append(base / filename)
    except OSError as exc:
        _record_fs_error(errors, platform, _error_path(exc, root), exc)

    return sorted(matches)


def _call_discover(
    fn: Any,
    root_dir: Path | str | Sequence[Path | str] | None,
    errors: list[dict[str, str]],
) -> list[dict[str, Any]]:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(root_dir)
    errors_param = params.get("errors")
    if (
        (errors_param is not None and errors_param.kind != inspect.Parameter.POSITIONAL_ONLY)
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        return fn(root_dir, errors=errors)
    return fn(root_dir)


def _is_markdown_name(name: str) -> bool:
    return name.lower().endswith(".md") if sys.platform == "win32" else name.endswith(".md")


# ======================================================================
# Adapter 1: Antigravity (Primary)
# ======================================================================


def _load_antigravity_summaries(agy_dir: Path) -> dict[str, dict[str, Any]]:
    summaries_db = agy_dir / "conversation_summaries.db"
    conn: sqlite3.Connection | None = None
    try:
        if not summaries_db.exists():
            return {}
        conn = sqlite3.connect(
            f"{summaries_db.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT conversation_id, title, workspace_uris, project_id,
                   agent_name, parent_conversation_id, nesting_depth
            FROM conversation_summaries
            """
        ).fetchall()
        return {r["conversation_id"]: dict(r) for r in rows}
    except (sqlite3.Error, OSError):
        return {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _resolve_antigravity_roots(
    agy_dir: Path | str | Sequence[Path | str] | None = None,
) -> list[Path]:
    if agy_dir is not None:
        raw_entries = [agy_dir] if isinstance(agy_dir, (str, os.PathLike)) else agy_dir
        roots: list[Path] = []
        for entry in raw_entries:
            if isinstance(entry, str):
                cleaned = entry.strip()
                if not cleaned:
                    continue
                roots.append(Path(cleaned).expanduser())
            else:
                roots.append(Path(entry).expanduser())
        return roots
    configured = parse_antigravity_dirs()
    if configured:
        return list(configured)
    return [
        Path.home() / ".gemini" / "antigravity",
        default_orca_antigravity_sessions_dir(),
    ]


def _stat_dir_status(
    path: Path,
    *,
    errors: list[dict[str, str]] | None = None,
) -> str:
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except OSError as exc:
        _record_fs_error(errors, "antigravity", _error_path(exc, path), exc)
        return "error"
    return "dir" if stat.S_ISDIR(st.st_mode) else "other"


def _expand_antigravity_brain_dirs(
    candidates: Sequence[Path],
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    seen: set[str] = set()

    def _add_pair(agy_root: Path, brain_dir: Path) -> None:
        try:
            resolved = brain_dir.resolve()
        except OSError:
            resolved = brain_dir
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            pairs.append((agy_root, brain_dir))

    for candidate in candidates:
        if _stat_dir_status(candidate, errors=errors) != "dir":
            continue

        # Case A: standard Antigravity root containing brain/
        direct_brain = candidate / "brain"
        direct_status = _stat_dir_status(direct_brain, errors=errors)
        if direct_status == "dir":
            _add_pair(candidate, direct_brain)
            continue
        if direct_status == "error":
            continue

        # Case B: direct brain/ directory (keep parent so sibling summaries DB loads)
        is_brain_dir = (
            candidate.name.lower() == "brain"
            if sys.platform == "win32"
            else candidate.name == "brain"
        )
        if is_brain_dir:
            _add_pair(candidate.parent, candidate)
            continue

        # Case C: session container (e.g. .../orca/agy-sessions) holding <session>/brain/
        try:
            children = sorted(candidate.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            _record_fs_error(errors, "antigravity", _error_path(exc, candidate), exc)
            continue

        for child in children:
            if _stat_dir_status(child, errors=errors) != "dir":
                continue
            child_brain = child / "brain"
            if _stat_dir_status(child_brain, errors=errors) == "dir":
                _add_pair(child, child_brain)

    return pairs


def _antigravity_item_rank(item: dict[str, Any]) -> tuple[int, int, int]:
    sig = item["sig"]
    return (
        int(sig["mtime_ns"]),
        1 if sig["file"] == "transcript_full.jsonl" else 0,
        int(sig["size"]),
    )


def _format_agy_workspace(workspace_uris: str, project_id: str) -> str:
    if workspace_uris:
        try:
            uris = json.loads(workspace_uris)
            if isinstance(uris, list) and uris:
                names = []
                for u in uris:
                    p = unquote(urlparse(str(u)).path).rstrip("/")
                    names.append(Path(p).name if p else str(u))
                return ", ".join(names)
        except Exception:
            pass
    return project_id if (project_id and project_id != "outside-of-project") else "outside-of-project"


def _extract_agy_user_text(raw: str) -> str:
    if not raw:
        return ""
    m = USER_REQ_RE.search(raw)
    if m:
        return m.group(1).strip()
    stripped = raw.strip()
    if stripped.startswith("<SYSTEM_MESSAGE>") or stripped.startswith("The following is a <SYSTEM_MESSAGE>"):
        return ""
    return stripped


def discover_antigravity_chats(
    agy_dir: Path | str | Sequence[Path | str] | None = None,
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    roots = _resolve_antigravity_roots(agy_dir)
    brain_dirs = _expand_antigravity_brain_dirs(roots, errors=errors)
    items_by_id: dict[str, dict[str, Any]] = {}

    for agy_root, brain_dir in brain_dirs:
        try:
            conv_dirs = sorted(brain_dir.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            _record_fs_error(errors, "antigravity", _error_path(exc, brain_dir), exc)
            continue

        if not conv_dirs:
            continue
        summaries = _load_antigravity_summaries(agy_root)
        for conv_dir in conv_dirs:
            cid = conv_dir.name
            try:
                if not conv_dir.is_dir():
                    continue
            except OSError as exc:
                _record_fs_error(errors, "antigravity", conv_dir, exc, conv_id=cid)
                continue
            if len(cid) < 32 or "-" not in cid:
                continue
            meta = summaries.get(cid, {})
            if (
                int(meta.get("nesting_depth") or 0) > 0
                or (meta.get("parent_conversation_id") or "").strip()
                or (meta.get("agent_name") or "").strip()
            ):
                continue
            logs = conv_dir / ".system_generated" / "logs"
            failed_path = conv_dir
            try:
                tpath = logs / "transcript_full.jsonl"
                failed_path = tpath
                try:
                    st = tpath.stat()
                except FileNotFoundError:
                    tpath = logs / "transcript.jsonl"
                    failed_path = tpath
                    try:
                        st = tpath.stat()
                    except FileNotFoundError:
                        continue
                if st.st_size == 0:
                    continue
                md_sigs: list[list[Any]] = []
                failed_path = conv_dir
                for md in sorted(p for p in conv_dir.iterdir() if _is_markdown_name(p.name)):
                    failed_path = md
                    md_st = md.stat()
                    if not stat.S_ISREG(md_st.st_mode):
                        continue
                    md_sigs.append([md.name, md_st.st_mtime_ns, md_st.st_size])
            except OSError as exc:
                _record_fs_error(errors, "antigravity", failed_path, exc, conv_id=cid)
                continue
            ws = _format_agy_workspace(str(meta.get("workspace_uris") or ""), str(meta.get("project_id") or ""))
            item = {
                "platform": "antigravity",
                "prefix": "AGY",
                "conv_id": cid,
                "title": str(meta.get("title") or ""),
                "workspace": ws,
                "path": tpath,
                "conv_dir": conv_dir,
                "sig": {"file": tpath.name, "mtime_ns": st.st_mtime_ns, "size": st.st_size, "md": md_sigs},
            }
            existing = items_by_id.get(cid)
            if existing is None or _antigravity_item_rank(item) > _antigravity_item_rank(existing):
                items_by_id[cid] = item

    return list(items_by_id.values())


def parse_antigravity_item(item: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tpath: Path = item["path"]
    conv_dir: Path = item["conv_dir"]
    cid = item["conv_id"]

    messages: list[dict[str, Any]] = []
    pending_thinking: list[str] = []
    pending_tools: list[dict[str, Any]] = []

    with tpath.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            stype = obj.get("type")
            created_at = obj.get("created_at") or ""

            if stype == "USER_INPUT":
                if obj.get("source") not in (None, "USER_EXPLICIT"):
                    continue
                utext = _extract_agy_user_text(str(obj.get("content") or ""))
                if not utext:
                    continue
                pending_thinking, pending_tools = [], []
                messages.append(
                    {
                        "uuid": f"agy-{cid}-line-{line_no}",
                        "sender": "human",
                        "created_at": created_at,
                        "text_clean": utext,
                        "thinking": "",
                        "tool_summary": [],
                    }
                )
            elif stype == "PLANNER_RESPONSE":
                th = (obj.get("thinking") or "").strip()
                if th:
                    pending_thinking.append(th)
                tcalls = obj.get("tool_calls")
                if isinstance(tcalls, list):
                    for tc in tcalls:
                        if isinstance(tc, dict) and tc.get("name"):
                            entry: dict[str, Any] = {"name": tc["name"]}
                            args = tc.get("args")
                            if isinstance(args, dict):
                                for k in ("Path", "path", "CommandLine", "query", "ToolName", "toolSummary"):
                                    v = args.get(k)
                                    if isinstance(v, str) and v.strip():
                                        entry[k] = v.strip()[:160]
                                        if len(entry) >= 3:
                                            break
                            pending_tools.append(entry)
                raw_reply = obj.get("content")
                if isinstance(raw_reply, dict):
                    raw_reply = raw_reply.get("response") or raw_reply.get("text") or ""
                reply = str(raw_reply or "").strip()
                if reply:
                    messages.append(
                        {
                            "uuid": f"agy-{cid}-line-{line_no}",
                            "sender": "assistant",
                            "created_at": created_at,
                            "text_clean": reply,
                            "thinking": "\n\n".join(pending_thinking).strip(),
                            "tool_summary": pending_tools,
                        }
                    )
                    pending_thinking, pending_tools = [], []

    artifacts: list[dict[str, Any]] = []
    for md in sorted(p for p in conv_dir.iterdir() if _is_markdown_name(p.name)):
        md_st = md.stat()
        if not stat.S_ISREG(md_st.st_mode):
            continue
        body = md.read_text(encoding="utf-8", errors="replace").strip()
        if len(body) >= 80:
            artifacts.append(
                {
                    "tool_name": "antigravity_artifact",
                    "title": md.name,
                    "file_path": str(md),
                    "content": body,
                    "created_at": datetime.fromtimestamp(md_st.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    return messages, artifacts


# ======================================================================
# Adapter 2: Claude Code (~/.claude/projects/*/*.jsonl)
# ======================================================================


def discover_claude_code_chats(
    claude_dir: Path | None = None,
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    root = (claude_dir or (Path.home() / ".claude")) / "projects"
    try:
        if not root.exists():
            return []
    except OSError as exc:
        _record_fs_error(errors, "claude-code", root, exc)
        return []
    items: list[dict[str, Any]] = []
    for jf in _iter_matching_files(root, ".jsonl", platform="claude-code", errors=errors):
        if jf.name.startswith("agent-"):
            continue
        cid = _stable_uuid("cc", jf.stem)
        try:
            st = jf.stat()
        except OSError as exc:
            _record_fs_error(errors, "claude-code", jf, exc, conv_id=cid)
            continue
        if st.st_size == 0:
            continue
        ws = jf.parent.name.strip("-").split("-")[-1] or jf.parent.name
        items.append(
            {
                "platform": "claude-code",
                "prefix": "CC",
                "conv_id": cid,
                "title": "",
                "workspace": ws,
                "path": jf,
                "sig": {"file": jf.name, "mtime_ns": st.st_mtime_ns, "size": st.st_size},
            }
        )
    return items


def parse_claude_code_item(item: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jf: Path = item["path"]
    cid = item["conv_id"]
    messages: list[dict[str, Any]] = []

    with jf.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rtype = obj.get("type")
            if rtype not in ("user", "assistant"):
                continue
            if obj.get("isMeta") or obj.get("isSidechain"):
                continue
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            mc = msg.get("content")
            created_at = obj.get("timestamp") or _iso_from_mtime(jf)

            texts: list[str] = []
            thinks: list[str] = []
            if isinstance(mc, str) and mc.strip():
                texts.append(mc.strip())
            elif isinstance(mc, list):
                for blk in mc:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "text" and (blk.get("text") or "").strip():
                        texts.append(blk["text"].strip())
                    elif blk.get("type") == "thinking" and (blk.get("thinking") or "").strip():
                        thinks.append(blk["thinking"].strip())
            clean = "\n\n".join(texts).strip()
            if not clean:
                continue
            messages.append(
                {
                    "uuid": f"cc-{cid}-line-{line_no}",
                    "sender": "human" if rtype == "user" else "assistant",
                    "created_at": created_at,
                    "text_clean": clean,
                    "thinking": "\n\n".join(thinks).strip(),
                    "tool_summary": [],
                }
            )
    return messages, []


# ======================================================================
# Adapter 3: Codex (~/.codex/sessions/**/*.jsonl)
# ======================================================================


def discover_codex_chats(
    codex_dir: Path | None = None,
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    root = (codex_dir or (Path.home() / ".codex")) / "sessions"
    try:
        if not root.exists():
            return []
    except OSError as exc:
        _record_fs_error(errors, "codex", root, exc)
        return []
    items: list[dict[str, Any]] = []
    for jf in _iter_matching_files(root, ".jsonl", platform="codex", errors=errors):
        cid = _stable_uuid("cdx", jf.stem)
        try:
            st = jf.stat()
        except OSError as exc:
            _record_fs_error(errors, "codex", jf, exc, conv_id=cid)
            continue
        if st.st_size == 0:
            continue
        items.append(
            {
                "platform": "codex",
                "prefix": "CDX",
                "conv_id": cid,
                "title": "",
                "workspace": "codex",
                "path": jf,
                "sig": {"file": jf.name, "mtime_ns": st.st_mtime_ns, "size": st.st_size},
            }
        )
    return items


def _strip_codex_user_boilerplate(text: str) -> str:
    cleaned = text.strip()
    while cleaned:
        updated = CODEX_USER_BOILERPLATE_RE.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            break
        cleaned = updated
    if cleaned.startswith("# AGENTS.md instructions"):
        return ""
    return cleaned


def parse_codex_item(item: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jf: Path = item["path"]
    cid = item["conv_id"]
    messages: list[dict[str, Any]] = []
    last_by_sender: dict[str, tuple[str, str]] = {}

    with jf.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            created_at = obj.get("timestamp") or _iso_from_mtime(jf)
            otype = obj.get("type")
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj

            if otype == "session_meta" and isinstance(payload, dict) and payload.get("cwd"):
                item["workspace"] = Path(str(payload["cwd"])).name or "codex"
                continue

            # Support both response_item(type=message) and direct role/content records
            role = None
            content = None
            source_kind = None
            if otype == "response_item" and isinstance(payload, dict) and payload.get("type") == "message":
                role = payload.get("role")
                content = payload.get("content")
                source_kind = "response_item"
            elif otype == "event_msg" and isinstance(payload, dict) and payload.get("type") in ("user_message", "agent_message"):
                role = "user" if payload["type"] == "user_message" else "assistant"
                content = payload.get("message")
                source_kind = "event_msg"
            elif obj.get("role") in ("user", "assistant"):
                role = obj["role"]
                content = obj.get("content")
                source_kind = "direct"

            if role not in ("user", "assistant") or source_kind is None:
                continue

            texts: list[str] = []
            if isinstance(content, str) and content.strip():
                t = _strip_codex_user_boilerplate(content) if role == "user" else content.strip()
                if t:
                    texts.append(t)
            elif isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") in ("input_text", "output_text", "text"):
                        t = (blk.get("text") or "").strip()
                        if role == "user" and blk.get("type") in ("input_text", "text"):
                            t = _strip_codex_user_boilerplate(t)
                        if t:
                            texts.append(t)
            clean = "\n\n".join(texts).strip()
            if not clean:
                continue
            # Avoid duplicating exact user/assistant lines emitted in both response_item and event_msg
            sender = "human" if role == "user" else "assistant"
            if messages and messages[-1]["sender"] == sender and messages[-1]["text_clean"] == clean:
                continue
            prev = last_by_sender.get(sender)
            if prev is not None and prev[1] == clean and prev[0] != source_kind:
                continue
            last_by_sender[sender] = (source_kind, clean)
            messages.append(
                {
                    "uuid": f"cdx-{cid}-line-{line_no}",
                    "sender": sender,
                    "created_at": created_at,
                    "text_clean": clean,
                    "thinking": "",
                    "tool_summary": [],
                }
            )
    return messages, []


# ======================================================================
# Unified Incremental Upsert
# ======================================================================


def _message_chunk_texts(name: str, message: dict[str, Any]) -> list[str]:
    body = (message["text_clean"][:MAX_MSG_INDEX_CHARS]
            if MAX_MSG_INDEX_CHARS > 0 else message["text_clean"])
    if not body:
        return []
    prefix = f"[{name}] ({message['created_at'][:10]}, {message['sender']}): "
    return [prefix + piece for piece in chunk_text(body, max_chars=800, overlap=120)]


def _artifact_chunk_texts(name: str, artifact: dict[str, Any]) -> list[str]:
    body = (artifact["content"][:MAX_ARTIFACT_INDEX_CHARS]
            if MAX_ARTIFACT_INDEX_CHARS > 0 else artifact["content"])
    prefix = f"[{name} | Artifact: {artifact['title']}] ({artifact['created_at'][:10]}): "
    return [prefix + piece for piece in chunk_text(body, max_chars=850, overlap=120)]


def _embedding_inputs(item: dict[str, Any], messages: list[dict[str, Any]],
                      artifacts: list[dict[str, Any]]) -> list[str]:
    """Return the exact text that the chunk writer will index and embed."""
    name = _display_name(item, messages)
    return ([text for message in messages for text in _message_chunk_texts(name, message)]
            + [text for artifact in artifacts for text in _artifact_chunk_texts(name, artifact)])


def _display_name(item: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    raw_title = (item.get("title") or "").strip()
    if not raw_title:
        first_h = next((m["text_clean"] for m in messages if m["sender"] == "human"), "")
        raw_title = first_h.splitlines()[0][:55].strip() if first_h else f"{item['prefix']} {item['conv_id'][:8]}"
    return f"[{item['prefix']}:{item['workspace']}] {raw_title}"


def _prepare_embeddings(conn: sqlite3.Connection, embedder: EmbeddingEngine,
                        item: dict[str, Any], messages: list[dict[str, Any]],
                        artifacts: list[dict[str, Any]], force: bool) -> dict[str, bytes]:
    inputs = _embedding_inputs(item, messages, artifacts)
    blobs: dict[str, bytes] = {}
    if not force:
        needed = set(inputs)
        for text, blob in conn.execute(
            "SELECT text, embedding FROM chunks WHERE conversation_uuid = ? "
            "AND source_type IN ('message', 'extracted_artifact') AND embedding IS NOT NULL",
            (item["conv_id"],),
        ):
            if text in needed:
                blobs[text] = blob
    missing = list(dict.fromkeys(text for text in inputs if text not in blobs))
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        matrix = embedder.embed_passages(batch, batch_size=64)
        blobs.update((text, matrix[index].tobytes()) for index, text in enumerate(batch))
    return blobs


def upsert_synced_conversation(
    conn: sqlite3.Connection,
    embedder: EmbeddingEngine,
    item: dict[str, Any],
    messages: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
    force: bool = False,
    prepared_embeddings: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    conv_id = item["conv_id"]
    short_id = conv_id[:8]
    prefix_tag = item["prefix"]
    ws = item["workspace"]
    display_name = _display_name(item, messages)
    summary = f"{item['platform']} conversation | workspace={ws} | id={conv_id}"
    created_at = next((m["created_at"] for m in messages if m["created_at"]), datetime.now(timezone.utc).isoformat())
    updated_at = next((m["created_at"] for m in reversed(messages) if m["created_at"]), created_at)
    total_text_chars = sum(len(m["text_clean"]) for m in messages)

    # Detect unchanged leading message prefix for true append-only incremental indexing
    prefix_len = 0
    existing_conv = conn.execute(
        "SELECT name FROM conversations WHERE uuid = ?", (conv_id,)
    ).fetchone()
    if not force and existing_conv is not None and existing_conv[0] == display_name:
        existing_msgs = conn.execute(
            """
            SELECT uuid, seq_index, sender, text_clean, created_at, thinking, tool_summary
            FROM messages
            WHERE conversation_uuid = ?
            ORDER BY seq_index
            """,
            (conv_id,),
        ).fetchall()
        for old_row, new_m in zip(existing_msgs, messages):
            if (
                old_row[0] == new_m["uuid"]
                and old_row[1] == prefix_len
                and old_row[2] == new_m["sender"]
                and old_row[3] == new_m["text_clean"]
                and old_row[4] == new_m["created_at"]
                and old_row[5] == new_m["thinking"]
                and old_row[6] == json.dumps(new_m["tool_summary"], ensure_ascii=False)
            ):
                prefix_len += 1
            else:
                break

    incremental = prefix_len > 0
    if incremental:
        sync_mode = "incremental_append"
        conn.execute(
            "DELETE FROM messages WHERE conversation_uuid = ? AND seq_index >= ?",
            (conv_id, prefix_len),
        )
        conn.execute(
            """
            DELETE FROM chunks
            WHERE conversation_uuid = ? AND source_type = 'message' AND message_index > ?
            """,
            (conv_id, prefix_len),
        )
        conn.execute(
            """
            UPDATE conversations
            SET summary = ?, created_at = ?, updated_at = ?,
                message_count = ?, main_branch_count = ?,
                total_text_chars = ?, artifact_count = ?
            WHERE uuid = ?
            """,
            (
                summary,
                created_at,
                updated_at,
                len(messages),
                len(messages),
                total_text_chars,
                len(artifacts),
                conv_id,
            ),
        )
        existing_arts = conn.execute(
            """
            SELECT file_path, title, content, tool_name, created_at, message_uuid
            FROM extracted_artifacts
            WHERE conversation_uuid = ?
            ORDER BY id
            """,
            (conv_id,),
        ).fetchall()
        anchor_uuid = messages[0]["uuid"] if messages else f"{prefix_tag.lower()}-{conv_id}-art"
        new_art_sig = [(a["file_path"], a["title"], a["content"], a["tool_name"],
                        a["created_at"], anchor_uuid) for a in artifacts]
        old_art_sig = [tuple(r) for r in existing_arts]
        rebuild_artifacts = new_art_sig != old_art_sig
        if rebuild_artifacts:
            conn.execute(
                "DELETE FROM chunks WHERE conversation_uuid = ? AND source_type = 'extracted_artifact'",
                (conv_id,),
            )
            conn.execute(
                "DELETE FROM extracted_artifacts WHERE conversation_uuid = ?",
                (conv_id,),
            )
    else:
        sync_mode = "full_rebuild"
        rebuild_artifacts = True
        conn.execute("DELETE FROM chunks WHERE conversation_uuid = ?", (conv_id,))
        conn.execute("DELETE FROM attachments WHERE conversation_uuid = ?", (conv_id,))
        conn.execute("DELETE FROM extracted_artifacts WHERE conversation_uuid = ?", (conv_id,))
        conn.execute("DELETE FROM messages WHERE conversation_uuid = ?", (conv_id,))
        conn.execute("DELETE FROM conversations WHERE uuid = ?", (conv_id,))
        conn.execute(
            """
            INSERT INTO conversations(
                uuid, short_id, name, summary, created_at, updated_at,
                message_count, main_branch_count, has_branches,
                total_text_chars, attachment_count, artifact_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0, ?)
            """,
            (
                conv_id,
                short_id,
                display_name,
                summary,
                created_at,
                updated_at,
                len(messages),
                len(messages),
                total_text_chars,
                len(artifacts),
            ),
        )

    chunk_rows: list[dict[str, Any]] = []
    for idx in range(prefix_len, len(messages)):
        m = messages[idx]
        turn_idx = idx + 1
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
                conv_id,
                idx,
                turn_idx,
                m["sender"],
                m["created_at"],
                m["created_at"],
                m["text_clean"],
                m["thinking"],
                json.dumps(m["tool_summary"], ensure_ascii=False),
            ),
        )
        for text in _message_chunk_texts(display_name, m):
            chunk_rows.append(
                {
                    "source_type": "message",
                    "source_id": m["uuid"],
                    "conversation_uuid": conv_id,
                    "conversation_name": display_name,
                    "message_uuid": m["uuid"],
                    "message_index": turn_idx,
                    "sender": m["sender"],
                    "created_at": m["created_at"],
                    "title": display_name,
                    "text": text,
                }
            )

    if rebuild_artifacts:
        anchor_uuid = messages[0]["uuid"] if messages else f"{prefix_tag.lower()}-{conv_id}-art"
        for art in artifacts:
            body = art["content"]
            cur = conn.execute(
                """
                INSERT INTO extracted_artifacts(
                    conversation_uuid, message_uuid, tool_name,
                    title, file_path, content, char_len, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conv_id,
                    anchor_uuid,
                    art["tool_name"],
                    art["title"],
                    art["file_path"],
                    body,
                    len(body),
                    art["created_at"],
                ),
            )
            eart_id = str(cur.lastrowid)
            for text in _artifact_chunk_texts(display_name, art):
                chunk_rows.append(
                    {
                        "source_type": "extracted_artifact",
                        "source_id": eart_id,
                        "conversation_uuid": conv_id,
                        "conversation_name": display_name,
                        "message_uuid": anchor_uuid,
                        "message_index": None,
                        "sender": "assistant",
                        "created_at": art["created_at"],
                        "title": f"{display_name} — {art['title']}",
                        "text": text,
                    }
                )

    if chunk_rows:
        fts_list = [tokenize_for_fts(c["text"]) for c in chunk_rows]
        blobs: list[bytes] = []
        if prepared_embeddings is not None:
            blobs = [prepared_embeddings[c["text"]] for c in chunk_rows]
        else:
            for start in range(0, len(chunk_rows), 128):
                end = min(start + 128, len(chunk_rows))
                mat = embedder.embed_passages([c["text"] for c in chunk_rows[start:end]], batch_size=64)
                for i in range(end - start):
                    blobs.append(mat[i].tobytes())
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
                    fts_list[i],
                    blobs[i],
                )
                for i, c in enumerate(chunk_rows)
            ],
        )

    return {
        "platform": item["platform"],
        "conversation_id": conv_id,
        "short_id": short_id,
        "name": display_name,
        "sync_mode": sync_mode,
        "messages": len(messages),
        "reused_messages": prefix_len,
        "new_messages": len(messages) - prefix_len,
        "artifacts": len(artifacts),
        "chunks": len(chunk_rows),
    }


from collections.abc import Callable


def sync_local_agents(
    db_path: Path = DB_PATH,
    platforms: str = DEFAULT_SYNC_PLATFORMS,
    force: bool = False,
    quiet: bool = False,
    model_cache_dir: Path = MODEL_CACHE_DIR,
    antigravity_dir: Path | str | Sequence[Path | str] | None = None,
    claude_dir: Path | None = None,
    codex_dir: Path | None = None,
    embedder_factory: Callable[[str], EmbeddingEngine] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = db_path.parent / ".sync_local_agents.lock"

    want = (
        {"antigravity", "claude-code", "codex"}
        if platforms.strip().lower() == "auto"
        else {p.strip().lower() for p in platforms.split(",") if p.strip()}
    )

    with lock_file.open("a+b") as lf:
        try:
            if sys.platform == "win32":
                # Lock the same byte even when the file is empty or already exists.
                lf.seek(0)
                msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            contention = (
                exc.errno == errno.EACCES
                if sys.platform == "win32"
                else isinstance(exc, BlockingIOError)
            )
            if not contention:
                raise
            return {"status": "skipped_locked", "message": "Another sync is already running."}

        discovered: list[dict[str, Any]] = []
        skipped_errors: list[dict[str, str]] = []
        if "antigravity" in want:
            discovered.extend(_call_discover(discover_antigravity_chats, antigravity_dir, skipped_errors))
        if "claude-code" in want:
            discovered.extend(_call_discover(discover_claude_code_chats, claude_dir, skipped_errors))
        if "codex" in want:
            discovered.extend(_call_discover(discover_codex_chats, codex_dir, skipped_errors))
        if skipped_errors and not quiet:
            for err in skipped_errors:
                label = err["conv_id"][:8] or Path(err["path"]).name or err["path"]
                print(
                    f"[sync] warning: skipped {err['platform']} {label}: {err['error']}",
                    file=sys.stderr,
                    flush=True,
                )

        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            state_row = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (SYNC_STATE_KEY,)
            ).fetchone()
            sync_state: dict[str, Any] = json.loads(state_row[0]) if state_row else {}

            index_meta = dict(conn.execute(
                "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_dim', 'built_at')"
            ))
            model_name = index_meta.get("embedding_model", DEFAULT_EMBED_MODEL)
            embedder: EmbeddingEngine | None = None

            synced: list[dict[str, Any]] = []
            skipped_unchanged = 0
            pending: list[tuple[dict[str, Any], list[dict[str, Any]],
                                list[dict[str, Any]], dict[str, bytes]]] = []

            parsers = {
                "antigravity": parse_antigravity_item,
                "claude-code": parse_claude_code_item,
                "codex": parse_codex_item,
            }

            for item in discovered:
                cid = item["conv_id"]
                sig = item["sig"]
                if not force and sync_state.get(cid) == sig:
                    skipped_unchanged += 1
                    continue

                try:
                    messages, artifacts = parsers[item["platform"]](item)
                except OSError as exc:
                    err_path = _error_path(exc, Path(item.get("path", "")))
                    _record_fs_error(skipped_errors, item["platform"], err_path, exc, conv_id=cid)
                    if not quiet:
                        print(
                            f"[sync] warning: skipped {item['platform']} {cid[:8]} "
                            f"({err_path.name or err_path}): {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    continue
                if not messages and not artifacts:
                    sync_state[cid] = sig
                    continue

                if embedder is None:
                    embedder = (
                        embedder_factory(model_name)
                        if embedder_factory is not None
                        else EmbeddingEngine(
                            model_name=model_name, cache_dir=model_cache_dir
                        )
                    )

                prepared = _prepare_embeddings(conn, embedder, item, messages, artifacts, force)
                pending.append((item, messages, artifacts, prepared))
                sync_state[cid] = sig

            conn.execute("BEGIN IMMEDIATE")
            current_meta = dict(conn.execute(
                "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_dim', 'built_at')"
            ))
            if current_meta != index_meta:
                raise RuntimeError("Embedding index changed while transcript vectors were prepared; retry sync")
            blob_dims = {
                len(blob) // 4
                for _, _, _, prepared in pending
                for blob in prepared.values()
                if blob
            }
            if len(blob_dims) > 1:
                raise RuntimeError(
                    f"Inconsistent embedding dimensions prepared during sync: {sorted(blob_dims)}"
                )
            actual_dim = next(iter(blob_dims), 0)
            if actual_dim > 0:
                existing_dim = int(current_meta.get("embedding_dim") or "0")
                if existing_dim == 0:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)",
                        (str(actual_dim),),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                        (model_name,),
                    )
                elif existing_dim != actual_dim:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: index expects {existing_dim}, got {actual_dim}"
                    )
            for item, messages, artifacts, prepared in pending:
                res = upsert_synced_conversation(
                    conn, embedder, item, messages, artifacts, force=force,
                    prepared_embeddings=prepared,
                )
                synced.append(res)
                if not quiet:
                    print(
                        f"[sync] {res['name']} ({res['short_id']}): "
                        f"{res['messages']} turns, {res['artifacts']} artifacts, {res['chunks']} chunks",
                        flush=True,
                    )

            stats = refresh_meta_stats(conn) if synced else None
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                (SYNC_STATE_KEY, json.dumps(sync_state, ensure_ascii=False)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_local_sync', ?)",
                (datetime.now(timezone.utc).isoformat(),),
            )
            conn.commit()
        finally:
            conn.close()

    return {
        "status": "ok",
        "platforms": sorted(want),
        "elapsed_seconds": round(time.time() - t0, 2),
        "synced_count": len(synced),
        "skipped_unchanged": skipped_unchanged,
        "skipped_errors": len(skipped_errors),
        "errors": skipped_errors,
        "synced": synced,
        "updated_stats": stats,
    }


def main() -> None:
    from config import INSTANCE_NAME, SYNC_VIA_DAEMON

    parser = argparse.ArgumentParser(
        description="Incrementally sync local Antigravity, Claude Code, and Codex conversations into memory.db."
    )
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument(
        "--platforms",
        type=str,
        default=DEFAULT_SYNC_PLATFORMS,
        help="auto or comma-separated: antigravity,claude-code,codex",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--via-daemon",
        action="store_true",
        default=SYNC_VIA_DAEMON,
        help="Trigger sync through a running shared local-memory daemon when available, falling back to local sync.",
    )
    args = parser.parse_args()

    res: dict[str, Any] | None = None
    if args.via_daemon:
        from daemon import try_sync_via_daemon

        res = try_sync_via_daemon(
            db_path=args.db,
            data_dir=DATA_DIR,
            instance=INSTANCE_NAME,
            platforms=args.platforms,
            force=args.force,
        )
    if res is None:
        res = sync_local_agents(
            db_path=args.db, platforms=args.platforms, force=args.force, quiet=args.quiet
        )
    if not args.quiet or res.get("synced_count", 0) > 0 or res.get("skipped_errors", 0) > 0:
        err_suffix = f" errors={res['skipped_errors']}" if res.get("skipped_errors", 0) > 0 else ""
        print(
            f"[sync] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"status={res['status']} synced={res.get('synced_count', 0)} "
            f"unchanged={res.get('skipped_unchanged', 0)} "
            f"elapsed={res.get('elapsed_seconds', 0)}s{err_suffix}",
            flush=True,
        )


if __name__ == "__main__":
    main()
