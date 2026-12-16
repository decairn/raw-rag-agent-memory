"""Local Python MCP Server for Raw-RAG Long-Term Agent Memory (Antigravity, Claude Code, Codex)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure sibling modules resolve cleanly regardless of caller's CWD
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_env import configure_blas_threads

configure_blas_threads()

from config import (
    DAEMON_HOST,
    DAEMON_IDLE_TIMEOUT,
    DAEMON_PATH,
    DAEMON_PORT,
    DAEMON_TOKEN,
    DATA_DIR,
    DB_PATH,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_RERANK_MODEL,
    DEFAULT_SYNC_PLATFORMS,
    DEFAULT_TRANSPORT,
    GLOBAL_RULE_PATH,
    INSTANCE_NAME,
    MEMORY_HOME,
    MODEL_CACHE_DIR,
    RULE_LIMIT_BYTES,
    RULE_WARN_BYTES,
    SCRIPTS_DIR,
)


def _resolve_idle_timeout(explicit: float | None, *, default_if_unset: float) -> float:
    if explicit is not None:
        return float(explicit)
    if os.environ.get("LOCAL_MEMORY_DAEMON_IDLE_TIMEOUT", "").strip():
        return DAEMON_IDLE_TIMEOUT
    return default_if_unset


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Raw-RAG Agent Memory MCP server (stdio, streamable-http daemon, or stdio proxy)."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "proxy"),
        default=DEFAULT_TRANSPORT,
        help="Transport mode: stdio (default), streamable-http (shared daemon), or proxy (lightweight stdio bridge).",
    )
    parser.add_argument(
        "--host",
        default=DAEMON_HOST,
        help="Daemon bind/connect host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DAEMON_PORT,
        help="Daemon port (0 = auto-assign ephemeral port).",
    )
    parser.add_argument(
        "--path",
        default=DAEMON_PATH,
        help="Streamable HTTP endpoint path (default: /mcp).",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Auto-exit daemon after N idle seconds (0 = stay running; proxy auto-start defaults to 1800).",
    )
    parser.add_argument(
        "--token",
        default=DAEMON_TOKEN,
        help="Bearer token for daemon HTTP auth (default: auto-generated per daemon).",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable bearer token auth for loopback-only daemon.",
    )
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Explicitly allow binding the HTTP daemon to a non-loopback host.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Override path to the owner-only daemon state JSON file.",
    )
    return parser


def _requested_transport(argv: list[str], default: str = DEFAULT_TRANSPORT) -> str:
    selected = (default or "stdio").strip().lower() or "stdio"
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--transport" and i + 1 < len(argv):
            selected = argv[i + 1].strip().lower()
            i += 2
            continue
        if arg.startswith("--transport="):
            selected = arg.split("=", 1)[1].strip().lower()
        i += 1
    return selected


def _run_proxy_cli(argv: list[str]) -> int:
    args = _build_arg_parser().parse_args(argv)
    from daemon import run_stdio_proxy

    try:
        return run_stdio_proxy(
            server_script=Path(__file__).resolve(),
            db_path=DB_PATH,
            data_dir=DATA_DIR,
            instance=INSTANCE_NAME,
            host=args.host,
            port=args.port,
            path=args.path,
            idle_timeout=_resolve_idle_timeout(args.idle_timeout, default_if_unset=1800.0),
            token=args.token,
            no_auth=args.no_auth,
            allow_non_loopback=args.allow_non_loopback,
            state_file=args.state_file,
            extra_env={
                "LOCAL_MEMORY_HOME": str(MEMORY_HOME),
                "LOCAL_MEMORY_DATA_DIR": str(DATA_DIR),
                "LOCAL_MEMORY_DB_PATH": str(DB_PATH),
                "LOCAL_MEMORY_MODEL_CACHE": str(MODEL_CACHE_DIR),
                "LOCAL_MEMORY_INSTANCE": INSTANCE_NAME,
            },
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    requested_transport = _requested_transport(sys.argv[1:], DEFAULT_TRANSPORT)
    if requested_transport == "proxy":
        sys.exit(_run_proxy_cli(sys.argv[1:]))

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from embeddings import RerankEngine, inference_stats
from resource_stats import get_memory_stats as get_process_memory_stats, get_storage_stats
from search import MemoryStore
from sync_local_agents import sync_local_agents
from usage_stats import get_usage_stats, record_search

mcp = _MCPServer(
    "local-memory",
    instructions=(
        "Local offline Raw-RAG long-term memory server indexing historical chat exports, "
        "local coding-agent conversations (Antigravity, Claude Code, Codex), attachments, "
        "extracted artifacts, and writable persistent memory notes. "
        "Use search_memory for hybrid + Cross-Encoder reranked chronological retrieval, "
        "list_conversations to browse chats, and get_conversation / get_conversation_outline "
        "to seamlessly resume any historical conversation."
    ),
)

store = MemoryStore(db_path=DB_PATH, model_cache_dir=MODEL_CACHE_DIR)


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def check_global_rule_guard(
    path: Path = GLOBAL_RULE_PATH,
    warn_bytes: int = RULE_WARN_BYTES,
    limit_bytes: int = RULE_LIMIT_BYTES,
) -> dict[str, Any]:
    """Fast stat() check on the agent's global rules file; emits a warning only when >= warn_bytes."""
    try:
        size = path.stat().st_size
    except OSError:
        return {
            "path": str(path),
            "bytes": 0,
            "limit_bytes": limit_bytes,
            "warning": None,
        }
    warning = None
    if size >= warn_bytes:
        warning = (
            f"{path.name} ({path}) is {size:,} / {limit_bytes:,} bytes "
            f"(>= {warn_bytes:,} B threshold). At the end of this reply, briefly ask the user "
            "if they want to run a hot/cold archiving cleanup (archiving stale details to "
            "local-memory via add_memory_note and slimming the global rules file back down to ~14-15 KB)."
        )
    return {
        "path": str(path),
        "bytes": size,
        "limit_bytes": limit_bytes,
        "warning": warning,
    }


def _attach_guard(payload: dict[str, Any]) -> dict[str, Any]:
    guard = check_global_rule_guard()
    if guard["warning"]:
        payload["global_memory_warning"] = guard["warning"]
    return payload


@mcp.tool()
def search_memory(
    query: str,
    mode: str = "hybrid",
    top_k: int = 12,
    conversation_id: str | None = None,
    source_types: str | None = None,
    include_attachments: bool = True,
    date_from: str | None = None,
    date_to: str | None = None,
    rerank: bool = True,
    expand_turns: bool = True,
    sort_output: str = "chronological",
    diverse: bool = True,
) -> str:
    """Search across all indexed conversations, attachments, extracted artifacts, and memory notes.

    Implements a Raw-RAG pipeline (arXiv:2610.30755) + residual complementary evidence
    selection (arXiv:2610.15642): hybrid bi-encoder + FTS5 BM25 recall -> local multilingual
    Cross-Encoder reranking -> residual diversity selection -> display-time complete-turn expansion
    -> chronological ordering so temporal state updates are preserved clearly.

    Args:
        query: Search query in any supported language (supports semantic concepts and exact IDs/terms).
        mode: Stage-1 recall mode: "hybrid" (recommended, RRF fusion of local ONNX embeddings + SQLite FTS5 BM25), "semantic", or "keyword".
        top_k: Number of final reranked memory items to return (1-30, default 12).
        conversation_id: Optional conversation UUID, 8-char short ID, or title substring to restrict search.
        source_types: Optional comma-separated filter from: message, attachment, extracted_artifact, claude_memory, memory_note.
        include_attachments: Whether to include uploaded attachments in results (default True).
        date_from: Optional lower date bound (YYYY-MM-DD).
        date_to: Optional upper date bound (YYYY-MM-DD).
        rerank: Apply local Cross-Encoder reranker (BAAI/bge-reranker-v2-m3-int8) to top stage-1 candidates (default True).
        expand_turns: Expand matched message chunks to complete source turns + preceding user prompt when assistant matched (default True).
        sort_output: Output order for the selected top_k items: "chronological" (default, oldest->newest to preserve state evolution) or "relevance".
        diverse: Apply residual complementary evidence selection to avoid redundant hits crowding out secondary entities in multi-topic queries (default True).
    """
    src_list = [s.strip() for s in source_types.split(",") if s.strip()] if source_types else None
    res = store.search_memory(
        query=query,
        mode=mode,
        top_k=top_k,
        conversation_id=conversation_id,
        source_types=src_list,
        include_attachments=include_attachments,
        date_from=date_from,
        date_to=date_to,
        rerank=rerank,
        rerank_candidates=DEFAULT_RERANK_CANDIDATES,
        expand_turns=expand_turns,
        sort_output=sort_output,
        diverse=diverse,
    )
    response = _dump(_attach_guard(res))
    try:
        record_search(DB_PATH, has_results=bool(res["results"]))
    except Exception:
        logging.exception("Could not record completed memory search")
    return response


@mcp.tool()
def list_conversations(
    keyword: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: str = "updated_at",
    limit: int = 30,
    offset: int = 0,
) -> str:
    """List and filter indexed conversations by keyword, date range, or length.

    Args:
        keyword: Optional keyword matched against titles, summaries, and full conversation content.
        date_from: Optional start date filter (YYYY-MM-DD, matches updated_at >= date_from).
        date_to: Optional end date filter (YYYY-MM-DD, matches created_at <= date_to).
        sort_by: Sort order: "updated_at" (default), "created_at", "message_count", or "total_text_chars".
        limit: Max conversations to return (1-100, default 30).
        offset: Pagination offset (default 0).
    """
    res = store.list_conversations(
        keyword=keyword,
        date_from=date_from,
        date_to=date_to,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )
    return _dump(res)


@mcp.tool()
def get_conversation_outline(conversation_id: str) -> str:
    """Get the structural outline of a conversation before loading it in full.

    Shows metadata, branching status, attachments, extracted artifacts, and a numbered preview
    of every user prompt turn so you can jump straight to relevant sections.

    Args:
        conversation_id: Full UUID, 8-char short_id (from list_conversations/search_memory), or unique title substring.
    """
    return _dump(store.get_conversation_outline(conversation_id))


@mcp.tool()
def get_conversation(
    conversation_id: str,
    mode: str = "range",
    start_turn: int = 1,
    limit_turns: int = 30,
    branch: str = "latest",
    include_attachments: bool = True,
    include_thinking: bool = False,
    include_tools: bool = False,
    max_chars: int = 60000,
) -> str:
    """Fetch verbatim turns of a single historical conversation to seamlessly continue it.

    Supports full retrieval (for short/medium chats), paginated ranges, and "tail" mode
    (grabbing the latest N turns of a long chat to resume right where it left off).

    Args:
        conversation_id: Full UUID, 8-char short_id, or unique title substring.
        mode: "range" (from start_turn forward) or "tail" (last limit_turns messages).
        start_turn: 1-based starting turn index when mode="range" (default 1).
        limit_turns: Maximum number of turns to fetch per call (1-200, default 30).
        branch: "latest" (default, follows active parent_message_uuid chain) or "all" (raw sequence including alternative branches).
        include_attachments: Include attachment text inline (very long attachments show preview + attachment_id).
        include_thinking: Include internal thinking blocks if present (default False).
        include_tools: Include compact summary of tools invoked in each turn (default False).
        max_chars: Response size cap to protect context window (default 60000).
    """
    return _dump(
        store.get_conversation(
            conversation_id=conversation_id,
            mode=mode,
            start_turn=start_turn,
            limit_turns=limit_turns,
            branch=branch,
            include_attachments=include_attachments,
            include_thinking=include_thinking,
            include_tools=include_tools,
            max_chars=max_chars,
        )
    )


@mcp.tool()
def get_message_context(
    conversation_id: str,
    message_index: int,
    window: int = 3,
    include_attachments: bool = True,
) -> str:
    """Expand the surrounding turns around a specific message hit returned by search_memory.

    Args:
        conversation_id: Full UUID, 8-char short_id, or title substring.
        message_index: 1-based turn index reported by search_memory.
        window: Number of turns before and after message_index to return (0-15, default 3).
        include_attachments: Whether to include attachments on those turns (default True).
    """
    return _dump(
        store.get_message_context(
            conversation_id=conversation_id,
            message_index=message_index,
            window=window,
            include_attachments=include_attachments,
        )
    )


@mcp.tool()
def get_attachment(
    attachment_id: int,
    offset: int = 0,
    max_chars: int = 30000,
) -> str:
    """Read the full text of an uploaded attachment from an indexed conversation.

    Args:
        attachment_id: Numeric attachment_id returned by get_conversation or get_conversation_outline.
        offset: Character offset for paging very large attachments (default 0).
        max_chars: Maximum characters to return per call (default 30000).
    """
    return _dump(
        store.get_attachment(
            attachment_id=attachment_id, offset=offset, max_chars=max_chars
        )
    )


@mcp.tool()
def list_exports_and_artifacts(
    kind: str | None = None,
    conversation_id: str | None = None,
    keyword: str | None = None,
    limit: int = 40,
) -> str:
    """Browse exported memory/project metadata AND extracted in-chat documents/artifacts.

    Args:
        kind: Optional filter: "memory_file", "project", "artifact_meta", "extracted_artifact", or None for both.
        conversation_id: Optional conversation filter when listing extracted_artifacts.
        keyword: Optional keyword filter on title/path/content.
        limit: Max extracted artifacts to return (default 40).
    """
    if kind == "extracted_artifact":
        return _dump(
            store.list_extracted_artifacts(
                conversation_id=conversation_id, keyword=keyword, limit=limit
            )
        )
    if kind in ("memory_file", "project", "artifact_meta"):
        return _dump(store.list_exports(kind=kind, keyword=keyword))
    return _dump(
        {
            "exports": store.list_exports(keyword=keyword),
            "extracted_artifacts": store.list_extracted_artifacts(
                conversation_id=conversation_id, keyword=keyword, limit=limit
            ),
        }
    )


@mcp.tool()
def get_extracted_artifact(
    artifact_id: int,
    offset: int = 0,
    max_chars: int = 30000,
) -> str:
    """Read the full content of an extracted document, handoff note, or artifact created in a chat.

    Args:
        artifact_id: Numeric id from list_exports_and_artifacts or get_conversation_outline.
        offset: Character offset for paging (default 0).
        max_chars: Max characters to return per call (default 30000).
    """
    return _dump(
        store.get_extracted_artifact(
            artifact_id=artifact_id, offset=offset, max_chars=max_chars
        )
    )


@mcp.tool()
def add_memory_note(
    title: str,
    content: str,
    category: str = "general",
    tags: str = "",
) -> str:
    """Persist a new long-term memory note into the local database and immediately index it for semantic + keyword search.

    Use this for lasting preferences, project milestones, decisions, or detailed context archived
    from the hot global rules file.

    Args:
        title: Short descriptive title for the memory note.
        content: Detailed factual content to store (include explicit dates for temporal accuracy).
        category: Category label, e.g. "project", "architecture", "preference", "decision", "general".
        tags: Optional comma-separated tags.
    """
    return _dump(
        _attach_guard(
            store.add_memory_note(
                title=title, content=content, category=category, tags=tags
            )
        )
    )


@mcp.tool()
def list_memory_notes(category: str | None = None, limit: int = 50) -> str:
    """List persistent memory notes stored in the local database.

    Args:
        category: Optional category filter.
        limit: Max notes to return (default 50).
    """
    return _dump(store.list_memory_notes(category=category, limit=limit))


@mcp.tool()
def delete_memory_note(note_id: int) -> str:
    """Delete a persistent memory note and remove its search chunks.

    Args:
        note_id: Numeric note_id from list_memory_notes.
    """
    return _dump(store.delete_memory_note(note_id=note_id))


@mcp.tool()
def sync_local_conversations(
    platforms: str = DEFAULT_SYNC_PLATFORMS,
    force: bool = False,
) -> str:
    """Incrementally sync local coding-agent conversations (Antigravity, Claude Code, Codex) into memory.db.

    Normally runs automatically in the background via OS scheduler (0 LLM tokens),
    but can be triggered on demand anytime.

    Args:
        platforms: "auto" (all detected agents) or comma-separated subset of "antigravity,claude-code,codex".
        force: If True, re-index all detected conversations even if unchanged (default False).
    """
    res = sync_local_agents(
        db_path=DB_PATH,
        platforms=platforms,
        force=force,
        quiet=True,
        model_cache_dir=MODEL_CACHE_DIR,
        embedder_factory=store._get_embedder,
    )
    return _dump(_attach_guard(res))


def _get_rerank_queue_stats() -> dict[str, Any]:
    reranker = getattr(store, "_reranker", None)
    if reranker is not None:
        return reranker.queue_stats()
    return RerankEngine.default_queue_stats()


def _handle_daemon_sync(platforms: str | None = None, force: bool = False) -> dict[str, Any]:
    return sync_local_agents(
        db_path=DB_PATH,
        platforms=platforms or DEFAULT_SYNC_PLATFORMS,
        force=force,
        quiet=True,
        model_cache_dir=MODEL_CACHE_DIR,
        embedder_factory=store._get_embedder,
    )


@mcp.tool()
def get_memory_stats() -> str:
    """Return corpus metadata, search usage, disk footprint, and server process memory."""
    as_of = datetime.now(timezone.utc)
    meta = store.get_meta()
    stats = json.loads(meta.get("stats_json", "{}")) if meta.get("stats_json") else {}
    guard = check_global_rule_guard()
    payload: dict[str, Any] = {
        "instance": INSTANCE_NAME,
        "default_sync_platforms": DEFAULT_SYNC_PLATFORMS,
        "db_path": str(DB_PATH),
        "embedding_model": meta.get("embedding_model"),
        "embedding_dim": int(meta.get("embedding_dim") or 0),
        "rerank_model": DEFAULT_RERANK_MODEL,
        "rerank_candidates": DEFAULT_RERANK_CANDIDATES,
        "rerank_queue": _get_rerank_queue_stats(),
        "inference": inference_stats(),
        "built_at": meta.get("built_at"),
        "last_local_sync": meta.get("last_local_sync"),
        "global_rule_path": guard["path"],
        "global_rule_bytes": guard["bytes"],
        "global_rule_limit_bytes": guard["limit_bytes"],
        "global_rule_warn_bytes": RULE_WARN_BYTES,
        "stats": stats,
        "live_notes_count": store.list_memory_notes(limit=1000)["count"],
        "as_of_utc": as_of.isoformat().replace("+00:00", "Z"),
        "usage": get_usage_stats(DB_PATH, now=as_of),
        "storage": get_storage_stats(DB_PATH, MODEL_CACHE_DIR, DATA_DIR, SCRIPTS_DIR),
        "memory": get_process_memory_stats(),
    }
    if guard["warning"]:
        payload["global_memory_warning"] = guard["warning"]
    return _dump(payload)


def main(argv: list[str] | None = None) -> None:
    raw_argv = sys.argv[1:] if argv is None else argv
    args = _build_arg_parser().parse_args(raw_argv)
    if args.transport == "proxy":
        sys.exit(_run_proxy_cli(raw_argv))
    if args.transport == "streamable-http":
        from daemon import run_http_daemon

        try:
            run_http_daemon(
                mcp_server=mcp,
                db_path=DB_PATH,
                data_dir=DATA_DIR,
                instance=INSTANCE_NAME,
                host=args.host,
                port=args.port,
                path=args.path,
                idle_timeout=_resolve_idle_timeout(args.idle_timeout, default_if_unset=0.0),
                token=args.token,
                no_auth=args.no_auth,
                allow_non_loopback=args.allow_non_loopback,
                state_file=args.state_file,
                sync_handler=_handle_daemon_sync,
                get_queue_stats=_get_rerank_queue_stats,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr, flush=True)
            sys.exit(2)
        return
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
