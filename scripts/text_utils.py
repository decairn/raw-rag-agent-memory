"""Text cleaning, bilingual FTS5 tokenization, chunking, and branch resolution."""

from __future__ import annotations

import re
import warnings
from typing import Any

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import jieba

# Keep stdio strictly clean for MCP JSON-RPC transport
jieba.setLogLevel(60)

UNSUPPORTED_BLOCK_RE = re.compile(
    r"```\s*\n?This block is not supported on your current device yet\.\s*\n?```",
    re.MULTILINE,
)
ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-+/]*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def clean_message_content(msg: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    """Extract clean readable text, thinking text, and compact tool summaries from a message."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_summaries: list[dict[str, Any]] = []

    content = msg.get("content")
    if isinstance(content, list):
        for blk in content:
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
                    for key in ("path", "file_path", "title", "name", "query", "description", "command", "url", "skill"):
                        val = inp.get(key)
                        if isinstance(val, str) and val.strip():
                            summary[key] = val.strip()[:200]
                            if len(summary) >= 3:
                                break
                tool_summaries.append(summary)

    if text_parts:
        text_clean = "\n\n".join(text_parts)
    else:
        raw_text = msg.get("text") or ""
        text_clean = UNSUPPORTED_BLOCK_RE.sub("", raw_text)
        text_clean = re.sub(r"\n{3,}", "\n\n", text_clean).strip()

    thinking_text = "\n\n".join(thinking_parts).strip()
    return text_clean.strip(), thinking_text, tool_summaries


def extract_tool_artifacts(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract created documents, skills, scripts, and artifacts from tool_use blocks."""
    extracted: list[dict[str, Any]] = []
    content = msg.get("content")
    if not isinstance(content, list):
        return extracted

    for blk in content:
        if not isinstance(blk, dict) or blk.get("type") != "tool_use":
            continue
        tname = blk.get("name") or ""
        inp = blk.get("input")
        if not isinstance(inp, dict):
            continue

        if tname in ("create_file", "Write"):
            file_path = inp.get("path") or inp.get("file_path") or ""
            body = inp.get("file_text") or inp.get("content") or ""
            if isinstance(body, str) and len(body.strip()) >= 80:
                title = basename_like(str(file_path)) or tname
                extracted.append(
                    {
                        "tool_name": tname,
                        "title": title,
                        "file_path": str(file_path),
                        "content": body,
                    }
                )
        elif tname == "propose_skills":
            proposals = inp.get("proposals")
            if isinstance(proposals, list):
                for prop in proposals:
                    if not isinstance(prop, dict):
                        continue
                    sname = prop.get("name") or "proposed_skill"
                    sbody = prop.get("skillMd") or ""
                    if isinstance(sbody, str) and len(sbody.strip()) >= 50:
                        extracted.append(
                            {
                                "tool_name": "propose_skills",
                                "title": f"Skill: {sname}",
                                "file_path": f"skills/{sname}/SKILL.md",
                                "content": sbody,
                            }
                        )
        elif "artifact" in tname.lower() or "docs" in tname.lower():
            title = inp.get("title") or inp.get("name") or tname
            body = inp.get("content") or inp.get("code") or inp.get("markdown") or ""
            if isinstance(body, str) and len(body.strip()) >= 80:
                extracted.append(
                    {
                        "tool_name": tname,
                        "title": str(title),
                        "file_path": str(inp.get("id") or ""),
                        "content": body,
                    }
                )
    return extracted


def basename_like(path_str: str) -> str:
    if not path_str:
        return ""
    return path_str.rstrip("/").split("/")[-1]


def resolve_main_branch(messages: list[dict[str, Any]]) -> set[str]:
    """Identify message UUIDs on the active/latest main branch via parent_message_uuid."""
    if not messages:
        return set()

    by_uuid = {m["uuid"]: m for m in messages if m.get("uuid")}
    if not by_uuid:
        return set()

    linked = sum(1 for m in messages if m.get("parent_message_uuid") in by_uuid)
    if linked == 0:
        return set(by_uuid.keys())

    tip = max(
        enumerate(messages),
        key=lambda pair: (pair[1].get("created_at") or "", pair[0]),
    )[1]

    main_uuids: set[str] = set()
    cur: dict[str, Any] | None = tip
    seen: set[str] = set()
    while cur is not None:
        uid = cur.get("uuid")
        if not uid or uid in seen:
            break
        seen.add(uid)
        main_uuids.add(uid)
        parent_uid = cur.get("parent_message_uuid")
        cur = by_uuid.get(parent_uid) if parent_uid else None

    return main_uuids


def tokenize_for_fts(text: str) -> str:
    """Produce space-separated bilingual (CJK + ASCII/identifier) tokens for SQLite FTS5."""
    if not text:
        return ""
    tokens: list[str] = []
    for seg in CJK_RE.findall(text):
        for tok in jieba.cut_for_search(seg):
            tok = tok.strip()
            if tok:
                tokens.append(tok)
    for m in ASCII_TOKEN_RE.findall(text):
        ml = m.lower()
        tokens.append(ml)
        if any(sep in ml for sep in ("-", "_", ".", "/")):
            for sub in re.split(r"[-_./+]+", ml):
                if len(sub) >= 2 and sub != ml:
                    tokens.append(sub)
    return " ".join(tokens)


def build_fts_query(query: str) -> str:
    """Convert a free-text query into a safe SQLite FTS5 MATCH expression."""
    raw_tokens = tokenize_for_fts(query).split()
    seen: set[str] = set()
    clean_tokens: list[str] = []
    for tok in raw_tokens:
        t = re.sub(r'["\'\(\)\*\:\^]', "", tok).strip()
        if not t or t in seen:
            continue
        if len(t) == 1 and t.isascii() and not t.isdigit():
            continue
        seen.add(t)
        clean_tokens.append(t)

    if not clean_tokens:
        fallback = re.sub(r'["\'\(\)\*\:\^\s]+', " ", query).strip()
        if not fallback:
            return ""
        return " OR ".join(f'"{w}"' for w in fallback.split()[:8])

    return " OR ".join(f'"{t}"' for t in clean_tokens[:24])


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping, paragraph- and sentence-aware chunks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    current = ""

    def flush_current() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            if not current:
                current = para
            elif len(current) + 2 + len(para) <= max_chars:
                current = f"{current}\n\n{para}"
            else:
                prev = current
                flush_current()
                tail = prev[-overlap:].strip() if overlap > 0 and len(prev) > overlap else ""
                current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            if current:
                flush_current()
            sentences = re.split(r"(?<=[。！？.!?\n])\s*", para)
            buf = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) > max_chars:
                    if buf:
                        chunks.append(buf.strip())
                        buf = ""
                    step = max(1, max_chars - overlap)
                    for i in range(0, len(sent), step):
                        piece = sent[i : i + max_chars].strip()
                        if piece:
                            chunks.append(piece)
                elif not buf:
                    buf = sent
                elif len(buf) + 1 + len(sent) <= max_chars:
                    buf = f"{buf} {sent}"
                else:
                    chunks.append(buf.strip())
                    tail = buf[-overlap:].strip() if overlap > 0 and len(buf) > overlap else ""
                    buf = f"{tail} {sent}".strip() if tail else sent
            if buf.strip():
                chunks.append(buf.strip())

    flush_current()
    return chunks
