"""Environment-parameterized configuration for raw-rag-agent-memory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

MEMORY_HOME = Path(
    os.environ.get("LOCAL_MEMORY_HOME", SCRIPTS_DIR.parent)
).expanduser().resolve()

EXPORT_DIR = Path(
    os.environ.get("LOCAL_MEMORY_EXPORT_DIR", MEMORY_HOME)
).expanduser().resolve()

DATA_DIR = Path(
    os.environ.get("LOCAL_MEMORY_DATA_DIR", MEMORY_HOME / "data")
).expanduser().resolve()

DB_PATH = Path(
    os.environ.get("LOCAL_MEMORY_DB_PATH", DATA_DIR / "memory.db")
).expanduser().resolve()

MODEL_CACHE_DIR = Path(
    os.environ.get("LOCAL_MEMORY_MODEL_CACHE", DATA_DIR / "models")
).expanduser().resolve()

DEFAULT_EMBED_MODEL = os.environ.get(
    "LOCAL_MEMORY_EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

DEFAULT_RERANK_MODEL = os.environ.get(
    "LOCAL_MEMORY_RERANK_MODEL",
    "BAAI/bge-reranker-v2-m3-int8",
)

# Inference provider preferences are read at model launch by inference_providers.
# "auto" enables compatible installed GPU providers; false forces CPU only.
DEFAULT_USE_GPU = "auto"
DEFAULT_PROVIDERS = ""

DEFAULT_RERANK_CANDIDATES = int(
    os.environ.get("LOCAL_MEMORY_RERANK_CANDIDATES", "36")
)

# Hot-memory global rules file monitored for the 21 KB pruning guard (default: Antigravity)
GLOBAL_RULE_PATH = Path(
    os.environ.get(
        "LOCAL_MEMORY_GLOBAL_RULE_PATH",
        Path.home() / ".gemini" / "config" / "GEMINI.md",
    )
).expanduser()

RULE_WARN_BYTES = int(os.environ.get("LOCAL_MEMORY_RULE_WARN_BYTES", "21000"))
RULE_LIMIT_BYTES = int(os.environ.get("LOCAL_MEMORY_RULE_LIMIT_BYTES", "24000"))

# Optional isolated-instance name (separates LaunchAgent/cron labels & logs cleanly)
INSTANCE_NAME = os.environ.get("LOCAL_MEMORY_INSTANCE", "default").strip() or "default"

# Default platform filter for sync_local_conversations ("auto" or e.g. "codex")
DEFAULT_SYNC_PLATFORMS = (
    os.environ.get("LOCAL_MEMORY_SYNC_PLATFORMS", "auto").strip() or "auto"
)


def parse_antigravity_dirs(raw: str | None = None) -> tuple[Path, ...]:
    """Parse OS path-separator-delimited Antigravity root directories."""
    value = os.environ.get("LOCAL_MEMORY_ANTIGRAVITY_DIRS", "") if raw is None else raw
    roots: list[Path] = []
    for part in value.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            roots.append(Path(cleaned).expanduser())
    return tuple(roots)


def default_orca_antigravity_sessions_dir() -> Path:
    """Return the platform-specific Orca-hosted Antigravity sessions container directory."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "orca" / "agy-sessions"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "orca" / "agy-sessions"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "orca" / "agy-sessions"


ANTIGRAVITY_DIRS: tuple[Path, ...] = parse_antigravity_dirs()

# Indexing length caps: 0 means unlimited (index full message/artifact with zero silent cutoff)
MAX_MSG_INDEX_CHARS = int(os.environ.get("LOCAL_MEMORY_MAX_MSG_INDEX_CHARS", "0"))
MAX_ARTIFACT_INDEX_CHARS = int(os.environ.get("LOCAL_MEMORY_MAX_ARTIFACT_INDEX_CHARS", "0"))

CONVERSATIONS_JSON = EXPORT_DIR / "conversations.json"
CONVERSATIONS_ZIP = EXPORT_DIR / "conversations-000.zip"
MEMORIES_DIR = EXPORT_DIR / "memories"
PROJECTS_DIR = EXPORT_DIR / "projects"
ARTIFACTS_JSON = EXPORT_DIR / "artifacts" / "artifacts.json"

# Shared local MCP daemon, stdio proxy, rerank queue, and daemon-assisted sync settings
DEFAULT_TRANSPORT = os.environ.get("LOCAL_MEMORY_TRANSPORT", "stdio").strip().lower() or "stdio"
DAEMON_HOST = os.environ.get("LOCAL_MEMORY_DAEMON_HOST", "127.0.0.1").strip() or "127.0.0.1"
DAEMON_PORT = int(os.environ.get("LOCAL_MEMORY_DAEMON_PORT", "0"))
DAEMON_PATH = os.environ.get("LOCAL_MEMORY_DAEMON_PATH", "/mcp").strip() or "/mcp"
DAEMON_IDLE_TIMEOUT = float(os.environ.get("LOCAL_MEMORY_DAEMON_IDLE_TIMEOUT", "0"))
DAEMON_TOKEN = os.environ.get("LOCAL_MEMORY_DAEMON_TOKEN", "").strip()
RERANK_THREADS = int(os.environ.get("LOCAL_MEMORY_RERANK_THREADS", "0"))
RERANK_MAX_QUEUE = max(1, int(os.environ.get("LOCAL_MEMORY_RERANK_MAX_QUEUE", "16")))
RERANK_QUEUE_TIMEOUT = max(0.1, float(os.environ.get("LOCAL_MEMORY_RERANK_QUEUE_TIMEOUT", "30.0")))
SYNC_VIA_DAEMON = os.environ.get("LOCAL_MEMORY_SYNC_VIA_DAEMON", "").strip().lower() in (
    "1",
    "true",
    "yes",
)
