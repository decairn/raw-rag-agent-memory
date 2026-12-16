---
name: raw-rag-agent-memory
description: >-
  Set up, operate, and maintain a 100% local, offline Raw-RAG long-term memory
  system (SQLite + bilingual FTS5 + ONNX embeddings + Cross-Encoder reranker +
  residual complementary selection + global hot-memory rules + zero-token
  background conversation sync). Built primarily for Antigravity and adaptable
  to Claude Code and Codex. Use when a user wants to migrate web chat exports
  (such as Claude exports), give their coding agent persistent cross-project
  memory, resume past historical conversations seamlessly, or auto-sync local
  agent transcripts into a unified searchable MCP server.
---

# Raw-RAG Local Agent Memory

Build and operate a two-tier, 100% local long-term memory system grounded in
empirical long-term memory research (`arXiv:2610.30755`, `arXiv:2601.00821`,
`arXiv:2610.15642`):

1. **Hot Memory Layer** (global rules file: `GEMINI.md` / `CLAUDE.md` / `AGENTS.md`):
   concise, always-loaded profile, active project status, lasting preferences,
   chronological state-log readout rule, and an automatic **21 KB hot/cold
   pruning guard**.
2. **Cold Memory Layer** (local Python MCP server + SQLite `memory.db`):
   verbatim raw conversations (never lossy-compressed), hybrid bi-encoder +
   bilingual FTS5 recall, local multilingual Cross-Encoder reranking
   (`BAAI/bge-reranker-v2-m3-int8`), Gram–Schmidt residual complementary
   selection, display-time complete-turn expansion, chronological output sorting,
   seamless single-conversation continuation, writable living memory notes, and
   zero-token background sync of local agent transcripts.

**Platform Priority**: Defaults and primary integration target **Antigravity**.
For **Claude Code** or **Codex**, read
[references/agent-adapters.md](./references/agent-adapters.md) and adapt the
global rules path, MCP registration file, and sync platform flag accordingly.

---

## Prerequisites

- **Python / `uv`**: Requires Python 3.11 or 3.12 managed via `uv`
  (never rely on macOS system Python 3.9). Install `uv` if missing:
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- **Network (one-time only)**: First run downloads ~250 MB bi-encoder + ~588 MB
  int8 Cross-Encoder ONNX models into `$LOCAL_MEMORY_MODEL_CACHE`. If direct
  HuggingFace access times out, set:
  `HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com`
  during initial download only. Runtime runs permanently with `HF_HUB_OFFLINE=1`.

---

## Setup Workflow

Follow these phases in order. Never open giant single-line `conversations.json`
exports in a GUI editor — always inspect and parse them with Python.

### Phase 1: Choose Deployment Directory & Target Agent

1. Ask or determine where to store the runtime memory directory
   (`MEMORY_HOME`, default `~/.local/share/raw-rag-memory` or a user-chosen
   project folder).
2. Identify the active coding agent platform (`antigravity`, `claude-code`, or
   `codex`) and look up its exact rules file and MCP config path in
   [references/agent-adapters.md](./references/agent-adapters.md).
3. Copy the bundled [`scripts/`](./scripts/) directory into
   `$MEMORY_HOME/memory_mcp/` so the installed MCP server is self-contained and
   independent of where the skill was cloned.

### Phase 2: Initialize Isolated Python 3.12 Environment

```bash
export PATH="$HOME/.local/bin:$PATH"
cd "$MEMORY_HOME/memory_mcp"
uv venv --python 3.12
uv sync
```

Verify imports cleanly:
```bash
"$MEMORY_HOME/memory_mcp/.venv/bin/python" -c "import mcp, fastembed, numpy, jieba; print('OK')"
```

### Phase 3: Ingest Historical Exports (Optional, Skip if Starting Fresh)

If the user has a Claude data export directory (containing `conversations.json`
or `conversations-000.zip`, `memories/`, `projects/`, `artifacts/`):

```bash
LOCAL_MEMORY_HOME="$MEMORY_HOME" \
LOCAL_MEMORY_EXPORT_DIR="/path/to/export_dir" \
"$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/ingest.py"
```

- If HuggingFace times out, prepend `HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com`.
- After ingestion, optionally check for missing Claude Session (`cse_*`) chats
  referenced in tool logs; if any exist, follow
  [references/har-rescue-guide.md](./references/har-rescue-guide.md) and merge
  them with `ingest_har.py`.
- If starting with no prior export, initialize an empty database by running:
  `LOCAL_MEMORY_HOME="$MEMORY_HOME" .venv/bin/python ingest.py --init-empty`

### Phase 4: Download & Cache Local ONNX Models

Warm and cache both the bi-encoder embedder and `BAAI/bge-reranker-v2-m3-int8`
Cross-Encoder once so runtime stays 100% offline:

```bash
LOCAL_MEMORY_HOME="$MEMORY_HOME" \
"$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/embeddings.py" --warmup-embedder --warmup-reranker
```

### Phase 5: Sync Local Agent Conversations & Install Background Scheduler

1. Run an immediate initial sync across all detected local agents
   (`antigravity`, `claude-code`, `codex`). For Antigravity, sync automatically
   scans both `~/.gemini/antigravity` and Orca-hosted `agy-sessions/*/brain`
   (`%APPDATA%\orca\agy-sessions` on Windows, `~/Library/Application Support/orca/agy-sessions`
   on macOS, `$XDG_CONFIG_HOME/orca/agy-sessions` or `~/.config/orca/agy-sessions`
   on Linux). To override those defaults, set `LOCAL_MEMORY_ANTIGRAVITY_DIRS` to an
   OS path-separator-delimited list (`;` on Windows, `:` on POSIX) of standard
   Antigravity roots, direct `brain/` directories, or session container directories:
   ```bash
   HF_HUB_OFFLINE=1 LOCAL_MEMORY_HOME="$MEMORY_HOME" \
   "$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/sync_local_agents.py" --platforms auto
   ```
2. Install the zero-token periodic background sync (every 15 minutes via macOS
   LaunchAgent, Linux cron, or Windows Task Scheduler). If
   `LOCAL_MEMORY_ANTIGRAVITY_DIRS` is set in the environment at install time,
   `install_scheduler.py` forwards it to the scheduled job on all three platforms.
   On macOS or Linux, run the following command.
   ```bash
   LOCAL_MEMORY_HOME="$MEMORY_HOME" \
   "$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/install_scheduler.py" --interval 900 --platforms auto
   ```
3. **Isolated Instance Mode (coexisting safely with another installation)**:
   If another memory instance is already running on the same machine (for example,
   an existing Antigravity installation alongside a standalone Codex setup), use
   a separate memory directory, pass `--instance <name>`, and narrow
   `--platforms`. On macOS or Linux this gives the instance its own LaunchAgent
   label or cron marker and log file.
   ```bash
   LOCAL_MEMORY_HOME="$MEMORY_HOME" \
   "$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/install_scheduler.py" \
     --interval 900 --platforms codex --instance codex
   ```
   Set `LOCAL_MEMORY_INSTANCE="codex"` and `LOCAL_MEMORY_SYNC_PLATFORMS="codex"`
   in the MCP server `env` as well.

#### Windows PowerShell

Use the Windows account whose local conversations you want to sync. After
initializing the runtime's `.venv` with `uv sync`, set `LOCAL_MEMORY_HOME` to
your deployed memory directory and run the initial sync and scheduler installer.

```powershell
$env:LOCAL_MEMORY_HOME = 'C:\Local Agent Memory'
$env:HF_HUB_OFFLINE = '1'
Set-Location -LiteralPath (Join-Path $env:LOCAL_MEMORY_HOME 'memory_mcp')
& '.\.venv\Scripts\python.exe' '.\sync_local_agents.py' --platforms auto
& '.\.venv\Scripts\python.exe' '.\install_scheduler.py' --interval 900 --platforms auto
```

Task Scheduler creates `raw-rag-agent-memory-sync-<user SID>` by default for the
current account. It uses the virtual environment's `pythonw.exe` to run
offline without opening a console while that account is signed in. The task
uses the `LOCAL_MEMORY_*` settings captured at install time.
Set any overrides, such as `LOCAL_MEMORY_DB_PATH`,
`LOCAL_MEMORY_MODEL_CACHE`, or `LOCAL_MEMORY_ANTIGRAVITY_DIRS`, before running
the installer. Re-run it to update
the existing task when the settings, runtime location, or `--platforms`
selection change. The interval defaults to 900 seconds and supports values
from 60 seconds to 31 days. The first scheduled run is one interval after
installation.

To switch an existing Windows task to the windowless action, copy the updated
runtime scripts into `memory_mcp`, then run the installer from that directory
as the same Windows account. Keep the environment, platform selection,
interval, and instance arguments used for the existing task. For example,
the command for a default 15-minute task that syncs Codex is

```powershell
& '.\.venv\Scripts\python.exe' '.\install_scheduler.py' --interval 900 --platforms codex
```

The installer updates the task in place. To diagnose a failed run, check
**Last Run Result** in Task Scheduler and read `sync_local_agents.log` in
the configured data directory (by default, `$env:LOCAL_MEMORY_HOME\data`).
Named instances log to `sync_local_agents_<instance>.log` there.

For a separate Windows instance, use a separate memory directory and add
`--instance <name>` to the installer command. Windows uses a task named
`raw-rag-agent-memory-sync-<instance>-<user SID>` for that instance. Pass
the same instance when updating or uninstalling it. The installer also
accepts `LOCAL_MEMORY_INSTANCE` as the default for `--instance`.


From the runtime directory, remove the task for the current account with the
following command.

```powershell
& '.\.venv\Scripts\python.exe' '.\install_scheduler.py' --uninstall
```

### Phase 6: Register MCP Server & Write Global Hot Memory

1. Register `local-memory` (or a user-preferred server name) in the agent's MCP
   config using the exact schema in
   [references/agent-adapters.md](./references/agent-adapters.md). Always set
   `LOCAL_MEMORY_HOME`, `LOCAL_MEMORY_GLOBAL_RULE_PATH` (pointing to the agent's
   global rules file), and `HF_HUB_OFFLINE=1` in the MCP server's `env`.
2. Distill a concise hot-memory profile from the user's exports/preferences
   using [references/global-memory-template.md](./references/global-memory-template.md),
   keeping it comfortably below the platform's rule size cap (target 8–16 KB;
   Antigravity cap is 24,000 bytes, warning threshold 21,000 bytes).
3. Write the hot-memory file to the agent's global rules path and mirror a
   backup snapshot at `$MEMORY_HOME/data/global_memory_snapshot.md`.

### Phase 7: End-to-End Offline Verification

Run the bundled smoke + MCP stdio protocol test suite completely offline:

```bash
HF_HUB_OFFLINE=1 "$MEMORY_HOME/memory_mcp/.venv/bin/pytest" -v \
  "$MEMORY_HOME/memory_mcp/test_smoke.py"
```

Remind the user to restart their coding agent (or reload MCP servers) once so
the newly registered MCP tools and global rules become active.

---

## Ongoing Operation Rules

- **Do NOT add lossy LLM summarization/graph mutation to `memory.db`**: Raw
  history preserves temporal chains and beats extracted artifacts (`arXiv:2610.30755`,
  `arXiv:2601.00821`).
- **Append-Only Long-Chat Efficiency & Full-Message Indexing**: When new turns
  are appended to an already-synced conversation, `sync_local_agents.py` reuses
  the unchanged prefix and embeds only the newly added turns (instead of
  rebuilding the whole chat). Full messages and artifacts are indexed without a
  12,000-char silent cutoff by default (`LOCAL_MEMORY_MAX_MSG_INDEX_CHARS=0`;
  set a positive integer only if you want an explicit cap).
- **Two-Tier Living Memory Loop**:
  - Detailed/routine updates → `add_memory_note` in `memory.db`.
  - Major status transitions or new lasting preferences → update the relevant
    bullet in the global rules file in place (1–2 lines) AND persist full
    details via `add_memory_note`.
- **21 KB Hot/Cold Pruning Guard**: Whenever the global rules file reaches
  `>= 21,000` bytes (surfaced automatically as `global_memory_warning` by the
  MCP server), ask the user at the end of the reply before archiving stale items
  into `memory.db` and slimming the global rules file back to ~14–15 KB.

---

## Common Pitfalls

1. **HuggingFace Xet hangs behind mirrors**: Always pass `HF_HUB_DISABLE_XET=1`
   alongside `HF_ENDPOINT=https://hf-mirror.com` when downloading ONNX models on
   restricted networks.
2. **`mcp` 2.x API rename**: `mcp>=2.0` renamed `FastMCP` to `MCPServer`
   (`from mcp.server.mcpserver import MCPServer`). The bundled `server.py`
   handles both 2.x and 1.x automatically.
3. **SQLite WAL cache staleness**: When background sync commits to
   `memory.db-wal`, `memory.db` mtime alone may not change. `search.py` checks
   both `memory.db` and `memory.db-wal` signatures so the live MCP server hot-
   reloads new vectors without restarting.
4. **ONNX thread oversubscription on Apple Silicon**: Pinning Cross-Encoder
   threads to 4–8 with `batch_size=8` and `max_chars=650` halves rerank latency
   compared to unthrottled default batching.
