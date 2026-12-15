# Agent Platform Adapters (Antigravity, Claude Code, Codex)

This skill prioritizes **Antigravity** and is designed so any AI coding agent
can adapt paths and schemas cleanly to its own runtime.

---

## 1. Quick Path Comparison

| Component | Antigravity (Primary) | Claude Code | Codex |
| :--- | :--- | :--- | :--- |
| **Global Rules (Hot Memory)** | `~/.gemini/config/GEMINI.md` | `~/.claude/CLAUDE.md` | `~/.codex/AGENTS.md` |
| **Rule Size Caution** | Hard cap 24,000 bytes (warn at 21,000 B) | Keep concise (~8–16 KB) | Keep concise (~8–16 KB) |
| **Global MCP Config** | `~/.gemini/config/mcp_config.json` | `~/.claude.json` (or `.mcp.json` per repo) | `~/.codex/config.toml` |
| **Global Skill Install Dir** | `~/.gemini/config/skills/raw-rag-agent-memory/` | `~/.claude/skills/raw-rag-agent-memory/` | `~/.agents/skills/raw-rag-agent-memory/` |
| **Local Transcript Location** | `~/.gemini/antigravity/brain/*/.system_generated/logs/transcript_full.jsonl` (+ `conversation_summaries.db`) | `~/.claude/projects/*/*.jsonl` | `~/.codex/sessions/**/*.jsonl` |

---

## 2. MCP Registration Snippets

Replace `<MEMORY_HOME>` with the absolute deployment directory (e.g.
`/Users/<you>/.local/share/raw-rag-memory`) and `<GLOBAL_RULE_PATH>` with your
agent's global rules file path from the table above.

### A. Antigravity (`~/.gemini/config/mcp_config.json`)

Merge into the existing `"mcpServers"` object without removing existing servers:

```json
{
  "mcpServers": {
    "local-memory": {
      "command": "<MEMORY_HOME>/memory_mcp/.venv/bin/python",
      "args": [
        "<MEMORY_HOME>/memory_mcp/server.py"
      ],
      "env": {
        "LOCAL_MEMORY_HOME": "<MEMORY_HOME>",
        "LOCAL_MEMORY_GLOBAL_RULE_PATH": "~/.gemini/config/GEMINI.md",
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

### B. Claude Code (`~/.claude.json` or `claude mcp add`)

Via CLI:
```bash
claude mcp add --scope user local-memory \
  -e LOCAL_MEMORY_HOME="<MEMORY_HOME>" \
  -e LOCAL_MEMORY_GLOBAL_RULE_PATH="$HOME/.claude/CLAUDE.md" \
  -e HF_HUB_OFFLINE=1 \
  -- "<MEMORY_HOME>/memory_mcp/.venv/bin/python" "<MEMORY_HOME>/memory_mcp/server.py"
```

Or JSON entry in `~/.claude.json` under `"mcpServers"` (same structure as Antigravity above).

### C. Codex (`~/.codex/config.toml`)

Append to `~/.codex/config.toml`:

```toml
[mcp_servers.local-memory]
command = "<MEMORY_HOME>/memory_mcp/.venv/bin/python"
args = ["<MEMORY_HOME>/memory_mcp/server.py"]

[mcp_servers.local-memory.env]
LOCAL_MEMORY_HOME = "<MEMORY_HOME>"
LOCAL_MEMORY_GLOBAL_RULE_PATH = "~/.codex/AGENTS.md"
HF_HUB_OFFLINE = "1"
```

---

## 3. Multi-Agent Transcript Sync (`sync_local_agents.py`)

`sync_local_agents.py --platforms auto` automatically discovers and syncs all
present agents into the same SQLite database, prefixing conversation names so
provenance is always clear:

- `[AGY:<workspace>] <title>` — Antigravity conversations (skips nested subagents where `nesting_depth > 0` or `parent_conversation_id` is set).
- `[CC:<project>] <title>` — Claude Code JSONL sessions under `~/.claude/projects/`.
- `[CDX:<cwd>] <title>` — Codex JSONL sessions under `~/.codex/sessions/`.

Pass `--platforms antigravity`, `--platforms claude-code`, `--platforms codex`,
or comma-separated combinations (e.g. `--platforms antigravity,codex`) if you
only want to sync specific tools.

Sync keeps a stable leading message prefix on append. When an earlier turn
changes, it rebuilds the affected rows but reuses vectors for chunks whose
full embedding input is unchanged, including later turns and artifacts.
`--force` recomputes the vectors. Chunk preparation runs before a short SQLite
write transaction; the transcript rows, search chunks, and sync state publish
together. If the embedding index is rebuilt during preparation, sync stops and
can be retried against the new index.

---

## 4. Isolated Instance Mode (Running Multiple Installations Side-by-Side)

If you already run one memory instance (e.g. for Antigravity) and want a
separate isolated instance (e.g. dedicated to Codex or a separate work profile)
without colliding on macOS LaunchAgent plists, Linux cron markers, logs, or
SQLite databases:

1. Use a separate `LOCAL_MEMORY_HOME` (or `LOCAL_MEMORY_DB_PATH`).
2. Pass `--instance <name>` and a scoped `--platforms <agent>` to `install_scheduler.py`:
   ```bash
   LOCAL_MEMORY_HOME="$MEMORY_HOME" \
   "$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/install_scheduler.py" \
     --interval 900 --platforms codex --instance codex
   ```
   This registers a dedicated LaunchAgent (`com.local.raw-rag-agent-memory.codex.sync`)
   or cron marker (`# raw-rag-agent-memory-sync:codex`) and separate log file
   (`sync_local_agents_codex.log`), leaving the default instance untouched.
3. Add `LOCAL_MEMORY_INSTANCE = "codex"` and `LOCAL_MEMORY_SYNC_PLATFORMS = "codex"`
   to that agent's MCP server `env` block so on-demand `sync_local_conversations`
   calls stay scoped to the same platform.
