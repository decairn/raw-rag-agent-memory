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
