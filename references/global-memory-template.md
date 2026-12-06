# Global Hot-Memory Template

Use this structure when creating or refreshing the user's global rules file
(`~/.gemini/config/GEMINI.md`, `~/.claude/CLAUDE.md`, or `~/.codex/AGENTS.md`).
Target **8–16 KB** (always keep below 21,000 bytes so hot context remains lean).

---

```markdown
# User Long-Term Memory & Collaboration Profile

> Snapshot consolidated on YYYY-MM-DD. For verbatim historical discussions,
> attachments, and full project logs, query the local `local-memory` MCP server.

## 1. Personal & Professional Profile
- **Role / Domain**: <concise background, primary field, constraints>
- **Working Style**: <decision-making style, strengths, preferred level of rigor>

## 2. Active Projects & Current Status (Updated YYYY-MM)
- **Project A**: <1–2 line current status + pointer to deep details in MCP>
- **Project B**: <1–2 line current status + pointer to deep details in MCP>

## 3. Writing, Coding & Formatting Preferences
- **Workflow**: <e.g., direct execution vs. step-by-step approval, review strictness>
- **Hard Rules**: <non-negotiable quality, hygiene, or formatting rules>

## 4. Separate / Side Projects (Context Isolation)
> **Context Separation Rule**: Keep side/hobby projects isolated from primary
> work conversations; only reference them inside dedicated workspaces or when
> explicitly asked.
- <brief 1-line pointer per side project>

## 5. Local `local-memory` MCP Usage Protocol

A local MCP server (`local-memory`) indexes historical chat exports and all
local coding-agent conversations (auto-synced incrementally in the background)
using a Raw-RAG + residual complementary selection pipeline (`arXiv:2610.30755`,
`arXiv:2610.15642`): hybrid ONNX embeddings + SQLite FTS5 recall -> local
`BAAI/bge-reranker-v2-m3-int8` Cross-Encoder reranking -> residual diversity
selection -> display-time complete-turn expansion -> chronological ordering
(`top_k=12` default).

- **Proactive Recall**: Whenever the user references past discussions, prior
  projects, reviews, or decisions, call `search_memory` (default `mode="hybrid"`,
  `rerank=True`, `diverse=True`, `expand_turns=True`, `sort_output="chronological"`)
  or `list_conversations` before guessing.
- **Chronological State-Log Readout Rule**: Treat retrieved `local-memory`
  excerpts as a chronological state log ordered from oldest to newest. Later-
  dated decisions, statuses, or preferences supersede earlier ones; never
  conflate superseded states with current reality.
- **Seamless Single-Conversation Continuation**:
  1. Locate the chat with `list_conversations` or `search_memory`.
  2. For long chats (>40 turns), call `get_conversation_outline` first.
  3. Call `get_conversation` (`mode="tail"` to resume from the end, or
     `mode="range"` for sequential reading), plus `get_attachment` /
     `get_extracted_artifact` when full files are needed.
- **Living Memory & Hot/Cold Auto-Update Loop**:
  - *Detailed updates -> `memory.db` (`add_memory_note`)*: Persist detailed
    notes, reports, milestones, or drafts via `add_memory_note` with explicit
    dates.
  - *Major state transitions & lasting preferences -> proactively update this
    global rules file*: Whenever a major milestone changes current status or a
    new lasting preference is established, concisely update the relevant bullet
    in place (1–2 lines, mirroring to `<MEMORY_HOME>/data/global_memory_snapshot.md`)
    and briefly inform the user.
- **Automatic 21 KB Hot/Cold Pruning Reminder**: Whenever this file is edited or
  `local-memory` emits a `global_memory_warning` (`>= 21,000 bytes`), ask the
  user at the end of the reply whether to archive older details into `memory.db`
  via `add_memory_note` and slim this file back to ~14–15 KB. Wait for user
  confirmation before pruning.
```
