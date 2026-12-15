# raw-rag-agent-memory

[![raw-rag-agent-memory MCP server](https://glama.ai/mcp/servers/ouruocun-dotcom/raw-rag-agent-memory/badges/score.svg)](https://glama.ai/mcp/servers/ouruocun-dotcom/raw-rag-agent-memory)

A drop-in **Agent Skill + Local MCP Memory System** for desktop AI coding agents — built primarily for **Antigravity**, and cleanly adaptable to **Claude Code** and **Codex**.

Gives your coding agent **100% local, offline, zero-API-cost long-term memory** across:
- Exported web chat archives (e.g., Claude `conversations.json` / `.zip`, memories, projects, attachments, in-chat artifacts, and rescued Session `.har` transcripts), **and**
- Ongoing local agent conversations across all projects and standalone chats (automatically incrementally synced in the background with **0 LLM tokens**).

### At a Glance: How It Compares

| Dimension | **raw-rag-agent-memory** | LLM Summarization / Graph Memory | Cloud Memory Plugins | Plain `MEMORY.md` Only |
| :--- | :--- | :--- | :--- | :--- |
| **Fidelity & Temporal Chains** | **100% verbatim history** + chronological state-log order | Lossy extraction/summarization (hurts recall per `arXiv:2610.30755`, `2601.00821`) | Depends on vendor summarization pipeline | Manual notes only; loses full chat context |
| **Background Sync Cost** | **0 LLM tokens** (local ONNX + OS scheduler, 100% offline) | Burns API/LLM tokens on every turn or session | Cloud API dependency / paid tiers | Zero tokens, but requires manual upkeep |
| **Multi-Entity Precision** | Local **Cross-Encoder reranker** + **Gram–Schmidt residual diversity** (`<1 ms`) | Flat vector / graph traversal; prone to duplicate-entity crowding | Black-box retrieval | No semantic or full-history search |
| **Cross-Tool & Migration** | **Claude web export + HAR rescue** + **Antigravity / Claude Code / Codex** + single-chat resume | Usually single-tool, forward-only | Vendor-locked cloud store | Single-agent static file; hits 24 KB rule cap fast |

---

## Why Raw-RAG Instead of Complex Agentic Memory?

Recent 2026 controlled evaluations show that heavy "agentic memory" systems (LLM fact extraction, auto-summarization, knowledge-graph mutation) frequently **degrade** long-term recall while costing 10–100× more compute:

- **Raw-RAG (`arXiv:2610.30755`)**: Preserving raw timestamped history + dense recall + **Cross-Encoder reranking** + **display-time complete-turn expansion** + **chronological output ordering** ranked #1 in 6 of 7 benchmark–model settings across LoCoMo, LongMemEval, MEME, and MemoryAgentBench. Removing the Cross-Encoder dropped total accuracy by −3.92 pts (Accurate Retrieval −8.72 pts), whereas adding LLM atomic-fact extraction (−19.62 pts), summarization (−5.81 pts), or graph expansion (−5.78 pts) all hurt performance.
- **Verbatim vs. Artifacts (`arXiv:2601.00821`)**: Keeping verbatim chunks beat LLM-extracted structured artifacts by +15.9 pts (LoCoMo) and +22.0 pts (LongMemEval-S) under identical retrievers and rerankers.
- **Residual Evidence Composition (`arXiv:2610.15642`, MemPursuit)**: Independent per-chunk scoring lets near-duplicate hits on one entity crowd out secondary entities in multi-topic queries. Orthogonal residual projection (pure NumPy, `< 1 ms`) recovers missing complementary evidence without hurting single-topic precision.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  HOT LAYER: Global Rules File (e.g. ~/.gemini/config/GEMINI.md)         │
│  • Always loaded in every new chat (concise profile, active status,     │
│    preferences, chronological readout rule, 21 KB hot/cold size guard)  │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ Major milestones update in place;
                                │ >= 21 KB triggers hot/cold archive prompt
┌───────────────────────────────▼─────────────────────────────────────────┐
│  COLD LAYER: Local MCP Server (scripts/server.py) + SQLite (memory.db)  │
│  • 100% verbatim raw history (never lossy-compressed)                   │
│  • Stage 1: Bilingual ONNX embeddings + SQLite FTS5 BM25 (RRF fusion)   │
│  • Stage 2: Local Cross-Encoder reranker (BAAI/bge-reranker-v2-m3-int8) │
│  • Stage 3: Gram–Schmidt residual complementary selection (<1 ms)       │
│  • Stage 4: Display-time complete-turn expansion + preceding user turn  │
│  • Stage 5: Chronological state-log ordering (oldest → newest)          │
│  • Single-conversation seamless continuation (outline, range, tail)     │
│  • Writable living memory notes (add / list / delete, indexed live)     │
│  • WAL-aware hot vector cache reload (zero restart needed on sync)      │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ Every 15 min (0 LLM tokens, offline)
┌───────────────────────────────┴─────────────────────────────────────────┐
│  OS BACKGROUND SYNC (macOS LaunchAgent / Linux cron)                    │
│  • Auto-detects Antigravity (primary), Claude Code, and Codex           │
│  • Incremental mtime+size skip (<10 ms no-op when nothing changed)      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Installation as an Agent Skill

Copy (or clone) this folder into your agent's global or workspace skills directory:

| Agent | Global Skill Path | Workspace Skill Path |
| :--- | :--- | :--- |
| **Antigravity (Primary)** | `~/.gemini/config/skills/raw-rag-agent-memory/` | `.agents/skills/raw-rag-agent-memory/` |
| **Claude Code** | `~/.claude/skills/raw-rag-agent-memory/` | `.claude/skills/raw-rag-agent-memory/` |
| **Codex** | `~/.agents/skills/raw-rag-agent-memory/` | `.agents/skills/raw-rag-agent-memory/` |

Then simply tell your agent:

> "Use the `raw-rag-agent-memory` skill to set up my local long-term memory MCP server, global rules hot memory, and automatic background conversation sync."

If you also have a Claude web data export folder, tell the agent its path and it will ingest your entire archive automatically (and even detect any missing Claude Session chats so you can rescue them with the included zero-plugin HAR guide).

Rebuilding from a new export keeps local agent conversations, rescued HAR sessions, and memory notes already stored in the database. Their search chunks are rebuilt with the selected embedding model. A failed rebuild leaves committed database contents intact. `--reset-notes` removes notes on a successful rebuild.

---

## Exposed MCP Tools (13)

| Category | Tools |
| :--- | :--- |
| **Raw-RAG Search** | `search_memory`, `get_message_context` |
| **Seamless Continuation** | `list_conversations`, `get_conversation_outline`, `get_conversation`, `get_attachment` |
| **Exports & Artifacts** | `list_exports_and_artifacts`, `get_extracted_artifact` |
| **Living Memory** | `add_memory_note`, `list_memory_notes`, `delete_memory_note` |
| **Sync & Diagnostics** | `sync_local_conversations`, `get_memory_stats` |

In keyword search, conversation, source, attachment, and date filters narrow matches before the ranked candidate limit is applied.

The running server reloads the embedding model when an index rebuild publishes a new vector generation. A rebuild must commit `embedding_model`, `embedding_dim`, `vector_generation`, and the corresponding chunk embeddings together. Memory note writes recheck this metadata before committing and retry if it changes while embeddings are generated.

---

## Resource Footprint

- **Disk**: ~810 MB local ONNX models (bi-encoder + int8 Cross-Encoder, cached once, 100% offline forever) + SQLite DB (~2–3 MB per 100k chars of raw chat history).
- **RAM**: Lazy-loaded on first semantic search (~0.9–1.2 GB RSS with both ONNX models resident).
- **Token cost for syncing**: **0 tokens** (native OS scheduler + local ONNX inference).

---

## References & Credits

This project is an **independent open-source implementation** inspired by the
empirical findings of the following papers (not affiliated with the original
authors):

- **Raw-RAG**: Z. Bao, S. Zhang, H. Zhang, S. Lou, M. Wen, and M. Luo,
  *"Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought"*,
  [arXiv:2610.30755](https://arxiv.org/abs/2610.30755) (2026).
- **Verbatim vs. Extracted Artifacts**:
  *"Fidelity Before Structure: Verbatim Chunks Beat Lossy Artifact Extraction in Long-Conversation LLM Memory"*,
  [arXiv:2601.00821](https://arxiv.org/abs/2601.00821) (2026).
- **Residual Complementary Selection (MemPursuit)**:
  *"Recall What Is Missing: Composing Evidence from Long-Term Agent Memory"*,
  [arXiv:2610.15642](https://arxiv.org/abs/2610.15642) (2026).

Built on open-source tooling and models: [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk),
[FastEmbed](https://github.com/qdrant/fastembed) / ONNX Runtime,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
`BAAI/bge-reranker-v2-m3` (int8 ONNX), `jieba`, and SQLite FTS5.

---

## License

MIT License — see [LICENSE](./LICENSE).
