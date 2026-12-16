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
│  OS BACKGROUND SYNC (macOS LaunchAgent / Linux cron / Windows Task)     │
│  • Auto-detects Antigravity (classic + Orca agy-sessions), Claude Code, │
│    and Codex (override roots via LOCAL_MEMORY_ANTIGRAVITY_DIRS)         │
│  • Incremental mtime+size skip (<10 ms no-op when nothing changed)      │
└─────────────────────────────────────────────────────────────────────────┘
```

By default, local Antigravity sync scans both `~/.gemini/antigravity` and Orca-hosted `agy-sessions/*/brain` directories (`%APPDATA%\orca\agy-sessions` on Windows, `~/Library/Application Support/orca/agy-sessions` on macOS, and `$XDG_CONFIG_HOME/orca/agy-sessions` or `~/.config/orca/agy-sessions` on Linux). Set `LOCAL_MEMORY_ANTIGRAVITY_DIRS` (delimited by `;` on Windows or `:` on POSIX) to override those defaults with any combination of standard Antigravity roots, direct `brain/` directories, or session container directories.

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

### `get_memory_stats` fields

The response keeps its existing instance, model, build, sync, global rule, corpus `stats`, and `live_notes_count` fields. An optional `global_memory_warning` appears when the global rules file reaches its warning threshold. `as_of_utc` is the UTC snapshot time used for the usage date windows. New timestamps use RFC 3339 UTC with a trailing `Z`; counts and byte sizes are nonnegative integers.

`usage` is persisted per SQLite database. A search is counted once after an MCP `search_memory` response is serialized, whether its final `results` array is empty or nonempty. Errors and other tools do not count. A nonempty response means retrieval, not proof that the agent used the result in its answer. Existing databases begin tracking when their usage counters are initialized; earlier searches are not inferred.

Tracking stores only aggregate counts and timestamps in the local database. It keeps lifetime totals through index rebuilds and up to 30 daily counts. No queries, results or conversation IDs are saved for analytics. If SQLite cannot record a search, the server logs the failure and still returns the results.

For example, 96 searches with results out of 120 completed searches give an 80% hit rate. Compare the last seven days with the prior seven to see the trend. The current UTC day is still in progress.

| `usage` field | Meaning |
| :--- | :--- |
| `tracking_started_at` | UTC time usage counters were initialized. |
| `searches_total` | Completed searches since tracking began, including empty responses. |
| `searches_with_results` | Completed searches whose final `results` array contains at least one item. |
| `searches_without_results` | Completed searches with zero results; this plus `searches_with_results` equals `searches_total`. |
| `last_search_at` | Latest completed search time, or `null` before the first search. |
| `last_retrieval_at` | Latest nonempty search time, or `null` before the first retrieval. |
| `daily_searches` | Exactly 30 UTC dates, oldest first, each with `date` (`YYYY-MM-DD`) and `searches` (both outcomes); missing days have zero. Dates before tracking began have no observed history. |
| `searches_last_7_days` | Sum of the final seven `daily_searches` entries, including the current partial UTC day. |
| `searches_prior_7_days` | Sum of the seven entries immediately before the final seven. |
| `searches_last_30_days` | Sum of all 30 entries. |

`storage` reports current logical file sizes in bytes. Files are counted once across overlapping paths. A known absent file or empty directory contributes `0`; an unreadable or indeterminate measurement is `null`, as is any total that depends on it.

| `storage` field | Meaning |
| :--- | :--- |
| `database_bytes` | Main SQLite database file only. |
| `wal_bytes` | SQLite `-wal` sidecar. |
| `shm_bytes` | SQLite `-shm` sidecar. |
| `model_cache_bytes` | Files under the configured embedding and reranker cache, excluding the database and sidecars. |
| `other_data_bytes` | Remaining files in the data directory, including logs and normalized captures. |
| `total_data_bytes` | Sum of the preceding five fields, including configured database and cache paths outside the data directory. |
| `runtime_bytes` | Installed runtime files, including its virtual environment, excluding files counted above; `null` if the runtime cannot be isolated. |
| `total_install_bytes` | `total_data_bytes + runtime_bytes`, or `null` if either part is unknown. |

`memory.rss_bytes` is the current MCP server process resident memory (working set on Windows), or `null` if unavailable. `memory.private_commit_bytes` is that process's private committed bytes on Windows, or `null` where unsupported. These are separate snapshot measurements; neither includes launcher or child processes, and they should not be added together. Minimum or peak RAM use requires separate measurements during idle, search, reranking, and sync.

---

## Optional GPU inference

The standard installation stays CPU-only. To opt in, run this once from the checkout with `uv` available:

```sh
python scripts/install_gpu.py auto
```

The installer detects the GPU before selecting a package. It chooses DirectML for Windows NVIDIA, AMD and Intel adapters, and CUDA for Linux NVIDIA. On other hardware it leaves the standard installation alone. Use `cuda` or `directml` in place of `auto` to select a build explicitly. A GPU can be slower for quantized models, so compare warm searches on your own hardware.

The installer creates `scripts/.venv-gpu` alongside `scripts/.venv`. It includes one ONNX Runtime distribution. Running `uv sync` inside the GPU environment would restore the CPU dependency. Recreate the GPU environment when dependencies change. For a managed copy, run the installer alongside the installed `server.py` instead.

Restart the shared daemon after installation. Proxies running from the adjacent `.venv` automatically launch the daemon with the completed GPU environment. For standalone use or a custom destination (optional second argument), launch `server.py` with the GPU environment's Python directly. All clients sharing a daemon use the settings of the process that started it.

- `LOCAL_MEMORY_USE_GPU=auto` (default) or `true` enables compatible installed providers. Set `false` to force CPU and skip hardware detection.
- `LOCAL_MEMORY_PROVIDERS` optionally restricts the order, for example `CUDAExecutionProvider,DmlExecutionProvider`. The runtime checks platform, hardware vendor and installed providers before loading either model. It also recognizes compatible TensorRT, ROCm, MIGraphX and CoreML providers in custom environments. CPU is always the final fallback.
- If GPU inference fails, the affected model retries on CPU. After a hybrid search, check `get_memory_stats.inference` for the live `embedder` and `reranker` sessions. Each entry reports `model_name`, `loaded` and `providers`. An empty list means no instance exists. ONNX can run individual operations on CPU even when a GPU provider is active.

## Shared Local Daemon & Multi-Agent Scaling

By default, `scripts/server.py` runs over `stdio` (one process per MCP client). When running multiple concurrent coding agents against the same `memory.db`, you can share a single warm ONNX daemon instead of duplicating ~0.9–1.2 GB of model RAM per session:

- **Shared Streamable HTTP daemon**:
  ```bash
  python scripts/server.py --transport streamable-http --host 127.0.0.1 --port 0
  ```
  Binds to loopback only by default (non-loopback hosts require `--allow-non-loopback`, and `--no-auth` is refused on non-loopback hosts). Unless `LOCAL_MEMORY_DAEMON_TOKEN` is set, the daemon generates a random Bearer token and writes its connection metadata (`pid`, `port`, `url`, `token`, `db_path`) atomically to an owner-only (`0600`) state file at `<data_dir>/daemon_<instance>.json`. All endpoints (`/health`, `/internal/sync`, and `/mcp`) enforce constant-time Bearer token verification.
- **Lightweight stdio proxy** (drop-in for stdio-only MCP clients):
  ```bash
  python scripts/server.py --transport proxy
  # or set LOCAL_MEMORY_TRANSPORT=proxy
  ```
  Skips importing `numpy` and ML runtimes, auto-starts (or reuses) the shared daemon under an exclusive startup lock, and forwards JSON-RPC over stdio to the daemon's Streamable HTTP endpoint. Closing one proxy tears down only its MCP session and leaves the shared daemon warm for other agents (use `--idle-timeout <seconds>` or `LOCAL_MEMORY_DAEMON_IDLE_TIMEOUT` to auto-exit when idle).
- **Daemon-assisted background sync**:
  ```bash
  python scripts/sync_local_agents.py --via-daemon
  # or set LOCAL_MEMORY_SYNC_VIA_DAEMON=1
  ```
  Posts to the running daemon's `POST /internal/sync` so background sync reuses the daemon's already-warm `EmbeddingEngine`, and falls back silently to local in-process sync whenever the daemon is not running.
- **Bounded rerank queue & thread tuning**:
  - `LOCAL_MEMORY_RERANK_THREADS`: ONNX Cross-Encoder thread count (`0` = auto `min(8, max(4, cpu_count))`).
  - `LOCAL_MEMORY_RERANK_MAX_QUEUE`: Maximum concurrent/waiting rerank requests (default `16`; overflow immediately falls back to Stage-1 hybrid order).
  - `LOCAL_MEMORY_RERANK_QUEUE_TIMEOUT`: Max seconds a queued rerank waits for inference (default `30.0`). Live queue counters are reported by `get_memory_stats` and `GET /health`.
  - `LOCAL_MEMORY_BLAS_THREADS` / `OPENBLAS_NUM_THREADS`: Cap NumPy/OpenBLAS worker threads when running many local processes side by side.

---

## Resource Footprint

- **Disk**: ~810 MB local ONNX models (bi-encoder + int8 Cross-Encoder, cached once, 100% offline forever) + SQLite DB (~2–3 MB per 100k chars of raw chat history).
- **RAM**: Models load lazily on first semantic search (shared across all agents in daemon/proxy mode). Use `get_memory_stats` for the server process's current working set and, on Windows, private committed memory.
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
