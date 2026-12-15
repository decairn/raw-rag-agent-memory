# Rescuing Missing Claude Session (`cse_*`) Conversations (Zero-Plugin, Compliant)

## Why Some Claude Chats Are Missing from Official `conversations.json`

Newer Claude agentic/session chats store turns as paginated Session Events
(`/v1/code/sessions/cse_.../events?limit=500&cursor=...`) rather than legacy
`chat_messages`. Standard Claude v1.0 data exports may omit them, and Claude's
own search logs often tag them with:

`messages='these tools cannot read or search them; the person can open this chat themselves at its url'`

You can detect any such missing conversations automatically after running
`ingest.py` by running:

```bash
"$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/ingest_har.py" --audit-missing
```

---

## Compliant Rescue Procedure (Chrome DevTools HAR + Clipboard)

Do **not** install scraping extensions or write automated crawlers. Instead,
export only data already loaded into your own logged-in Chrome tab:

### Step 1: Capture Full Middle Event Pages via Native Chrome HAR Export
1. Open the missing conversation URL in Chrome.
2. Open Chrome DevTools (`Option + Cmd + I` on macOS, `Ctrl + Shift + I` on Linux/Windows) and select the **Network** tab.
3. Scroll upward smoothly until the top of the conversation loads (watch `events?limit=500&cursor=...` requests populate).
   - *Tip for ultra-long chats (>100 MB)*: Chrome DevTools drops older response bodies once total Network buffer exceeds ~100 MB. If a chat has >20 pages, export HAR in 2–3 batches and click the Clear (`🚫`) icon between batches; `ingest_har.py` deduplicates pages supplied together by `sequence_num` and preserves previously imported turns when later batches are imported separately.
4. **Do not refresh.** Click the **Export HAR (sanitized)** (`↓`) icon (or right-click any request -> *Save all as HAR with content*) and save into `$MEMORY_HOME/supplements/`.
   - Sanitized HAR automatically strips `Cookie` and `Authorization` headers while keeping JSON response bodies intact.

### Step 2: Capture Head + Tail via Clipboard (Covers Any Virtualized/Dropped Pages)
1. On the same open webpage, select the conversation text (`Cmd+A` / `Cmd+C`).
2. Save the clipboard directly to disk without freezing a text editor:
   - macOS: `pbpaste > "$MEMORY_HOME/supplements/<chat_title>_<short_id>.txt"`
   - Linux: `xclip -o -selection clipboard > "$MEMORY_HOME/supplements/<chat_title>_<short_id>.txt"`

### Step 3: Merge Incrementally into `memory.db`

Pass the chat's UUID with `--uuid`; malformed identifiers are rejected before
the normalized sidecar or database is opened.

```bash
HF_HUB_OFFLINE=1 LOCAL_MEMORY_HOME="$MEMORY_HOME" \
"$MEMORY_HOME/memory_mcp/.venv/bin/python" "$MEMORY_HOME/memory_mcp/ingest_har.py" \
  --uuid "<full-chat-uuid>" \
  --name "<Conversation Title>" \
  --har "$MEMORY_HOME/supplements/<file1>.har" \
  --txt "$MEMORY_HOME/supplements/<chat_title>_<short_id>.txt"
```

`ingest_har.py` merges the supplied HAR pages by `sequence_num`, retains turns,
transcripts, artifacts, and search chunks from earlier imports of the same
conversation, and embeds only new chunks offline. Repeating an import does not
duplicate records. The normalized JSON file in
`$MEMORY_HOME/data/supplement_normalized/` describes the latest supplied batch;
keep the raw HAR files if you need a complete backup outside `memory.db`.
On POSIX systems, the database and normalized sidecar use owner-only file
permissions, and the sidecar directory uses owner-only directory permissions.
