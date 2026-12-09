# Using contextsweep with Claude Code

Claude Code manages its own request to the model — no external tool can
rewrite that request body mid-flight, so `ContextSweep.prepare()` (window
rewriting) does **not** apply inside Claude Code. What you get instead are the
two halves that matter for "never lose context":

1. **MCP server** (`contextsweep-mcp`) — Claude gets tools to search the
   archive, pull back full originals, stash notes, and pin items.
2. **Hook bridge** (`python -m contextsweep.cc_hook`) — a `PreCompact` hook
   archives the *entire* session transcript into SQLite **before** Claude Code
   compacts it away, and a `SessionStart` hook injects a short archive summary
   into the model's context so every session knows the archive exists.

```
 Claude Code session
 ===================
 turn 1..N  normal work  ────────────────────────────────────────────┐
                                                                     │ transcript.jsonl
 compaction fires                                                    v
   PRECOMPACT HOOK  ──> full transcript ──> SQLite (contextsweep.db)
   (runs before Claude Code summarizes; exits 0, never blocks)      items:
                                                                        cc:<session-id>
 next session start
   SESSIONSTART HOOK ──> stdout = context: "archive has N items, use
                          contextsweep_search / _retrieve"
 Claude (any session) ──> contextsweep_search("review findings")
                      ──> contextsweep_retrieve("cs_t0003_...")
```

## 1. Install

```bash
cd contextsweep
pip install -e .          # zero runtime deps; installs `contextsweep` + `contextsweep-mcp` commands
```

(Not installing? Prefix everything below with your `PYTHONPATH` pointing at
this repo instead.)

## 2. Register the MCP server (gives Claude the tools)

Create `.mcp.json` at your **project root** (project scope — commit it so the
team gets it too):

```json
{
  "mcpServers": {
    "contextsweep": {
      "type": "stdio",
      "command": "contextsweep-mcp",
      "args": [],
      "env": { "CS_DB": "${CS_DB:-${PWD}/contextsweep.db}" }
    }
  }
}
```

Equivalent CLI (note the `--` separator; everything after it goes to the
server untouched):

```bash
claude mcp add --transport stdio --env CS_DB=$PWD/contextsweep.db \
  contextsweep -- contextsweep-mcp
```

Scopes: `local` (default, only you + this project), `project` (`.mcp.json`,
team-shared), `user` (all your projects). First interactive use asks you to
approve project-scoped servers — run `claude` and accept the prompt, or check
status with:

```bash
claude mcp list            # should show contextsweep: connected
claude mcp get contextsweep
```

Environment: `CS_DB` (SQLite path, default `contextsweep.db` in the server's
cwd) and `CS_SESSION` (default session name, default `cc`). The MCP server and
the hooks below must agree on `CS_DB` or you'll end up with two archives.

## 3. Register the hooks (archive before compaction)

Put this in `.claude/settings.json` in the project (or
`~/.claude/settings.json` for every project):

```json
{
  "hooks": {
    "PreCompact": [
      { "hooks": [ { "type": "command", "command": "python3 -m contextsweep.cc_hook", "timeout": 60 } ] }
    ],
    "SessionStart": [
      { "hooks": [ { "type": "command", "command": "python3 -m contextsweep.cc_hook", "timeout": 30 } ] }
    ]
  }
}
```

Behavior contract (verified against the hooks reference):

| event | what the hook does | stdout | failure |
|---|---|---|---|
| `PreCompact` | parses the session transcript JSONL and archives every message (user, assistant, tool_use, tool_result, sidechains) into session `cc:<session_id>` | **empty on purpose** — Claude Code turns PreCompact stdout into compaction-summary instructions | always exits 0; a failed ingest never blocks compaction |
| `SessionStart` | prints a short archive overview + tool hints | plain text → added to the model's context | exits 0 |

Also handled: `transcript_path` arriving empty (a known Claude Code bug,
anthropics/claude-code#13668) and malformed transcript lines are skipped, not
raised. Ingest is idempotent — compaction can fire many times per session and
rows are replaced, never duplicated.

## 4. The tools Claude gets

| tool | purpose |
|---|---|
| `contextsweep_search {query, k?, session?}` | BM25 over archived content; pass `"all"` to search every session |
| `contextsweep_retrieve {archive_id}` | full original text of one archived item |
| `contextsweep_ingest {text, pinned?}` | stash a note/decision so it survives compaction |
| `contextsweep_pin {archive_id}` / `contextsweep_unpin` | never-lose flag (works even before the item is archived) |
| `contextsweep_stats` / `contextsweep_sessions` | archive health and inventory |

## 5. Tell Claude the workflow exists

Add a few lines to your project `CLAUDE.md`:

```markdown
## Context memory
- A contextsweep archive (SQLite) stores every compacted-away turn of this
  project. Before answering questions about earlier sessions or "what did we
  decide about X", call contextsweep_search and contextsweep_retrieve.
- Important decisions/finding you must not lose: call contextsweep_ingest.
- Archive ids look like cs_t0003_1a2b3c4d (transcript) or cs_m_... (ingests).
```

## 6. Verify it end to end

```bash
# in a Claude Code session, ask:
#   "use contextsweep_ingest to remember that we chose SQLite over Postgres"
# then trigger /compact, then in a fresh session:
#   "what did we decide about the database?"

# inspect the archive from the shell:
python3 -m contextsweep.cli stats --db contextsweep.db
python3 -m contextsweep.cli search "database decision" --db contextsweep.db
```

## Troubleshooting

| symptom | fix |
|---|---|
| `claude mcp list` shows failed | run `contextsweep-mcp` by hand — it prints the db/session to stderr and answers JSON-RPC on stdin; usually it's `pip install -e .` missing or a wrong `CS_DB` |
| tool missing in the session | project-scoped servers need approval: run `claude`, accept the `.mcp.json` prompt (`claude mcp reset-project-choices` to re-prompt) |
| hook never archives | hooks must live in a `settings.json` Claude Code actually loads (`.claude/settings.json` in the project); check `$CLAUDE_PROJECT_DIR` vs where `contextsweep.db` lands — MCP and hook must share `CS_DB` |
| Windows | use `python -m contextsweep.cc_hook` (`python3` may not exist) |
| SQLite contention | fine to run MCP server + hook on one db: WAL mode is on; avoid two processes on NFS paths |

## Limits

- Search is lexical (BM25 over summaries + full content); no embeddings unless
  you wire a custom embedder — rare names/ids still match, fuzzy paraphrase may not.
- Search results carry 400-char excerpts; call `contextsweep_retrieve` for the rest.
- `prepare()` window-rewriting remains a *library* feature for your own agent
  loops and the Anthropic-native path (`keeper.chat`); Claude Code's own window
  is out of reach by design.
- The MCP server speaks protocol versions 2024-11-05 → 2025-11-25 and falls
  back per the lifecycle spec if the client requests something newer.
