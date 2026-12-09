<div align="center">

# 🧹 ContextSweep

**A garbage collector for your LLM agent's context window.**

Your agent's context fills with dead tool output — old `pytest` runs, superseded
file reads, abandoned scaffolds. ContextSweep sweeps them into a local SQLite
archive, leaves a one-line pointer stub, and gives the agent tools to recall
anything on demand.

**Nothing is ever lost. Tokens stop leaking.**

[![PyPI](https://img.shields.io/pypi/v/contextsweep)](https://pypi.org/project/contextsweep/)
[![Python](https://img.shields.io/pypi/pyversions/contextsweep)](https://pypi.org/project/contextsweep/)
[![CI](https://github.com/sumitnemade/contextsweep/actions/workflows/ci.yml/badge.svg)](https://github.com/sumitnemade/contextsweep/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-152%20passing-brightgreen)](https://github.com/sumitnemade/contextsweep/tree/main/tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/sumitnemade/contextsweep/blob/main/LICENSE)
[![GitHub](https://img.shields.io/badge/github-sumitnemade%2Fcontextsweep-181717)](https://github.com/sumitnemade/contextsweep)

```bash
pip install contextsweep
```

</div>

---

## Why: your agent's window is full of dead weight

Every tool call parks output in the context. A long `pytest` log gets swept
five turns in a row, a scaffold example outlives its usefulness, a superseded
file read lingers — and every single request pays for all of it, in **tokens
and in attention**. Existing fixes are crude: truncate, summarize, or compact
(and lose the detail). ContextSweep treats the problem like a compiler treats
dead stores: **prove what's dead, collect it, keep a pointer, recall on
demand.**

### Proof — measured, not vibes

| live run | what happened |
|---|---|
| **Claude Code × 4 real sessions** | **279 proxied requests**, **8,693 dead stores swept**, **6,310,399 → 3,858,615 context tokens (39% removed)** before hitting the real API — recall verified. ~60 upstream 429s, all handled. [LIVE_CLAUDE.md](https://github.com/sumitnemade/contextsweep/blob/main/LIVE_CLAUDE.md) |
| **codex CLI → real GLM API** | real evictions (2ev→18ev, 9,305→7,510 tok); a **brand-new codex conversation recovered a secret from a previous session purely via the archive + MCP**. [LIVE_PASS.md](https://github.com/sumitnemade/contextsweep/blob/main/LIVE_PASS.md) |
| **GLM A/B (Python API)** | same agent question answered identically from the managed window at **38% fewer real prompt tokens**; Chinese workload: **96% fewer** |
| **test suite** | **152 tests passing**, zero runtime dependencies (stdlib only) |

## 30-second start (any agent tool: OpenAI, Anthropic, Gemini or Responses protocol)

```bash
pip install contextsweep                    # zero runtime deps

# 1) start the proxy — every request gets a curation pass
CS_UPSTREAM=https://api.openai.com/v1 \
CS_UPSTREAM_API_KEY=sk-... \
CS_DB=$PWD/contextsweep.db \
  contextsweep-proxy --host 127.0.0.1 --port 8787

# 2) point any client at it — one env var / one settings field
OPENAI_BASE_URL=http://127.0.0.1:8787/v1          # cursor, opencode, aider, antigravity, Cline, ...
ANTHROPIC_BASE_URL=http://127.0.0.1:8787          # claude code
GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787      # gemini CLI
# codex: base_url = http://127.0.0.1:8787/v1 (wire_api "chat" or "responses" both served)
```

```bash
curl http://127.0.0.1:8787/v1/models        # health check — you're live
```

Every request is now curated: superseded tool results, duplicates and stale
content are archived to SQLite and replaced by `[contextsweep:archived]`
stubs the agent can recall. Full proxy guide: [PROXY.md](https://github.com/sumitnemade/contextsweep/blob/main/PROXY.md).

## What a sweep looks like

```
$ python examples/agent_loop.py          # end-to-end demo, no API key needed
...
tokens: 4473 -> 2453  (budget 4500, effective 4000)
  evicted turn 0   cs_0000_28c47e7d   2071 ->  51 tok  score=0.166
      summary: PROJECT SCAFFOLD EXAMPLE (reference only, may become stale)

[contextsweep:archived] id=cs_0000_28c47e7d ~2071tok archived. PROJECT SCAFFOLD
EXAMPLE (reference only, may become stale) Recall with contextsweep_retrieve("cs_0000_28c47e7d").
```

The 2,071-token scaffold became a 51-token stub. The original is one
`contextsweep_retrieve("cs_0000_28c47e7d")` away — in this session or any
future one.

## Plug it in — three ways

### 1️⃣ Proxy mode — codex, opencode, aider, any SDK (rewrites what reaches the API)

Shown above. The env vars that matter day-to-day:

| var | default | meaning |
|---|---|---|
| `CS_DB` | `contextsweep.db` | SQLite archive — **share it with the MCP server** so recall works |
| `CS_UPSTREAM_BACKEND` | `generic` | `generic` = any HTTP API in `CS_UPSTREAM`; `zai` = GLM via z-ai-web-dev-sdk |
| `CS_UPSTREAM` | — | base URL incl. version segment, e.g. `https://api.openai.com/v1` |
| `CS_UPSTREAM_API_KEY` | — | override forwarded auth (client's own headers are forwarded verbatim otherwise) |
| `CS_CURATION` | `always` | `always` = sweep every request; `budget` = legacy paging; `off` = passthrough |
| `CS_MAX_CONTEXT_TOKENS` | `100000` | emergency ceiling (backstop only, not the sweep trigger) |
| `CS_PROTECT_RECENT_MESSAGES` | `6` | most recent turns are never swept |
| `CS_MODEL_MAP` / `CS_MODELS` | `glm-4-plus` | rename models / list served on `GET /v1/models` |

Works with `https://api.z.ai/api/paas/v4` for GLM, vLLM, LiteLLM, anything
OpenAI- or Anthropic-compatible. Per-request session override:
`X-CS-Session` header. Full config: [PROXY.md](https://github.com/sumitnemade/contextsweep/blob/main/PROXY.md).

### 2️⃣ Claude Code — MCP recall tools + transcript archiving hooks

Claude Code owns its request body (nothing external can rewrite it mid-flight),
so here you get the two halves that matter — recall tools and a hook that
archives the full transcript **before** Claude Code compacts it away:

```bash
claude mcp add --transport stdio --env CS_DB=$PWD/contextsweep.db \
  contextsweep -- contextsweep-mcp
claude mcp list                    # should show contextsweep: connected
```

or in `~/.claude.json`:

```json
{ "mcpServers": { "contextsweep": { "type": "stdio",
    "command": "contextsweep-mcp", "args": [],
    "env": { "CS_DB": "${CS_DB:-${PWD}/contextsweep.db}" } } } }
```

The agent gets `contextsweep_search` / `_retrieve` / `_ingest` / `_pin` /
`_stats` / `_sessions` over the archive. Then hooks (`.claude/settings.json`):

```json
{ "hooks": {
    "PreCompact":   [ { "hooks": [ { "type": "command",
        "command": "python3 -m contextsweep.cc_hook", "timeout": 60 } ] } ],
    "SessionStart": [ { "hooks": [ { "type": "command",
        "command": "python3 -m contextsweep.cc_hook", "timeout": 30 } ] } ] } }
```

`PreCompact` archives every message (user, assistant, tool_use, tool_result,
sidechains) into session `cc:<session_id>` — always exits 0, never blocks
compaction. `SessionStart` prints a short archive overview into the model's
context, so every new session knows the archive exists. Full guide:
[CLAUDE_CODE.md](https://github.com/sumitnemade/contextsweep/blob/main/CLAUDE_CODE.md).

### 3️⃣ Offline CLI — inspect, curate, recall without any server

```bash
contextsweep run   conv.json --session demo --budget 90000 --out curated.json   # one prepare() pass
contextsweep flush conv.json --session demo --out stubbed.json   # end-of-session: archive everything left
contextsweep show  cs_0000_28c47e7d               # full original of an archived item
contextsweep search "review findings" -k 5 --all  # search across all sessions
contextsweep pin cs_0000_28c47e7d  /  contextsweep unpin cs_0000_28c47e7d
contextsweep stats --session demo                 # tokens parked outside the window
contextsweep purge --older-than 30 --dry-run      # GC old rows (pins survive)
```

`run` takes `{"system": ..., "messages": [...]}` and emits the managed
conversation plus a full report — handy from non-Python harnesses. Common
flags: `--db` (default `contextsweep.db`), `--session`. `run` also accepts
`--reserve` (response reserve) and `--task` (override the task text used for
liveness scoring).

### 4️⃣ (bonus) Python API — two lines into your own agent

```python
from contextsweep import ContextSweep, Policy, CONTEXTSWEEP_TOOLS, dispatch_tool

keeper = ContextSweep(policy=Policy(max_context_tokens=100_000,
                                     response_reserve_tokens=8_000,
                                     protect_recent_messages=6),
                       archive_path="cs.db", session="my-agent")
mc = keeper.prepare(system=system_prompt, messages=conversation)
mc.report.tokens_before, mc.report.tokens_after, mc.report.evicted

tools = [..., *CONTEXTSWEEP_TOOLS]
if tool_name.startswith("contextsweep_"):
    result_text = dispatch_tool(keeper, tool_name, tool_input)
```

> **Beta trap to avoid**: the default `Policy` enables Anthropic-native context
> editing, which requires the beta route — send requests through
> `keeper.chat(...)` (routes betas automatically), or set
> `native_context_editing=False` if you call `client.messages.create(...)`
> yourself.

## How it works — curation, not paging

One pass of `prepare()` before each LLM call:

1. **Normalize** messages into items (previously swept items are already stubs).
2. **Score** every item against the current task (newest real user text, or
   `keeper.set_task(...)`):
   `0.35·recency + 0.35·semantic(BM25, optional embeddings) + 0.20·salience + 0.10·role` —
   all weights tunable in `Policy`.
3. **Sweep dead stores** (runs every request, budget or not — like a compiler's
   dead-code elimination): superseded stores on the same tool channel
   (`Bash::command:flutter analyze`, `Read::file_path:src/auth.py`), duplicates,
   block-by-block — a message with parallel tool calls loses only its dead
   results; live siblings stay. Then a stale sweep collects old + task-unrelated
   items (pure user text is exempt: instructions are enforced).
4. **Backstop**: only if the window still exceeds
   `max_context_tokens − response_reserve_tokens`, evict lowest
   value-per-token first.
5. **Archive + stub**: original → SQLite; window keeps a pointer stub with id,
   token count, summary; every collection carries a reason —
   `superseded` / `duplicate` / `stale` / `budget` — visible in
   `report.evicted[i].reason` and the `X-Contextsweep-Managed: 3ev superseded=2 stale=1 950->210tok` header.
6. **Recall**: `contextsweep_retrieve(aid)` pulls the full original back;
   `contextsweep_search(query)` finds archived material; both work across
   sessions.

### Nothing breaks: structural validity is invariant

Messages are **never removed, reordered, or re-typed** — only block contents
are replaced. Stubs keep their `tool_use_id`, so `tool_use`/`tool_result`
pairing always stays API-valid. Pinned items, the protected recent tail, and
anything a protected message still references (shared file path / archive id)
are never collected.

## FAQ

**Does my code leave my machine?** No. The proxy runs on `127.0.0.1`, the
archive is a local SQLite file, and recall is local. The only thing that
leaves is the (now smaller) curated request to the LLM API you already use.

**Is anything lost?** No — that's the point. Eviction is *retrieval-on-demand*:
originals live in SQLite with ids, stubs point at them, and search works
across sessions (`search --all`, `show --any-session`).

**Will it break tool-call semantics?** Never. Roles, ordering, and
tool_use/tool_result pairing are preserved; only block contents become stubs.

**Does it work with Claude Code?** Yes — MCP recall tools + PreCompact/
SessionStart hooks (see above). Window rewriting applies to clients that let
you set a base URL (codex, opencode, aider, your own SDK code).

**What does it cost to run?** Nothing — stdlib only, no API keys of its own,
no cloud service. The archive is one SQLite file.

## Operations (enterprise hardening, v0.8.0)

Running this where someone besides you has to trust it:

| concern | what to use |
|---|---|
| local access control | `CS_PROXY_TOKEN` — every route (except `/healthz`, `/readyz`) requires header `x-cs-token: <token>`; constant-time compare, 401 otherwise |
| network exposure | non-loopback binds without a token are **refused** at startup (`CS_ALLOW_UNSAFE_BIND=1` to override knowingly); optional direct TLS via `CS_TLS_CERT`/`CS_TLS_KEY` |
| dashboards | `GET /metrics` — Prometheus format: token savings, evictions by reason, upstream errors, latency histogram |
| incident tracing | every response carries `X-CS-Request-Id`; the same `rid` lands in JSON logs and archive events (`[req:...]`) |
| container | `docker build -t contextsweep-proxy .` (non-root, `/data` volume, `/healthz` HEALTHCHECK) — see `docker-compose.yml` |
| config as code | `CS_CONFIG_FILE` (JSON keyed by env names); unknown keys are refused at startup — typos configure nothing silently |
| shutdown | SIGTERM drains in-flight requests, flushes every session, closes the archive — `docker stop` loses nothing |
| backups | `contextsweep backup [dest]` — consistent snapshot via SQLite's online backup API, safe while the proxy writes |
| SIEM / legal hold | `contextsweep export [--since ISO]` — whole archive as NDJSON |
| retention | `CS_RETENTION_DAYS=90` purges older rows at startup, pin-protected |
| supply chain | zero runtime dependencies; CycloneDX SBOM attached to each release; Semgrep + bandit + pip-audit in CI |

Full details: [PROXY.md](https://github.com/sumitnemade/contextsweep/blob/main/PROXY.md).

## Docs & deep dives

| doc | what's inside |
|---|---|
| [COMPAT.md](https://github.com/sumitnemade/contextsweep/blob/main/COMPAT.md) | the universal matrix: 4 client protocols x 3 upstream protocols, per-tool setup for claude code, codex, gemini CLI, antigravity, cursor, opencode, aider, any gateway |
| [PROXY.md](https://github.com/sumitnemade/contextsweep/blob/main/PROXY.md) | full proxy config + snippets for codex, claude code, opencode, gemini CLI, cursor, aider |
| [CLAUDE_CODE.md](https://github.com/sumitnemade/contextsweep/blob/main/CLAUDE_CODE.md) | Claude Code setup, hooks JSON, CLAUDE.md snippet, troubleshooting |
| [LIVE_CLAUDE.md](https://github.com/sumitnemade/contextsweep/blob/main/LIVE_CLAUDE.md) | the 279-request claude-code measurement (8,693 sweeps, 39%) |
| [LIVE_PASS.md](https://github.com/sumitnemade/contextsweep/blob/main/LIVE_PASS.md) | real codex CLI → real GLM: evictions + cross-session secret recovery |
| [DISTRIBUTION.md](https://github.com/sumitnemade/contextsweep/blob/main/DISTRIBUTION.md) | maintainer: how this project is published |

## Tuning cheat-sheet

| symptom | knob |
|---|---|
| swept something you need | raise `must_keep_score`, lower `w_recency`, or `pin` the item |
| window still over budget | raise `max_context_tokens`, lower `protect_recent_messages` |
| big old tool results linger | they're ranked by `score/tokens` — raise `w_recency` |
| token estimates drift from the API | `AnthropicCounter(client, model).calibrate(messages)` |
| summaries too short/long | `summary_max_chars`, or pass an LLM summarizer |

## Design notes & known limitations

* Anthropic-format messages natively (OpenAI-format is a mapping layer away).
* Scoring is lexical-first (BM25) with an optional embedder hook
  (`HashingEmbedder` ships as the zero-dependency default).
* Token counting is heuristic and CJK-aware (fast, offline, deterministic;
  ±25–45% vs vendor tokenizers) — `AnthropicCounter.calibrate()` for exact.
* Recall loops cost tokens: an agentic day with 2 searches + 2 retrieves spends
  ~12k API tokens across calls even though each window is ~700 tokens.
* A single message larger than the budget cannot be reduced (no message
  splitting); it survives intact and `budget_unmet` is reported.
* Stub overhead scales with eviction count (~50–80 tokens per stub); hundreds
  of tiny evictions can re-add thousands of stub tokens.
* SQLite access is single-connection; concurrent multi-process writers are not
  serialized.

## Test

```bash
python -m pytest tests -q       # 152 tests
python examples/agent_loop.py   # end-to-end demo, no API key needed
```

## Install (the full story)

```bash
pip install contextsweep            # PyPI — zero runtime dependencies
pip install "contextsweep[anthropic]"   # + Anthropic SDK for chat()/exact-count extras
```

> **Why the name?** A garbage collector doesn't delete your data — it
> *sweeps* dead objects out and keeps live ones reachable. ContextSweep does
> the same for agent context: everything swept is archived and recallable.
> One name, everywhere: `pip install contextsweep`, `import contextsweep`,
> CLIs `contextsweep` / `contextsweep-proxy` / `contextsweep-mcp`, env vars
> `CS_*`, archive ids `cs_…`.

Python ≥ 3.10. MIT licensed. Issues and PRs:
https://github.com/sumitnemade/contextsweep/issues
