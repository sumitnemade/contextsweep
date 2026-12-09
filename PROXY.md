# contextsweep-proxy — manage the real message array between any CLI agent and any LLM API

An MCP server can only *offer* tools; it never touches what a client sends to
the LLM. The proxy closes that gap:

```
agent CLI ──► contextsweep-proxy ──► real LLM API
             prepare() on every request   (generic upstream or zai SDK)
             curate (liveness) → archive → stub
             recall via MCP tools ──────► SQLite archive
```

Every request's message array runs through `ContextSweep.prepare()`, which
since 0.5.0 is a **curation** pass, not a paging pass: provably-dead content
is collected on every request regardless of size — superseded tool results
(a newer result exists on the same tool+target channel), duplicate stores,
and stale task-unreachable chatter — exactly like dead-code elimination runs
on a 10-line program. Collected content is archived to SQLite and replaced
in the window by a `[contextsweep:archived] id=...` pointer stub; roles,
ordering and tool-call pairing are never altered (only block contents are
replaced). The token budget is only an emergency backstop, not the trigger.
If the agent has the contextsweep MCP server attached, it can recall any
stub id (`contextsweep_retrieve`) or search the archive
(`contextsweep_search`) — management and recall close the loop.

## Run

```bash
pip install contextsweep-0.5.0.zip   # or unzip and use in place
contextsweep-proxy --host 127.0.0.1 --port 8787
```

Backends (choose one):

| `CS_UPSTREAM_BACKEND` | upstream | use when |
|---|---|---|
| `generic` (default) | any HTTP API in `CS_UPSTREAM` | OpenAI, GLM (`https://api.z.ai/api/paas/v4`), vLLM, LiteLLM, Ollama, OpenRouter, ... for the OpenAI endpoints; any Anthropic- or Gemini-compatible endpoint with `CS_UPSTREAM_PROTOCOL` |
| `zai` | real GLM via z-ai-web-dev-sdk | sandbox/demo setups where the SDK holds the credentials |

Auth: the client's `Authorization` / `x-api-key` / `x-goog-api-key` headers
are forwarded verbatim; set `CS_UPSTREAM_API_KEY` to override; `CS_UPSTREAM_HEADERS`
(JSON) adds/overrides anything else a custom gateway needs.

Endpoints (all served simultaneously — pick per client tool; see COMPAT.md
for the full matrix):

| endpoint | protocol | typical client |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI chat | cursor, opencode, aider, antigravity, Cline, Continue |
| `POST /v1/responses` | OpenAI Responses | codex, OpenAI Agents SDK |
| `POST /v1/messages` (+ `/count_tokens`) | Anthropic | claude code |
| `POST /v1beta/models/{m}:generateContent` / `:streamGenerateContent?alt=sse` / `:countTokens` | Gemini | gemini CLI |
| `GET /v1/models`, `GET /v1beta/models[/{id}]` | both shapes | model probes |
| `GET /health` | — | monitoring |

## Configuration (env vars)

| var | default | meaning |
|---|---|---|
| `CS_DB` | `contextsweep.db` | SQLite archive shared with the MCP server |
| `CS_SESSION` | `proxy` | fallback session name (client: `X-CS-Session` header or `?session=`) |
| `CS_UPSTREAM_BACKEND` | `generic` | `generic` or `zai` |
| `CS_UPSTREAM` | — | base URL incl. version segment, e.g. `https://api.openai.com/v1` |
| `CS_UPSTREAM_API_KEY` | — | override forwarded auth |
| `CS_UPSTREAM_PROTOCOL` | `openai` | wire protocol the upstream speaks: `openai` \| `anthropic` \| `gemini` — any client protocol can target any gateway |
| `CS_UPSTREAM_HEADERS` | — | JSON object merged into every upstream request (custom gateway headers) |
| `CS_MODEL_MAP` | — | rename models, `"gpt-4o=glm-4-plus,..."` |
| `CS_MODELS` | `glm-4-plus` | list served on `GET /v1/models` |
| `CS_MAX_CONTEXT_TOKENS` | 100000 | emergency backstop ceiling (`Policy.max_context_tokens`), not the curation trigger |
| `CS_RESPONSE_RESERVE_TOKENS` | 8000 | reserved for the reply |
| `CS_PROTECT_RECENT_MESSAGES` | 6 | turns never collected (root of the liveness graph) |
| `CS_CURATION` | `always` | `always` = liveness curation every request; `budget` = legacy 0.4.x paging; `off` = passthrough |
| `CS_SUPERSEDE_KEEP_LAST` | 1 | newest N results per tool channel that supersession always keeps |
| `CS_STALE_SWEEP` | true | also collect old + task-unrelated + low-salience items (user text exempt) |
| `CS_STALE_AFTER_MESSAGES` | 24 | min age (in messages) before an item is a stale-sweep candidate |
| `CS_STALE_MAX_SCORE` | 0.30 | hybrid score below which an old item counts as low-utility |
| `CS_STALE_MIN_TOKENS` | 60 | don't bother stubbing items smaller than this |
| `CS_MIN_ARCHIVE_TOKENS` | 12 | G3 hygiene floor |
| `CS_ALLOW_CROSS_SESSION_RECALL` | true | G1 recall fallback toggle |
| `CS_RECALL_HINT` | true | append a one-line stub-recall note to the system when evictions happened |
| `CS_IDLE_FLUSH_SECS` | 900 | G2: flush a session's last messages after this much quiet (0 = off) |
| `CS_KEEPER_TTL` | 1800 | drop per-session keepers idle this long (bounded memory; archive rows persist; 0 = never evict) |
| `CS_CONFIG_FILE` | — | JSON file keyed by env-var names (`{"CS_MAX_BODY_MB": 16, "CS_PROXY_TOKEN": "..."}`); unknown `CS_*` keys are refused at startup; env vars win over the file |
| `CS_RETENTION_DAYS` | 0 (off) | purge archive rows/events older than this many days at startup (pin-protected) |
| `CS_TLS_CERT` / `CS_TLS_KEY` | — | serve https directly on the listener (PEM paths); both must be set together |

Health endpoints: `GET /healthz` = liveness (process up, always open),
`GET /readyz` = readiness (archive reachable+writable, upstream configured;
503 with `{"ready": false, ...}` when not) — both open for orchestrator
probes; `/health` (full stats) and `/metrics` require `CS_PROXY_TOKEN` when
one is set.

Error taxonomy: generic error bodies carry a stable `code` alongside
`message`/`type` — `cs_auth_required`, `cs_bad_request`, `cs_body_too_large`,
`cs_not_found`, `cs_upstream_error`, `cs_internal_error` — so monitoring can
alert on classes. Native Anthropic/Gemini error shapes keep their
client-protocol format.
| `CS_LOG` | — | JSONL request log path (also on stderr) |
| `CS_PROXY_TOKEN` | — | local access control: when set, every request must carry header `x-cs-token: <token>` (or `Authorization: Bearer <token>`) or it gets `401`; `/healthz` stays open for liveness probes |
| `CS_ALLOW_UNSAFE_BIND` | false | set `true` to bind a non-loopback host without `CS_PROXY_TOKEN` (startup refuses that combination by default) |
| `CS_DRAIN_TIMEOUT` | 10 | graceful shutdown: seconds to wait for in-flight requests before flushing sessions and closing the archive |
| `CS_REQUEST_TIMEOUT` | 600 | upstream/watchdog timeout (s) |
| `CS_MAX_BODY_MB` | 64 | request body cap |

Metrics: `GET /metrics` serves Prometheus text format (`text/plain;
version=0.0.4`) — `cs_requests_total{method,route}`, `cs_responses_total{status}`,
`cs_tokens_before_total`/`cs_tokens_after_total`, `cs_evictions_total{reason}`,
`cs_auth_failures_total`, `cs_bad_requests_total`, a
`cs_request_latency_seconds` histogram, and `cs_sessions_active`,
`cs_archive_items`, `cs_archive_events`, `cs_uptime_seconds` gauges. Requires
`CS_PROXY_TOKEN` when one is set.

Request correlation: every response carries `X-CS-Request-Id` (`req_<12hex>`);
proxy JSON logs include the same `rid`, and archive events append `[req:...]`
to their detail — trace an incident from access log to archive event.

Deploying in Docker: `docker build -t contextsweep-proxy .` produces a
non-root, `/data`-volume image with a `/healthz` HEALTHCHECK; the repository
`docker-compose.yml` is the reference setup (upstream key + proxy token via
`.env`, persistent archive volume).

Session routing per request: `X-CS-Session` header > `?session=` query >
`CS_SESSION` env > `"proxy"`.

Endpoints: `POST /v1/chat/completions` (OpenAI protocol, streaming
passthrough), `POST /v1/messages` (Anthropic protocol, generic backend),
`GET /v1/models`, `GET /health` (requires `CS_PROXY_TOKEN` when set),
`GET /healthz` (liveness, always open), `GET /metrics` (Prometheus). Responses carry
`X-CS-Request-Id` and
`X-Contextsweep-Managed: <n>ev <reason=count ...> <before>-><after>tok`
(e.g. `3ev superseded=2 stale=1 950->210tok`) headers for easy
observability.

## One database, two halves

Point the proxy and the MCP server at the same `CS_DB` (and same
`CS_SESSION`): the proxy *manages* the window, the MCP server *recalls* the
archive. Per-CLI wiring below does both.

```bash
# MCP side (claude code / codex / opencode / any MCP client)
CS_DB=/path/contextsweep.db CS_SESSION=myproj contextsweep-mcp
```

## Wiring real CLI agents (all use the same proxy)

### codex CLI (OpenAI protocol)

`CODEX_HOME/config.toml`:

```toml
model = "glm-4-plus"          # whatever your upstream serves
model_provider = "ck"

[model_providers.ck]
name = "contextsweep proxy"
base_url = "http://127.0.0.1:8787/v1"
wire_api = "chat"             # codex >= 0.50 removed chat: pin codex@0.49.0, see notes
env_key = "CKZAI_KEY"         # any dummy value; auth is upstream's business

[mcp_servers.contextsweep]
command = "contextsweep-mcp"
env = { CS_DB = "/path/contextsweep.db", CS_SESSION = "myproj" }
```

Run with `CKZAI_KEY=dummy codex exec "task"`.

### claude code (Anthropic protocol)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 \
ANTHROPIC_AUTH_TOKEN=upstream-key \
CS_UPSTREAM=https://an-anthropic-compatible-endpoint \
CS_UPSTREAM_BACKEND=generic \
contextsweep-proxy
```

(`claude mcp add contextsweep -- contextsweep-mcp` attaches recall.)

### opencode

`opencode.json`:

```json
{ "provider": { "ck": {
    "npm": "@ai-sdk/openai-compatible",
    "options": { "baseURL": "http://127.0.0.1:8787/v1", "apiKey": "dummy" },
    "models": { "glm-4-plus": { "name": "glm-4-plus (via contextsweep)" } } } } }
```

### gemini CLI (native Gemini protocol)

```bash
GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787 \
GEMINI_API_KEY=dummy \
CS_UPSTREAM_BACKEND=zai contextsweep-proxy
gemini -m gemini-2.0-flash -p "task"
```

### antigravity / cursor / aider / any OpenAI-compatible client

Antigravity's custom-provider config takes an OpenAI-compatible base URL
(antigravity.google/docs/sdk/local-models). Cursor: override the OpenAI
base URL in Settings → Models.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
aider --model openai/glm-4-plus --openai-api-base http://127.0.0.1:8787/v1 --openai-api-key dummy
```

The full per-tool matrix — including gateways that speak Anthropic or Gemini
on the upstream side (`CS_UPSTREAM_PROTOCOL`) and custom headers
(`CS_UPSTREAM_HEADERS`) — lives in [COMPAT.md](COMPAT.md).

### zai-cli

`z-ai chat` sends single prompts and does not let you override its endpoint,
so it cannot sit in front of the proxy as a client — but with
`CS_UPSTREAM_BACKEND=zai` the proxy itself calls the real GLM API through the
same SDK, which is exactly what the codex live pass did.

## Notes & limitations

* **codex >= 0.50** hard-removed `wire_api = "chat"` (Responses API only).
  Pin `@openai/codex@0.49.0` for the chat path (what LIVE_PASS.md used), or
  run codex against a Responses-capable upstream — Responses translation is
  the first roadmap item for the proxy.
* `/v1/messages` + `backend=zai` returns 501: the Anthropic protocol is
  supported through a generic Anthropic-compatible upstream only.
* The zai backend sanitizes the payload with a whitelist (messages, tools,
  tool_choice, temperature, top_p, max_tokens, stop, penalties, thinking) —
  OpenAI-only params codex sends (e.g. `reasoning_effort`) are dropped
  instead of 400ing GLM. 429/5xx before any output is emitted are retried
  with backoff (2s/4s).
* Assistant replies and the newest user message are archived after every
  request (G2; G5 dedup makes it idempotent), so content that was never
  evicted is still searchable in later sessions.
* Everything is stdlib-only Python + one Node helper; the archive is the same
  SQLite file the MCP server and CLI read.
