# COMPAT.md — any model, any agent tool, any gateway

contextsweep-proxy is protocol-agnostic on **both sides**. It speaks four
client wire protocols and forwards to upstreams speaking three — translating
whenever they differ:

| client speaks ↓ / upstream speaks → | openai chat | anthropic | gemini |
|---|---|---|---|
| **OpenAI chat** (`/v1/chat/completions`) | raw passthrough | translated | translated |
| **OpenAI Responses** (`/v1/responses`) | translated | translated | translated |
| **Anthropic** (`/v1/messages`) | translated | raw passthrough | translated |
| **Gemini** (`/v1beta/models/{m}:generateContent`) | translated | translated | raw passthrough |

Streaming behavior: when client and upstream protocols match, SSE is forwarded
verbatim (token-by-token). When they differ, the reply is re-emitted in the
client's protocol — **true token streaming** through the zai backend and for
Responses/Gemini clients on OpenAI upstreams; a single-burst stream for the
remaining translated combinations (correct, just not word-by-word). Every
response carries `X-Contextsweep-Managed` (eviction summary) regardless of
protocol.

Curation (`prepare()` on every request), the archive, recall tools and
`X-CS-Session` routing work identically on all paths.

## Verified against the real GLM API (0 upstream errors)

All four client protocols were exercised live through one proxy instance
(`scripts/live_universal.sh`, evidence in `live-rename/universal.jsonl`):
exact marker replies on OpenAI chat (`OPENAI-OK-1`), Anthropic
(`ANTHROPIC-OK-2`), Gemini (`GEMINI-OK-3`), Responses (`RESPONSES-OK-5`);
token streams re-emitted as `chat.completion.chunk`, Anthropic
`content_block_*` events, Gemini `candidates` parts and Responses
`response.output_text.delta` events; `/v1/models`, Gemini model probes,
`/v1/messages/count_tokens`, Gemini `:countTokens`, and CORS `OPTIONS` 204.

## Agent-tool setup

### claude code (Anthropic protocol)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 \
ANTHROPIC_AUTH_TOKEN=any-dummy \
CS_UPSTREAM_BACKEND=zai contextsweep-proxy          # or generic + CS_UPSTREAM
claude -p "task" --model glm-4.6
```

### codex CLI (OpenAI chat or Responses wire)

```toml
# CODEX_HOME/config.toml
model = "glm-4-plus"
model_provider = "cs"
[model_providers.cs]
name = "contextsweep proxy"
base_url = "http://127.0.0.1:8787/v1"
wire_api = "responses"        # or "chat" — both are served now
env_key = "CS_KEY"
```

### gemini CLI (native Gemini protocol)

```bash
GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787 \
GEMINI_API_KEY=any-dummy \
CS_UPSTREAM_BACKEND=zai contextsweep-proxy
gemini -m gemini-2.0-flash -p "task"
```

The proxy serves `/v1beta/models/{m}:generateContent`,
`:streamGenerateContent?alt=sse`, `:countTokens` and Gemini-shaped model
listings; `GEMINI_API_KEY` / `?key=` are accepted and forwarded upstream.

### Antigravity (OpenAI-compatible endpoint)

Antigravity's custom-provider config takes an OpenAI-compatible base URL
(see antigravity.google/docs/sdk/local-models). Point it at the proxy:

```text
Base URL: http://127.0.0.1:8787/v1     API key: any-dummy     Model: glm-4-plus
```

### Cursor

Settings → Models → override the OpenAI Base URL:

```text
http://127.0.0.1:8787/v1
```

### opencode

`opencode.json`:

```json
{ "provider": { "cs": {
    "npm": "@ai-sdk/openai-compatible",
    "options": { "baseURL": "http://127.0.0.1:8787/v1", "apiKey": "dummy" } } } }
```

### aider / Cline / Continue / anything with an OpenAI base URL

```bash
aider --model openai/glm-4-plus --openai-api-base http://127.0.0.1:8787/v1 --openai-api-key dummy
```

Cline/Continue: same three values (OpenAI-compatible, base URL above, dummy key).

## Any custom gateway (the other side)

The proxy's *upstream* is equally universal — `CS_UPSTREAM` plus two knobs:

| env | meaning |
|---|---|
| `CS_UPSTREAM_PROTOCOL` | wire protocol the upstream speaks: `openai` (default) \| `anthropic` \| `gemini` |
| `CS_UPSTREAM_HEADERS` | JSON object merged into every upstream request (custom gateways, vendor keys, `CF-Access-*`, ...) |
| `CS_UPSTREAM_API_KEY` | auth override; emitted in the upstream's native header (`Authorization`, `x-api-key` or `x-goog-api-key`) |
| `CS_MODEL_MAP` | `"clientname=upstreamname,..."` rename table |

Examples:

```bash
# Ollama (openai upstream)
CS_UPSTREAM=http://127.0.0.1:11434/v1 contextsweep-proxy --port 8787

# OpenRouter (openai upstream + custom headers)
CS_UPSTREAM=https://openrouter.ai/api/v1 \
CS_UPSTREAM_API_KEY=sk-or-... \
CS_UPSTREAM_HEADERS='{"HTTP-Referer":"https://my.box","X-Title":"contextsweep"}' \
contextsweep-proxy

# an Anthropic-compatible gateway driven by claude code or an OpenAI client
CS_UPSTREAM=https://gateway.internal/anthropic \
CS_UPSTREAM_PROTOCOL=anthropic CS_UPSTREAM_API_KEY=sk-ant-... \
contextsweep-proxy

# a Gemini-compatible gateway driven by an OpenAI client
CS_UPSTREAM=https://gateway.internal/v1beta \
CS_UPSTREAM_PROTOCOL=gemini CS_UPSTREAM_API_KEY=AIza... \
contextsweep-proxy
```

Client auth is forwarded verbatim unless `CS_UPSTREAM_API_KEY` overrides it,
and `CS_UPSTREAM_HEADERS` always wins. Unknown client headers, extra query
parameters and version-prefixed path variants are tolerated; CORS preflights
(`OPTIONS`) get a 204 with permissive headers for browser-based agents.
