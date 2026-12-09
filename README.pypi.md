# ContextSweep

A garbage collector for LLM agent context windows.

Dead tool output (old `pytest` logs, superseded file reads, stale scaffolds)
is scored, archived to local SQLite, and replaced with a short pointer stub.
Nothing is deleted — agents recall originals with `contextsweep_retrieve` /
`contextsweep_search`.

**Measured:** ~39% fewer context tokens on real Claude Code sessions
(6.3M → 3.9M), with recall verified. Zero runtime dependencies.

## Install

```bash
pip install contextsweep
```

Optional Anthropic extras (native `chat()` / exact token counting):

```bash
pip install "contextsweep[anthropic]"
```

Requires **Python ≥ 3.10**. License: **MIT**.

## Quick start (proxy)

```bash
CS_UPSTREAM=https://api.openai.com/v1 \
CS_UPSTREAM_API_KEY=sk-... \
CS_DB=$PWD/contextsweep.db \
  contextsweep-proxy --host 127.0.0.1 --port 8787
```

Point any OpenAI- / Anthropic- / Gemini-compatible client at the proxy:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8787/v1
ANTHROPIC_BASE_URL=http://127.0.0.1:8787
```

Every request is curated before it reaches the upstream API. Share `CS_DB`
with `contextsweep-mcp` so the agent can search and retrieve archived items.

## Console scripts

| Command | Role |
|---|---|
| `contextsweep` | Offline CLI (`run`, `flush`, `show`, `search`, `pin`, …) |
| `contextsweep-proxy` | HTTP proxy that runs `prepare()` on every request |
| `contextsweep-mcp` | MCP stdio server for archive recall tools |

## Python API

```python
from contextsweep import ContextSweep, Policy, CONTEXTSWEEP_TOOLS, dispatch_tool

keeper = ContextSweep(
    policy=Policy(max_context_tokens=100_000, protect_recent_messages=6),
    archive_path="contextsweep.db",
    session="my-agent",
)
managed = keeper.prepare(system=system_prompt, messages=conversation)
```

## Docs

- Source & issues: https://github.com/sumitnemade/contextsweep
- Proxy guide: https://github.com/sumitnemade/contextsweep/blob/main/PROXY.md
- Claude Code setup: https://github.com/sumitnemade/contextsweep/blob/main/CLAUDE_CODE.md
- Client × upstream matrix: https://github.com/sumitnemade/contextsweep/blob/main/COMPAT.md
- Changelog: https://github.com/sumitnemade/contextsweep/blob/main/CHANGELOG.md
