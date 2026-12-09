# Changelog

## 0.7.1 — PyPI presentation and packaging polish

- Dedicated `README.pypi.md` as the PyPI long description (no press kit /
  star-begging); GitHub keeps the full `README.md`.
- Author / maintainer metadata: Sumit Nemade `<nemadesumit@gmail.com>`.
- Clearer project summary line; added Release notes project URL.
- Requires Python ≥ 3.10 (already enforced in 0.7.0 CI on Ubuntu 26.04).

## 0.7.0 — universal LLM/agent compatibility

- New client protocols on the proxy: **Gemini** (`:generateContent`,
  `:streamGenerateContent?alt=sse`, `:countTokens`, Gemini-shaped model
  listings) and **OpenAI Responses** (`/v1/responses` with SSE
  `response.*` events) — gemini CLI, antigravity, codex and the Agents SDK
  can now point at the proxy natively.
- Upstream wire-protocol selection: `CS_UPSTREAM_PROTOCOL=openai|anthropic|gemini`.
  Any client protocol can target any gateway; matching pairs pass through
  raw, differing pairs are translated (see COMPAT.md for the matrix).
- `CS_UPSTREAM_HEADERS` (JSON) injects custom gateway headers; Gemini auth
  (`x-goog-api-key` header or `?key=`) is accepted and forwarded.
- Tolerance for real-world tools: CORS preflights (OPTIONS → 204),
  `/v1beta/models` listings and `/v1beta/models/{id}` probes, version-prefix
  dedup for gemini-style upstream paths, unknown headers/params ignored.
- Tests: 121 → 152 (Gemini + Responses bridge unit tests and 13 end-to-end
  matrix tests against a scriptable fake upstream: every client×upstream
  combination, streaming shapes, header forwarding, probes).
- Fixed during the 0.6.0 live pass: evidence tooling queried `events.kind`;
  the schema column is `type`.
- Live pass: all four client protocols verified against the real GLM API
  with 0 upstream errors.

## 0.6.0

- Full rename to **contextsweep** (package, CLIs `contextsweep`,
  `contextsweep-proxy`, `contextsweep-mcp`, env `CS_*`, ids `cs_…`, db
  `contextsweep.db`); 121 tests, live passes on codex and claude code.
- MCP recall server, proxy curation on every request (superseded/duplicate/
  stale sweeps), idle-flush G2, native Anthropic bridge.
