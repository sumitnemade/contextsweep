# Changelog

## 0.8.0 — enterprise hardening

Everything below was driven by a source-level enterprise-readiness assessment
(gaps G1–G6, prioritized P0/P1/P2); the curation engine itself is unchanged.

- **Security**: `CS_PROXY_TOKEN` local access control (constant-time, 401 with
  `WWW-Authenticate`); non-loopback binds without a token are refused at
  startup unless `CS_ALLOW_UNSAFE_BIND=1`; optional TLS termination
  (`CS_TLS_CERT`/`CS_TLS_KEY`); graceful SIGTERM/SIGHUP shutdown — in-flight
  requests drain, every session's leftovers are flushed, the archive closes
  cleanly (`docker stop` no longer loses the last exchange).
- **Observability**: `GET /metrics` in Prometheus text format (requests,
  responses by status, token savings, evictions by reason, auth failures,
  latency histogram, archive/session gauges); `X-CS-Request-Id` on every
  response, `rid` in JSON logs, `[req:...]` in archive events; `GET /readyz`
  readiness distinct from `/healthz` liveness; stable error codes
  (`cs_auth_required`, `cs_body_too_large`, `cs_upstream_error`, ...).
- **Concurrency**: per-session locking replaces one process-wide lock
  (sessions stop blocking each other); the shared Archive connection is
  explicitly serialized (CPython's sqlite3 statement cache is not
  thread-safe — caught by a hammer test); `PRAGMA busy_timeout` +
  `synchronous=NORMAL`; `CS_KEEPER_TTL` bounds the keeper registry.
- **Data lifecycle**: `contextsweep backup` (SQLite online backup API —
  consistent snapshots while the proxy serves), `contextsweep export`
  (NDJSON for SIEM/legal hold, `--since` filter), `CS_RETENTION_DAYS`
  retention-as-code at startup (pin-protected), `purge_all` across sessions.
- **Deployment**: `CS_CONFIG_FILE` (JSON keyed by env names, unknown keys
  refused — typos configure nothing silently); multi-stage non-root
  Dockerfile with `/data` volume and `/healthz` HEALTHCHECK;
  `docker-compose.yml` reference deployment.
- **Robustness**: Hypothesis fuzz harness over all four protocol bridges
  (10k-example burst) — found and fixed four crash bugs, all of the same
  truthy-but-wrong-container-type pattern (`{"choices": true}` et al.).
  `hypothesis` is a dev-only extra; runtime dependencies remain zero.
- **Supply chain**: CycloneDX 1.5 SBOM (`scripts/make_sbom.py`) generated in
  CI and attached to GitHub Releases; tag publishes already use PyPI trusted
  publishing with attestations.
- 64 new tests (security, ops, concurrency, config, lifecycle, fuzz,
  TLS/readiness) — 216 total.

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
