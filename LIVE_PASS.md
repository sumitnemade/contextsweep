# contextsweep LIVE PASS — real model, real CLI, no mocks

Two live passes, both against the **real GLM API** (`glm-4-plus` via
z-ai-web-dev-sdk), zero mocked responses.

* **Part 2 (0.4.0)** — the new proxy: real **codex CLI** → `contextsweep-proxy`
  → GLM, with real evictions and cross-session recovery through the archive.
* **Part 1 (0.3.0)** — the `prepare()` driver pass: three-leg comparison of
  unmanaged vs managed windows with native function calling.

---

# Part 2 — codex CLI → contextsweep proxy → GLM

Date: 2026-12-06 · contextsweep 0.4.0 · codex-cli **0.49.0** · backend `zai`.

```
codex exec ──► contextsweep-proxy :8892 ──► zai_backend.mjs (node) ──► GLM API
   │              prepare() per request          real streaming SSE
   └── MCP: contextsweep_search / _retrieve ──► SQLite archive ◄── evicted content
```

## What was proven

| claim | evidence |
|---|---|
| Real agent CLI drives through the proxy | 15 `POST /v1/chat/completions` from codex 0.49 (`"dir":"req"` JSONL lines) |
| Real function calling survives proxy+zai | codex executed `cat recipe.md` (its shell tool) — `tool_calls` in, tool results back |
| Streaming end-to-end | every request `"stream": true, "done": true` (GLM SSE passthrough) |
| Real evictions under a real budget | `CS_MAX_CONTEXT_TOKENS=12000`: `2ev 8067→8010tok`, `4ev 10754→9816tok`… (7 evicting requests) |
| G2: nothing dies with the window | 35s quiet gap → `idle_flush` event → the **2631-tok `cat` output** archived (`cs_0006_d0ac545d`) |
| **Cross-session memory** | exec 2 = brand-new codex conversation, forbidden to read files; it called `contextsweep_search`, then answered from the archive alone |
| Rate-limit hardening | 0 upstream 429/5xx in the final run (helper retries 429/50x with 2s/4s backoff before first byte) |
| System boilerplate stays out of the corpus | no `role:"system"` rows (proxy-side G2 ingest filter) |

## The two conversations

**Exec 1** — normal agentic task (fresh conversation):

    $ codex exec "Read the file recipe.md in this directory (cat it fully),
      then answer in one short sentence: what kind of document is it, and
      what is its headline BONSAI_TOKEN value?"

    → "This is a recipe archive document with the BONSAI_TOKEN=GLM-7311."

The `cat` returned 245 lines (~2600 tok). Later codex requests carried the
growing history; the proxy evicted lower-value turns into the archive and
stubbed them in-window (header evidence above).

**Exec 2** — *new process, empty context, files off-limits*:

    $ codex exec "You are in a NEW conversation; your context has no memory
      of previous sessions... Do NOT read any files from disk. Use the
      contextsweep MCP tools (contextsweep_search / contextsweep_retrieve)
      to find the archived content and report the exact value of BONSAI_TOKEN."

    → "The recipe.md file contains a **Recipe archive** document with the
       **BONSAI_TOKEN=GLM-7311** value."

The agent had no in-context trace of exec 1 — it recovered the fact purely
through the SQLite archive the proxy had built.

## Archive after both conversations (`items`, session `codex-live`)

```
cs_0000_cf496703  user       48   Read the file recipe.md in this directory (ca…
cs_0000_4b4b96c6  assistant  35   I'll read the recipe.md file to determine wh…
cs_0000_5b94b970  user       69   <environment_context>…
cs_0000_b0f41108  assistant  23   This is a recipe archive document with the B…
cs_0006_d0ac545d  tool     2631   {"output":"Total output lines: 245\n\n# Recip…  ← real cat output (G2 idle flush)
cs_0000_f17293af  user      105   You are in a NEW conversation; your context h…
cs_0000_a5a76977  assistant  30   I'll search the contextsweep archive for th…
cs_0003_deb7bfea  tool      957   [{"text":"[\n  {\n    \"archive_id\"…          ← MCP search result (evicted → archived)
cs_0000_b9c6aa67  assistant  31   The recipe.md file contains a **Recipe archi…
```

Archive event counts: `flush 12 · evict 9 · prepare 7 · search 2 · recall 1 ·
idle_flush 1`. Rows containing the sentinel `GLM-7311`: **4** (max 2631 tok).

### Reproduce (same shape as this pass)

```bash
CS_UPSTREAM_BACKEND=zai CS_PORT=8892 CS_DB=$PWD/cs.db \
  CS_SESSION=codex-live CS_MAX_CONTEXT_TOKENS=12000 CS_IDLE_FLUSH_SECS=15 \
  contextsweep-proxy
```

Proxy notes: share `CS_DB` with `contextsweep-mcp`. Codex config
(`CODEX_HOME/config.toml`): custom provider
`base_url = http://127.0.0.1:8892/v1`, `wire_api = "chat"`,
plus `[mcp_servers.contextsweep]` on the same DB/session — [PROXY.md](PROXY.md).

### Notes

* codex **≥ 0.50** removed `wire_api = "chat"` (Responses-only, openai/codex
  discussion #7782); this pass pins `@openai/codex@0.49.0`.
* The zai backend always calls the real GLM API; proxy-side translation is
  transport-level only (SSE framing / delta merging), never content.
* The 12k budget sits deliberately close to codex's fixed overhead
  (~6.2k system+tools) so a ~2.6k tool result forces visible evictions.

---

# Part 1 — prepare() driver pass (0.3.0)

Run: 2026-12-05 · model `glm-4-plus` via z-ai-web-dev-sdk · archive: real
SQLite via the installed `contextsweep` CLI · every token figure below is the
API's own `usage.prompt_tokens` (not an estimate).

## What was tested

A three-leg live pass over one conversation (18 messages: 120-line scaffold
dump, 4 stale tool results, an auth tool result with a planted bug, and a
final two-part question):

1. **Unmanaged** — full originals sent to the model.
2. **prepare()** — `contextsweep run --budget 4500 --reserve 500` archives
   and stubs (real DB `live.db`, session `live`).
3. **Managed agent loop** — stubbed window + native function calling; the
   model may `contextsweep_retrieve` / `contextsweep_search`, and the driver
   dispatches through the real CLI (`contextsweep show` / `search`).

The trap: the final question asks for `SCAFFOLD_FLAG_2026=cs-live-9f31`,
planted only in the scaffold's **tail** (stub summaries keep only the head) —
after eviction, the value exists *only in the archive*.

## Results

| leg | prompt tokens (API) | result |
|---|---|---|
| unmanaged | **6,359** | flag ✓, root cause ✓ |
| managed, first call | **4,161** (−35%) | root cause ✓; model saw only the stub |
| managed, recall call | 6,838 | flag ✓ (recovered from archive) |

- Eviction: `cs_0000_d1a7260d` (turn 0, scaffold): **2,206 → 51 tokens**,
  score 0.166 — lowest value-per-token, exactly as designed.
- The managed model **natively called** `contextsweep_retrieve
  {"archive_id": "cs_0000_d1a7260d"}` (8,801 chars returned via
  `contextsweep show`), then answered both questions correctly:
  > (1) SCAFFOLD_FLAG_2026 value is "cs-live-9f31"
  > (2) Root cause: verify_token uses datetime.now() (local time) instead of UTC.
- Zero information loss: the answer quality matches the unmanaged baseline.

## Findings (all observed live, all actionable)

1. **Native function calling is the integration that works.** A text protocol
   (`TOOL_CALL ...` lines) announced in an assistant-role preamble was
   **ignored** — the model answered honestly ("I cannot determine the value")
   but never recalled. Switching to OpenAI-style `tools` + `role:"tool"`
   feedback produced a correct tool call on the first try. For any harness:
   pass the tool schemas natively; do not rely on in-band protocols.
2. **Calibrate the token counter.** HeuristicCounter estimated the same
   conversation at 5,147 vs the API's real 6,359 (glm-4-plus ≈ 1.24× denser).
   Budgets set on heuristic counts will under-evict; swap in
   `AnthropicCounter` or calibrate the budget by a measured factor.
3. **Recall re-inflates the window.** Retrieving the full 2.2k-token scaffold
   pushed the follow-up call to 6,838 tokens — slightly *above* the unmanaged
   baseline. The workflow assumes selective recall (search → excerpt → only
   retrieve what is needed) and re-running `prepare()` after recall rounds;
   blanket retrieval defeats the savings.

## Reproduce

```bash
cd scripts/live_work        # driver: live_pass.mjs (SDK symlinked)
rm -f live.db* managed.json conv.json live_transcript.json
node live_pass.mjs          # ~6 s, three legs, verdict JSON at the end
```

Raw evidence: `live_pass_transcript.json` — both answers verbatim, per-call
`usage` figures, the prepare() report, the tool-call exchange, and the final
verdict (the raw conversation is rebuilt by the driver, not stored).
