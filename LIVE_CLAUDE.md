# LIVE PASS — Claude Code → contextsweep proxy → real GLM API (v0.6.0)

Real end-to-end run, no mocks: **claude code CLI → contextsweep proxy
(`/v1/messages`, zai backend) → GLM via z-ai-web-dev-sdk**, on a long-running
agentic task (build a 6-module `inventory` Python package with pytest tests,
run the suite after every module).

## What was built for this pass

| piece | file | notes |
|---|---|---|
| Anthropic↔OpenAI bridge | `contextsweep/anthropic_bridge.py` | tool_use↔tool_calls (ids preserved), tool_result→role-tool, thinking/image dropped, tool_choice map, `$schema` stripped |
| `/v1/messages` over zai | `proxy.py::_zai_anthropic` | curates (v0.5 liveness) BEFORE translation; streams Anthropic SSE (message_start → content_block_* → message_delta → message_stop) |
| token estimation | `POST /v1/messages/count_tokens` | claude code probes this; cheap heuristic, no upstream round-trip |
| rate-limit hardening | `backends/zai_backend.mjs` | retry ladder 2×(2s/4s) → 5×(3s/8s/20s/40s) |
| global throttle + AIMD | `proxy.py::ZaiBackend` | `CS_MIN_UPSTREAM_INTERVAL` serializes spawns; `CS_UPSTREAM_AIMD=1` adapts the interval like TCP congestion control (+1s per 429, halved on success, capped) |

Offline coverage for this path: `tests/test_anthropic_bridge.py`,
`tests/test_throttle.py`, `tests/test_universal_proxy.py`.

## Live issues found → fixed

1. **Claude Code doesn't know `glm-4.6`** → assumes a 1M window and never
   auto-compacts. Benign: window management is the proxy's job; backstop
   (`CS_MAX_CONTEXT_TOKENS`) protects the upstream. Documented, no code change.
2. **GLM 429 storms**: agent bursts (main + small-fast model in parallel)
   exhausted the quota; old helper gave up after ~6s → 502 walls. Fixed with
   the 5-step ladder + global throttle + AIMD. Error rate dropped from 19%
   (run 1) to ~8% (runs 2-4) and the long dead-stalls disappeared.
3. **Turn ceilings vs quota walls**: retries consume wall-clock, so fixed
   `-p --max-turns` budgets ran out mid-task. Mitigation: resume-style runs —
   state lives on disk, each continuation prompt references what exists.

## Evidence (measured live; raw JSONL/SQLite not shipped in this repo)

- **279 proxied requests** across 4 claude-code runs (~60 upstream 429s, all
  absorbed by retries; zero proxy crashes).
- **Curation fired live on every request**: 8,693 collections total —
  3,696 `superseded` (dead stores: repeated `pytest`/`cat` runs on the same
  channel), 4,154 `stale` (old task-unreachable chatter), 843 `duplicate`.
  Cumulative **6,310,399 → 3,858,615 tokens (39% removed)** before hitting the
  real API; per-request sweeps grew as the session aged (e.g.
  `91ev duplicate=1 stale=40 superseded=50 54007->30981tok`).
- **Recall loop verified on live data**: 445 archive rows; a 15,366-char
  original restored via `contextsweep_retrieve` id, no stub leakage.
- Tool-calling round-trips verified twice with curl before the pass
  (`get_time` → `tool_use` block, `input_json_delta`, `stop_reason: tool_use`).

## Task outcome (honest state)

The agent built 6/6 modules + 5 test files (96 tests) but never reached full
green: quota walls ate the turn budgets of runs 1-4 (`Reached max turns`).
Final on-disk state after my cleanup of the agent's last partial edit
(duplicated `else:` in `cli.py`): **82 passed / 14 failed**
(`tests/test_report.py`, `tests/test_cli_inventory.py` behavior mismatches).
This is a workload artifact, not a proxy defect — every proxy-side issue
found live was fixed and tested.

## Reproduce (same shape as this pass)

```bash
CS_UPSTREAM_BACKEND=zai CS_PORT=8894 CS_DB=$PWD/cs.db \
  CS_SESSION=claude-live CS_MIN_UPSTREAM_INTERVAL=3 CS_UPSTREAM_AIMD=1 \
  CS_MAX_CONTEXT_TOKENS=48000 contextsweep-proxy
# client:
ANTHROPIC_BASE_URL=http://127.0.0.1:8894 ANTHROPIC_AUTH_TOKEN=dummy \
  ANTHROPIC_MODEL=glm-4.6 claude -p "<task>" --dangerously-skip-permissions
```

See [PROXY.md](PROXY.md) and [CLAUDE_CODE.md](CLAUDE_CODE.md) for full wiring.
