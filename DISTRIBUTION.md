# DISTRIBUTION.md — getting contextsweep to a wider audience

Current state: **0.7.1 on PyPI packaging path** — MIT `LICENSE`, clean
`README.pypi.md` long description, author/maintainer metadata, classifiers,
three console CLIs, `.gitignore`, `scripts/check_release.sh`, and
`scripts/publish.sh`. CI (`.github/workflows/ci.yml`) builds, checks
metadata, tests on Python 3.10–3.13, and publishes tagged releases via
PyPI trusted publishing.

Ordered by audience-per-effort:

## 1. PyPI — automatic from GitHub tags (preferred)

CI (`.github/workflows/ci.yml`) is the release path:

1. **One-time PyPI trusted publisher** (OIDC, no tokens in GitHub).
   Because `contextsweep` is not on PyPI yet, use a **pending publisher**:
   - Open https://pypi.org/manage/account/publishing/
   - **Add a new pending publisher** (not “add publisher” on an existing project)
   - Fill **exactly** (claims from a failed run must match these):

     | Field | Value |
     |---|---|
     | PyPI project name | `contextsweep` |
     | Owner | `sumitnemade` |
     | Repository name | `contextsweep` |
     | Workflow name | `ci.yml` ← filename only, **not** `.github/workflows/ci.yml` |
     | Environment name | `pypi` |

   - Save. First successful tag publish creates the project.
2. **One-time GitHub**: repo → Settings → Environments → create `pypi`
   (name must be exactly `pypi`; no secrets required for Trusted Publishing).
3. **Every release** (after the pending publisher exists):
   ```bash
   # version already bumped in pyproject.toml + __init__.py + CHANGELOG.md
   git tag v0.7.1
   git push origin v0.7.1
   ```
   Or re-run the failed **Publish PyPI** job on the tag once the publisher is saved.

   Tag push runs every gate, then ships:

   Quality → Lint (ruff) → Types (mypy) → Tests (3.10–3.13) → Coverage (≥70%) →
   Security (bandit + pip-audit) → Semgrep → Build/twine → Install smoke →
   **Publish to PyPI** → **GitHub Release** (wheel + sdist + changelog notes).

### Trusted publishing troubleshooting

`invalid-publisher` / “no corresponding publisher” means PyPI has no row that
matches the GitHub OIDC claims. Typical mismatches:

- Workflow entered as `.github/workflows/ci.yml` instead of `ci.yml`
- Environment blank or not `pypi`
- Publisher added under the wrong account / wrong project name
- Pending publisher never created (required for first upload of a new name)

Manual token upload remains available for emergencies:

## 1b. PyPI — manual token upload (fallback)

**Name decision (checked 2026-12-07):** the distribution name is
**`contextsweep`** — verified free on PyPI, TestPyPI, and GitHub (zero
repos). Near-collisions were checked and rejected: `ctxkeeper`,
`contextgc`, `ctxvault` (PyPI taken); `contextwarden` / `ctxgc` /
`ctxkeep` / `contextkeep` (existing GitHub projects). `ctxsweep` is the
verified backup. The whole codebase carries the same name: import,
CLIs (`contextsweep`, `contextsweep-proxy`, `contextsweep-mcp`), env vars
(`CS_*`), archive ids (`cs_…`), stub tag (`[contextsweep:archived]`).
Usage/how-to-run lives in the README (single source of truth for users).

Do this first; every other channel links to it.

```bash
bash scripts/check_release.sh                             # build + twine + venv smoke
PYPI_TOKEN=pypi-... bash scripts/publish.sh --test        # TestPyPI
PYPI_TOKEN=pypi-... bash scripts/publish.sh               # real PyPI
# or manually:
python -m twine upload dist/contextsweep-0.7.0*           # real PyPI
python -m twine upload --repository testpypi dist/contextsweep-0.7.0*
```

Repo: https://github.com/sumitnemade/contextsweep — `[project.urls]` is set.
Preferred release path is tag → CI (see §1 above). Manual fallback:

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

## 2. Public GitHub repo — the permanent landing page

- Push to https://github.com/sumitnemade/contextsweep, tag `v0.7.0`, attach
  the GitHub Release with the wheel.
- Repo description + topics: `llm`, `agents`, `anthropic`, `claude-code`,
  `context-management`, `mcp`, `sqlite`.
- Badges: CI, PyPI version, Python versions.
- On PyPI.org: create project + trusted publisher for that GitHub repo
  (workflow `.github/workflows/ci.yml`, environment `pypi`).
- The **evidence is the hook**: link `LIVE_CLAUDE.md` — a measured
  long-running agentic session through the proxy: 279 requests,
  8,693 dead stores collected (superseded/stale/duplicate), 39% of context
  tokens removed before the API, recall verified. Numbers beat adjectives.

## 3. MCP registries — where MCP users already look

`contextsweep-mcp` is the recall server; list it in the directories:
- PR to the official `modelcontextprotocol/servers` README (community section)
- smithery.ai, pulsemcp.com, mcp.so submissions
- Each listing needs: one-line description, install command
  (`pip install contextsweep && contextsweep-mcp`), and a client config
  JSON snippet — keep those in `examples/`.

## 4. Client copy-paste guides — remove adoption friction

The tool is client-agnostic (OpenAI + Anthropic protocols). Keep three
ready-made snippets visible in the README (details in `CLAUDE_CODE.md`,
`PROXY.md`):

- **claude code**: `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` + proxy launch
- **codex / opencode**: `OPENAI_BASE_URL` equivalent
- **any OpenAI/Anthropic SDK**: point the base URL at the proxy

Most integrations are a two-env-var change — say that loudly.

## 5. Content push — the measured case study

The framing that lands: *"your agent's context is full of dead tool output —
contextsweep is a garbage collector for it."* Backed by the live pass:
- Show HN ("Show HN: I built a GC for LLM context windows — measured 39%
  fewer tokens on a real claude-code session")
- r/LocalLLaMA, r/ClaudeAI, dev.to write-up with the LIVE_CLAUDE numbers
- Include the before/after request anatomy (a `pytest` output swept 5 times
  in a row, one stub left behind) — concrete > abstract.

## 6. Later (after PyPI + repo have traction)

- Homebrew tap / `uvx`/`pipx` one-liners; npm wrapper so `npx` works
  for JS-first agent users
- Docs site (mkdocs-material on GitHub Pages), demo GIF
- 1.0 once the MCP surface is stable + a second independent user report

## Sequencing (one afternoon + one evening)

1. Afternoon: PyPI upload (30 min), GitHub repo + Release (1 h), README
   polish (30 min).
2. Evening: MCP registry submissions (1 h), client guide copy-paste blocks
   (30 min), draft the Show HN post (45 min) — post when CI + badges are green.
