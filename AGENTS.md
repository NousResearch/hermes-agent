# Hermes Agent - Development Guide

Read each area's auto-loaded `AGENTS.md` before editing. `scripts/check`: 12k chars here,
30k per chain. Long form: `apps/docs/content/en/developer-guide/`.

This file is the canonical, exhaustive guide. `CLAUDE.md` (root) is a condensed
orientation layer derived from it — keep the two in sync when conventions change.

**Never give up on the right solution.**

## Design and review rules

One core serves CLI, TUI, Desktop, the Webapp (Desktop in a browser), ACP and messaging. One
gateway per host serves every profile and client; never add a per-profile gateway. The
`web/` dashboard is deprecated: new UI goes in Desktop.

- **Make every effort to keep existing workflows working across updates.** Ask what users might
  reasonably rely on today, even if it’s undocumented: a new prompt can break an unattended job
  while the feature still works interactively. This includes security fixes. Look for a way to
  preserve the workflow and the protection, and weigh any unavoidable disruption against the benefit.
- **Per-conversation prompt caching is sacred.** Mutating past context, swapping toolsets, code
  changing reasoning effort, reloading memories or rebuilding the system prompt mid-conversation
  breaks the cached prefix and multiplies the user's cost; the ONE exception is context compression.
  Slash commands that change system-prompt state defer to the next session, with an opt-in `--now`.
- **The core is a narrow waist; capability lives at the edges.** Every model tool is sent on
  every API call, so the bar for a new *core* tool is high (footprint ladder below).
- **Never lose the user's work or words.** Unless forced, updates and restarts wait for turns,
  subagents and watched processes; split oversized output or send a file, never cut it.
- **Avoid needless setup.** Infer defaults; config overrides them. Credentials may be required.

A change to the stock system prompt or `tools[]` fails `tests/ci/test_prompt_surface.py` until
`scripts/ci/prompt_surface.py render` is committed with it, and that snapshot
(`tests/fixtures/prompt_surface/`) needs a hermes-agent-core approval to merge.

## Contribution rubric

Triage sweeper: close only on `implemented_on_main`, `cannot_reproduce` or `incoherent`.
Maintainers decide taste; if unsure, leave open. Examples:
`apps/docs/content/en/developer-guide/contributing.md` § Contribution rubric.

**Wanted:** real bug fixes (repro on `main`, the exact line, the whole class incl. sibling paths);
reach at the edges (adapters, providers, models, UI features) wired into the existing setup UX;
god-file → module refactors; extending before duplicating (3+ PRs in one category → an ABC +
orchestrator); salvage by cherry-pick so authorship survives.

**Rejected even when well-built:** hooks with no concrete consumer; new `HERMES_*` env vars for
non-secret config (`.env` is secrets only, behaviour goes in `config.yaml`); a new core tool when
terminal + file or a skill already does the job; `offset`/`limit` pagination on instructional tools;
"fixes" that destroy the feature they secure; outbound telemetry without an opt-in gate; new repair
passes or argument aliases for malformed model tool calls; dropping enabled tools; per-task subagent
model routing in core (an installed plugin's job); user-facing `max_tokens` settings; plugins that
edit core or patch it at runtime; third-party products in core (list a repo in `plugin-catalog/`).

**Before you call it a bug,** verify the claim AND the intent (`git log -p -S "<symbol>"`): the
isolation is often the design (profiles are islands on purpose), an absence can be load-bearing,
and a fix that cannot point to the line where the bug manifests has an unverified premise.

**Prove it live:** run the real surface (CLI, TUI, Desktop, gateway) on `main` and on the fix, with
a temp `HERMES_HOME`; mocks are not proof. Desktop UI changes show before/after shots.

**Reviewing:** block on what an ordinary user will plausibly hit AND be hurt by (broken feature, lost
work, leaked secret, unapproved spend, regression). Contrived races and style are not blockers.

**Security:** `SECURITY.md` is the scope authority. A §3.1 finding goes private (GitHub Security
Advisories or security@nousresearch.com), never into a public issue, PR, commit or comment; §3.2
hardening is ordinary public work. Name the §2 boundary crossed, with a repro on `main`.

**Footprint ladder** (take the highest rung that solves it): extend existing code → CLI command +
skill → service-gated tool (`check_fn` answers reachability/opt-in, never per-session surface) →
plugin (it can bundle an MCP server) → new core tool (fundamental, broadly useful, unreachable
otherwise).

## Development Environment

`source ./activate` (`activate.fish`, `activate.ps1`) provisions and activates the PM environment;
pick an isolated `HERMES_HOME`/`HERMES_RUNTIME_DIR` first
(`apps/docs/content/en/reference/package-management.md#developer-workflow`). Tests need the separate
test environment in `CONTRIBUTING.md`. **`python scripts/check`** (`just check`) runs every blocking
lint check CI runs; `--install-hook pre-push` runs it on every push. `just` lists every developer
command; a new one is a `scripts/` file plus a recipe. The `HX0xx`/`PS-P0x` rules and their fixes
are in `scripts/code_health/config.py`; `# noqa` does not waive a finding,
`# health: allow <RULE> -- <why>` does.

## Project Structure

The filesystem is canonical. Load-bearing entry points:

- `run_agent.py`: `AIAgent` facade; the turn loop lives in `agent/turn_*.py`
- `cli.py`: `HermesCLI` (REPL, slash dispatch) + `hermes_cli/cli_*_mixin.py`
- `hermes_constants.py`: `get_hermes_home()`, `display_hermes_home()`, the profile-aware paths

**User state:** `~/.hermes/config.yaml` (settings), `.env` (secrets only), `logs/` (`hermes logs`);
all profile-aware via `get_hermes_home()`.

### Packages and Python shape

A topic that outgrows its file becomes a folder: `<stem>/__init__.py` is the **facade** (its
docstring names each module's job, `__all__` is the surface, PEP 562 `__getattr__` only for a
measured startup cost or import hazard it names; no behaviour; `tools/connectors/` is the model),
`<stem>/<topic>.py` holds the code. Flat `<stem>_<topic>.py` siblings (`gateway/run.py`,
`cron/scheduler.py`) stay until touched; add none unless an area AGENTS.md still prescribes one
(`tui_gateway` RPC methods, `tools/` backends). A family folder keeps its ABC/Protocol, one module
per variant and a name → variant table (`terminal_backends/`, its table still in
`backends.py`). Tool folders register from `tool.py`; tests mirror folders.

- **Find code by topic:** `search_files` for `def name` in `<stem>/` and `<stem>_*.py`, not the facade.
- **Imports go at module top:** topic modules import one another, never the facade; a cycle means
  a shared name belongs in a lower module. Patch where the name is looked up.
- **Size and complexity are ratcheted per unit:** new functions CC ≤ 20, ≤ 300 lines, nesting ≤ 6;
  files ≤ 2,000 lines; units already over may only go down (move code into `<stem>/`).
- **Shape:** code imports on 3.11 (no PEP 695 syntax); import has no side effect but tool registration
  and `hermes_constants`' retired-profile-home audit hook (no I/O, threads, config or env reads);
  input is parsed where it enters into a frozen dataclass, `Enum`, `Literal` or the area's wire model
  (Pydantic in `tui_gateway`); one return shape per function; dispatch by table, not `if name ==`
  ladders; collaborators are objects, not mixins; no module constant kept only for tests to patch.
- **No re-export shims for internal moves;** internal paths are not API. Moving a symbol means
  fixing its docs in the same PR (search `apps/docs`, `skills/`, every `AGENTS.md`).

## Rules that apply everywhere

- **No defensive clutter:** no wrappers or `try/except: pass` around code that cannot fail, no flags
  nobody sets, no dead code wired in without E2E proof. Comments keep the WHY, cut the WHAT.
- **Never infer process identity from argv substrings;** use
  `gateway.status.looks_like_gateway_command_line` / `hermes_cli.update_cmd._hermes_holder_subcommand`
  (HX003).
- **Never hardcode `~/.hermes`:** `get_hermes_home()` for paths, `display_hermes_home()` for text
  (HX001). `_get_profiles_root()` is HOME-anchored on purpose.
- **One process serves many profiles.** Code that runs outside a turn (boot probes, eviction,
  tickers, deferred callbacks, RPC methods, thread hops, child spawns) binds the owning profile scope
  explicitly; `os.environ`, module globals and import-time values hold the launch profile's, so an
  unbound read is a silent default-profile leak. Seams: `gateway/AGENTS.md`
  § Profile scope (HX002/HX004/HX005/HX012, PS-P05/P06).
- **state.db only via `persistence_assembly`** (`persistence/AGENTS.md`).
- **Machine facts and executable lookup go through `hermes_platform`.**
- **Pin direct dependencies exactly** (`==X.Y.Z`; git URLs and Actions to a SHA; a range needs a reason);
  after editing `pyproject.toml` run `hermes pm lock` and commit `uv.lock`; never mutate a Hermes
  environment with raw pip/uv.
- **Desktop/TUI TS:** feature nanostores, thin roots, narrow hooks, colocated actions, `interface`
  for props/shared shapes, dispatch tables over ladders.
- **Don't add core/plugin crossings:** core never imports a specific bundled plugin, and plugins
  use only the published plugin API (`hermes_cli/data/plugin_api.json`, `ctx`).
  `scripts/boundary_lint.py` fails the test suite (not `scripts/check`) on new ones.
- **A new config key or slash command ships with its docs** (`tests/ci/test_docs_drift.py`).
- **Commits and PRs:** search open and merged PRs first; rebase onto `main` before merging (a stale
  squash reverts newer fixes); per fix, extend a covering test, else add 1–2 invariant
  tests, red on the base.
- **Tests:** always `scripts/run_tests.sh`, never bare `pytest`; behaviour contracts, never
  change-detectors or source-reading tests; OS-specific code runs on that OS via
  `@pytest.mark.platforms(...)`, never by faking `sys.platform`; never write to `~/.hermes/`.

## Routing Table

| Area | Read | Covers |
|---|---|---|
| `run_agent.py`, `agent/` | `agent/AGENTS.md` | turn phases, message flow, compression, model/aux resolution, i18n |
| `cli.py`, `hermes_cli/` | `hermes_cli/AGENTS.md` | CLI, slash registry, config, `hermes update`, profiles / multiplex |
| `gateway/` | `gateway/AGENTS.md` | adapters, guards, streaming, token locks, § Profile scope |
| `plugins/platforms/` new adapter | `gateway/platforms/ADDING_A_PLATFORM.md` | step-by-step guide |
| `tools/`, `agent/subagents/`, `browser/`, `speech/`, `terminal_backends/` | `tools/AGENTS.md` | tools, toolsets, backends, delegation |
| `plugins/`, `hermes_cli/plugins*.py` | `plugins/AGENTS.md` | plugin kinds, compat contract, in-tree policy |
| `plugin-catalog/`, `agent-catalog/` | their `README.md` | admission rules (mirrored in the developer guide; keep identical) |
| `tui_gateway/`, `ui-tui/` | `tui_gateway/AGENTS.md` | process model, JSON-RPC, slash flow |
| `web/`, `hermes_cli/web_routers/` | `web/AGENTS.md` | deprecated dashboard; routers Desktop still uses |
| `apps/desktop/` | `apps/desktop/AGENTS.md`, `apps/desktop/src/AGENTS.md` | state authority, backend contract, Bot Mode |
| `skills/`, `optional-skills/`, `agent/curator*.py` | `skills/AGENTS.md` | authoring standards, curator |
| `cron/`, kanban | `cron/AGENTS.md` | scheduler invariants, kanban dispatcher |
| `persistence/`, `utils/` | their `AGENTS.md` | storage interface; what may live in `utils/` |
| `tests/` | `tests/AGENTS.md` | runner, placement, OS markers, `wine2e`, banned shapes |
| `pm/`, `pyproject.toml` | `pm/AGENTS.md` | pinning, PM environments, release-age rule |
| `hermes_platform/` | `hermes_platform/AGENTS.md` | host facts, resolvers |
| `acp_adapter/` | `apps/docs/content/en/developer-guide/acp-internals.md` | ACP server for editors |
| `providers/` | `providers/README.md` | `ProviderProfile` registry and ABC |

PR workflow: `CONTRIBUTING.md` (maintainers: the `hermes-agent-dev` skill, not shipped here).
