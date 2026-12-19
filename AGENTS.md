# Guia de desenvolvimento — Consultora de Cardápio da Dona Maria

Este repositório é um fork do Hermes Agent que entrega a consultora já configurada ([ADR 0010](docs/adr/0010-entrega-como-fork-do-hermes.md)). O arquivo tem duas partes: esta, que orienta quem desenvolve a consultora, pessoa ou agente de código, e o guia de desenvolvimento do próprio Hermes, mantido mais abaixo como veio do projeto original. O guia do Hermes vale quando a mudança toca o código dele.

Este arquivo não é o texto da consultora: as regras que ela segue na conversa com a Dona Maria ficam em `.hermes.md`, na raiz ([ADR 0009](docs/adr/0009-agents-md-de-desenvolvimento-e-de-conversa.md)).

## Fontes de verdade

Em caso de dúvida, vale esta ordem:

1. [docs/desafio-senior-ai-engineer.md](docs/desafio-senior-ai-engineer.md): o que foi pedido.
2. [docs/spec.md](docs/spec.md): o que será construído e como saber que está pronto. Os critérios são citados pelo identificador (CA-09, RNF-05a).
3. [docs/adr/](docs/adr/README.md): como será construído e por quê.
4. [docs/plano-de-implementacao.md](docs/plano-de-implementacao.md): em que ordem, em fatias verticais, e o critério de pronto de cada uma.

## Antes de planejar ou editar

Leia o [índice dos ADRs](docs/adr/README.md) e os ADRs da área em que a mudança toca. As decisões já foram pesadas contra alternativas; reabrir uma delas sem saber disso costuma repetir uma opção já descartada.

| Área | ADR |
|---|---|
| Modelo e provedor | [0001](docs/adr/0001-modelo-e-provedor.md) |
| Tools e servidor MCP | [0002](docs/adr/0002-tools-como-servidor-mcp.md) |
| Estado e invariante | [0003](docs/adr/0003-armazenamento-do-estado.md) |
| Memória e retomada entre sessões | [0004](docs/adr/0004-memoria-do-hermes.md) |
| Busca na web | [0005](docs/adr/0005-busca-na-web.md) |
| `SOUL.md`, `.hermes.md` da consultora, skills | [0006](docs/adr/0006-context-files-e-skills.md), [0009](docs/adr/0009-agents-md-de-desenvolvimento-e-de-conversa.md) |
| `hermes_home/`, toolsets ligados, planilha, segredos | [0007](docs/adr/0007-empacotamento-e-superficie-de-tools.md) |
| Roteiros de conversa, avaliação do agente | [0008](docs/adr/0008-roteiros-de-conversa.md), [0012](docs/adr/0012-estrategia-de-avaliacao.md) |
| Trava, validação, o que o agente não pode fazer | [0011](docs/adr/0011-barreiras-contra-acao-indevida.md) |
| Entrega como fork do Hermes, o que pode mudar no código dele | [0010](docs/adr/0010-entrega-como-fork-do-hermes.md) |

## Decisões não mudam sem registro

O código segue o ADR. Uma decisão só muda quando a mudança fica escrita em `docs/adr/`, para que quem leia o repositório encontre a decisão atual e o motivo da troca.

- **A implementação pede algo diferente do ADR.** Pare antes de escrever o código, explique o conflito ao dono do repositório e proponha a mudança no ADR. Código que contradiz um ADR em silêncio é defeito, mesmo que funcione.
- **ADR com status Proposto.** Pode ser corrigido no próprio arquivo, com a aprovação do dono do repositório.
- **ADR com status Aceito.** A decisão não é editada. Crie um ADR novo com o próximo número, explicando o que mudou e por quê. O antigo passa a `Substituído por NNNN` e continua no repositório como histórico.
- **Itens de "Em aberto".** São hipóteses. Ao confirmar ou derrubar uma, registre o resultado no próprio ADR, com a data e a evidência (comando rodado e saída, ou trecho da documentação). Se o resultado derrubar a decisão, vale a regra do status do ADR.
- **Decisão de arquitetura que nenhum ADR cobre.** Registre um ADR novo junto com a mudança, com as mesmas seções dos existentes: contexto, decisão, alternativas consideradas, consequências e como verificar.
- **Mudança de status.** Passar um ADR de Proposto para Aceito depende de confirmação explícita do dono do repositório.
- **Índice e spec em dia.** Toda mudança em ADR atualiza o [índice](docs/adr/README.md). Se ela fechar ou reabrir um ponto da seção 6 da [spec](docs/spec.md), atualize a spec também.

## Regras de implementação que vêm da spec

Resumo para não esquecer; o texto que vale é o da spec.

- Os testes das tools são escritos antes da implementação e rodam sem rede e sem modelo (RNF-09).
- Dinheiro usa aritmética decimal, com arredondamento só no valor final exibido (RNF-01b).
- A trava da lista de compras fica no código da tool. Instrução em prompt é reforço (RNF-00, CA-09b).
- Todo número de custo, saldo e preço sai de uma tool (CA-19b).
- Nenhuma chave de API no repositório; credenciais por variável de ambiente, com `.env.example` (RNF-07).

## Commit, push e pull request de uma fatia

Cada fatia é uma branch `feat/fatia-N-<nome>` ([plano](docs/plano-de-implementacao.md)) e vira um pull request para `main`. Ao fazer commit e push de uma fatia, abra o PR ou atualize o que já existe. A descrição do PR precisa dizer o que foi feito naquela fatia, para quem revisa entender a entrega sem abrir o diff:

1. **Resumo.** Qual fatia é (F0, F1…), o objetivo e os critérios da spec que ela cobre (CA-xx, RNF-xx).
2. **O que entrou.** Núcleo, tools do servidor MCP, skills, `.hermes.md`, roteiros e docs, um item por mudança.
3. **Provas do critério de pronto.** A situação das três: pytest do núcleo (quantos testes e se passam), checklist de conversa real e roteiro automatizado. O que não rodou aparece como pendente, com o motivo.
4. **Decisões para o dono confirmar.** As decisões de implementação tomadas na fatia e os ADRs criados ou alterados.
5. **Pendências.** O que ficou para depois ou depende de algo externo, como uma chave de API.

O conteúdo sai da seção "Situação da FN" do plano de implementação, que é atualizada no mesmo push. A cada novo push na branch de um PR aberto, comente no PR o que aquele push acrescentou ou atualize a descrição. Mensagens de commit seguem `<tipo>: <descrição> (fatia N)`.

---

# Hermes Agent - Development Guide

This root file is a hub: what applies everywhere, then a routing table. Each area's `AGENTS.md`
loads automatically when you work in that directory; read it before editing there.
`python scripts/check` caps this file at 12k chars and every root-to-area chain at 30k: long form
goes in `apps/docs/content/en/developer-guide/`.

**Never give up on the right solution.**

## What Hermes Is

Hermes is a personal AI agent that runs one agent core across a CLI, a TUI, an Electron desktop
app, a web dashboard, ACP editors and a messaging gateway (25+ platform plugins). It is extended
through **plugins and skills**, not by growing the core.

Two invariants shape almost every design decision and are the lens for reviewing any change:

- **Per-conversation prompt caching is sacred.** Mutating past context, swapping toolsets,
  reloading memories or rebuilding the system prompt mid-conversation breaks the cached prefix and
  multiplies the user's cost; the ONE exception is context compression. Slash commands that change
  system-prompt state defer to the next session, with an opt-in `--now` (`/skills install --now`).
- **The core is a narrow waist; capability lives at the edges.** Every model tool is sent on
  every API call, so the bar for a new *core* tool is high. New capability should arrive as a
  CLI command + skill, a service-gated tool, or a plugin — not as core surface.

A change to the stock system prompt or `tools[]` fails `tests/ci/test_prompt_surface.py` until
`scripts/ci/prompt_surface.py render` is committed with it, and that snapshot
(`tests/fixtures/prompt_surface/`) needs a hermes-agent-core approval to merge.

## Contribution rubric

The project's intent layer, for contributors and for the triage sweeper (which may only close on
`implemented_on_main`, `cannot_reproduce` or `incoherent`; taste-based closes are a maintainer's
call, and when in doubt a PR stays open). Long form with examples:
`apps/docs/content/en/developer-guide/contributing.md` § Contribution rubric.

**Wanted:** real bug fixes (repro on `main`, the exact line, the whole class incl. sibling paths);
reach at the edges (adapters, providers, models, UI features) wired into the existing setup UX;
god-file → module refactors; extending before duplicating (3+ PRs in one category → an ABC +
orchestrator); behaviour-contract tests; E2E with real imports against a temp `HERMES_HOME` for
resolution, config, security and I/O changes; salvage by cherry-pick so authorship survives.

**Rejected even when well-built:** hooks with no concrete consumer; new `HERMES_*` env vars for
non-secret config (`.env` is secrets only, behaviour goes in `config.yaml`); a new core tool when
terminal + file or a skill already does the job; `offset`/`limit` pagination on instructional tools;
"fixes" that destroy the feature they secure; outbound telemetry without an opt-in gate;
change-detector tests; plugins that touch core files; third-party products in the core tree (ship a
standalone plugin repo).

**Before you call it a bug,** verify the claim AND the intent (`git log -p -S "<symbol>"`): the
isolation is often the design (profiles are islands on purpose), an absence can be load-bearing,
and a fix that cannot point to the line where the bug manifests has an unverified premise.

**Security:** `SECURITY.md` is the scope authority. A §3.1 finding goes private (GitHub Security
Advisories or security@nousresearch.com), never into a public issue, PR, commit or comment; §3.2
hardening is ordinary public work. Name the §2 boundary crossed, with a repro on `main`.

**Footprint ladder** (take the highest rung that solves it): extend existing code → CLI command +
skill → service-gated tool (`check_fn` answers reachability/opt-in, never per-session surface) →
plugin → MCP server in the catalog → new core tool (fundamental, broadly useful, unreachable
otherwise).

## Development Environment

`source ./activate` (`activate.fish`, `activate.ps1`) provisions and activates the PM environment; pick an isolated `HERMES_HOME`/`HERMES_RUNTIME_DIR` first
(`apps/docs/content/en/reference/package-management.md#developer-workflow`). Tests need the separate test
environment in `CONTRIBUTING.md`. **`python scripts/check`** (`just check`) runs every blocking
lint check CI runs, with CI's pinned tools; `--install-hook pre-push` runs it on every push (re-run
after pulling to refresh the hook). `just` lists every developer command (lefthook calls the same
recipes); a new command is a `scripts/` file plus a recipe. The `HX0xx`/`PS-P0x` rules and their
fixes are in `scripts/code_health/config.py`; `# noqa` does not waive a finding,
`# health: allow <RULE> -- <why>` does.

## Project Structure

The filesystem is canonical. Load-bearing entry points:

```
hermes-agent/
├── run_agent.py          # AIAgent facade; the turn loop lives in agent/turn_*.py
├── cli.py                # HermesCLI (REPL, slash dispatch) + hermes_cli/cli_*_mixin.py
├── persistence/          # storage interface and its sqlite/ backend
├── hermes_constants.py   # get_hermes_home(), display_hermes_home() — profile-aware paths
├── scripts/              # check, run_tests.sh, code_health/, ci/
├── evals/                # live-model A/B and probe harnesses
└── apps/docs/            # Fumadocs docs app
```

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
  and `hermes_constants`' retired-profile-home audit hook (no I/O, threads, config or env reads); input is parsed where it enters into a frozen dataclass, `Enum`,
  `Literal` or the area's wire model (Pydantic in `tui_gateway`); one return shape per function;
  dispatch by table, not `if name ==` ladders; collaborators are objects, not mixins; no module
  constant kept only for tests to patch.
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
  unbound read is a silent default-profile leak. Binding points and seams: `gateway/AGENTS.md`
  § Profile scope (HX002/HX004/HX005/HX012, PS-P05/P06).
- **state.db only via `persistence_assembly`** (`persistence/AGENTS.md`).
- **Machine facts and executable lookup go through `hermes_platform`.**
- **Dependencies carry upper bounds** (`>=floor,<next_major`; git URLs and Actions pinned to a SHA);
  after editing `pyproject.toml` run `hermes pm lock` and commit `uv.lock`; never mutate a Hermes
  environment with raw pip/uv.
- **TypeScript (desktop, TUI):** feature-owned nanostores over threaded state, thin route roots,
  narrow hooks and colocated action modules, `interface` for props and shared shapes, table-driven
  dispatch over condition ladders; desktop keeps routes in `src/app`, atoms in `src/store`, pure
  helpers in `src/lib`.
- **Don't add core/plugin crossings:** core never imports a specific bundled plugin, and plugins
  use only the published plugin API (`hermes_cli/data/plugin_api.json`, `ctx`). Existing crossings
  are baselined; `scripts/boundary_lint.py` fails the test suite (not `scripts/check`) on new ones.
- **A new config key or slash command ships with its docs** (`tests/ci/test_docs_drift.py`).
- **Commits and PRs:** rebase onto `main` before merging (a squash from a stale branch silently
  reverts newer fixes); 1–2 invariant tests per fix, proven red on the base.
- **Tests:** always `scripts/run_tests.sh`, never bare `pytest`; behaviour contracts (and
  Hypothesis for property/stateful contracts), never change-detectors or source-reading tests;
  OS-specific code runs on that OS via `@pytest.mark.platforms(...)`, never by faking
  `sys.platform`; never write to `~/.hermes/`.

## Routing Table

| Area | Read | Covers |
|---|---|---|
| `run_agent.py`, `agent/` | `agent/AGENTS.md` | turn phases, message-flow invariants, compression, model/aux resolution, i18n |
| `cli.py`, `hermes_cli/` | `hermes_cli/AGENTS.md` | CLI mixins, slash registry, config system, skins, `hermes update`, profiles / multiplex |
| `gateway/` | `gateway/AGENTS.md` | adapters, message guards, streaming, notifications, token locks, § Profile scope |
| `plugins/platforms/` new adapter | `gateway/platforms/ADDING_A_PLATFORM.md` | step-by-step adapter guide |
| `tools/` | `tools/AGENTS.md` | adding tools, registry, toolsets, delegation, session-scoped surface tools |
| `plugins/`, `hermes_cli/plugins*.py` | `plugins/AGENTS.md` | plugin kinds, native compat contract, in-tree policy, boundary lint |
| `plugin-catalog/` | `plugin-catalog/README.md` | catalog admission rules (mirrored in the developer guide; keep identical) |
| `tui_gateway/`, `ui-tui/` | `tui_gateway/AGENTS.md` | process model, JSON-RPC transport, slash flow |
| `web/`, `hermes_cli/web_routers/` | `web/AGENTS.md` | dashboard embeds the real TUI |
| `apps/desktop/` | `apps/desktop/AGENTS.md`, `apps/desktop/src/AGENTS.md` | state authority, gateway backend contract, slash palette, Bot Mode |
| `skills/`, `optional-skills/`, `agent/curator*.py` | `skills/AGENTS.md` | frontmatter, authoring standards, curator |
| `cron/`, kanban | `cron/AGENTS.md` | scheduler invariants, job fields, kanban dispatcher |
| `tests/` | `tests/AGENTS.md` | runner, placement, Hypothesis, OS markers, `wine2e`, banned shapes |
| `pm/`, `pyproject.toml` | `pm/AGENTS.md` | pinning policy, PM-owned environments, release-age rule |
| `hermes_platform/` | `hermes_platform/AGENTS.md` | host facts, resolvers |
| `acp_adapter/` | `apps/docs/content/en/developer-guide/acp-internals.md` | ACP server for editors |
| `providers/` | `providers/README.md` | `ProviderProfile` registry and ABC |

PR workflow: `CONTRIBUTING.md` (maintainers: the `hermes-agent-dev` skill, not shipped here).
