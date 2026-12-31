# tui_gateway/ + ui-tui/ — the TUI and its JSON-RPC backend

Applies on top of the root `AGENTS.md`. The Ink TUI is opt-in (`hermes --tui`, `HERMES_TUI=1`
or `display.interface: tui`); the default is the classic CLI. `tui_gateway` handlers and wire contracts
also serve Desktop, the Webapp and the dashboard `/chat`, so a change here reaches all of them.

## Process model

```
hermes --tui
  └─ Node (Ink)  ──WebSocket /api/ws, hermes-gateway-v1──  the profile's gateway owner
       │  (URL + single-use ticket:                              ├─ session authority: sessions, AIAgent, tools
       │   ui-tui/scripts/gateway_bootstrap.py)                  └─ tui_gateway handlers (non-session methods)
       └─ renders transcript, composer, prompts, activity
```

Ink attaches to the profile's shared gateway owner (`hermes gateway run`, started on demand with
its idle exit), never to a private child. `ui-tui/scripts/gateway_bootstrap.py` is a thin wrapper
over `hermes_cli/gateway_runtime_attach.py::attach_gateway`, the attach `hermes gateway attach
--json` gives any other local client. Only `HERMES_TUI_GATEWAY_URL` (the dashboard's `/chat`)
dials another URL, and then negotiates the wire from that listener's ready frame.

TypeScript owns the screen. Python owns sessions, tools, model calls, and slash-command logic.
Never move agent behaviour into the renderer.

## Transport

Newline-delimited JSON-RPC frames over a WebSocket (`/api/ws`, `tui_gateway/ws.py`) or stdio
(`tui_gateway/entry.py`), peer-to-peer. On the owner's ticketed socket, session methods (the
`hermes-gateway-v1` `CANONICAL_METHODS` below) go to the session authority; other methods reach these
handlers only with a full interactive grant (`ws_legacy_fallback.py`). Client→server method calls, server→client
**requests** (the agent asking the user something: `approval`, `clarify`, `sudo`, `secret`, `vault.*`,
`connection`, the desktop read/act bridges) and server→client `event` notifications. `tui_gateway/server.py`
is the facade with the method/event catalog; methods live in `methods_*.py` siblings (`methods_config`,
`methods_complete`, `methods_browser`, `methods_bot_relay`, ...), event publishing in
`event_publisher.py` / `event_replay.py`, server→client requests in `server_requests.py` (`send()` blocks
the agent thread until the response frame with the same `srq-<hex>` id arrives; `cancel` withdraws with a
`request.cancel` event; `open_requests(sid)` is what `session.resume` / `session.events.since` replay so a
reconnecting client re-renders the still-open questions). A client says once per connection that it
answers them (`client.capabilities {server_requests: true}`, sent by the shared channel on `gateway.ready`);
a WebSocket client that never did is an app build older than server→client requests, and `send()` fails
fast for it instead of stalling the agent for the deadline. Desktop reaches the same server over WebSocket
via `apps/shared` (`JsonRpcGatewayClient`, `onRequest`). New RPC = a new `methods_<topic>.py` or an entry
in an existing topical sibling, registered in the table. The gateway's socket answers `-32601` for a
`session.*`, `prompt.*` or `message.*` name registered only here (`ws_legacy_fallback.py` lists the exceptions), so those also need a handler in
`gateway/session_controls.py::AuthorityConnection.handlers`. A handler that can block (subprocess,
network, model call) must not hold up later requests on its connection: one registered here joins
`_LONG_HANDLERS`; an `AuthorityConnection` one is awaited on the socket's serial lane, so run the work
off the loop and use a lane in `ws.py` or a `DeferredReply` (`gateway/session_llm_oneshot.py`).
Then run `scripts/gen_gateway_contracts.py` and `scripts/gen_serve_handler_ledger.py` and commit the output.

**The wire is declared in Python and generated for TypeScript** (`tui_gateway/contracts/`). Every method
has a `Params` + `Result` model, every server→client request a `Params` + `Result`, every event a
`Payload` — one Pydantic class each, `extra="forbid"` by default (`OpenModel` for producer-owned dicts).
An undeclared name fails `test_generated.py`; the dispatcher rejects unknown param keys
(`4000` + key path) and, under `HERMES_TEST_ISOLATION=1`, raises `ContractViolation` when a handler's
result or an emitted payload does not match its model (production only logs). `apps/shared/src/
gateway-contract.generated.ts` (`RpcMethods`, `ServerRequestMap`, `BackendGatewayEventMap` + every value
shape) and `gateway-contract.openrpc.json` are rendered by `scripts/gen_gateway_contracts.py`;
`tests/tui_gateway/contracts/test_generated.py` fails when they are stale, so the loop is: change the model →
regenerate → `tsc` shows every consumer the field moved. `apps/shared/src/gateway-events.ts` only adds
the client-local synthetic events and the `GatewayEvent` envelope on top.
The native `hermes-gateway-v1` transport has a separate `CANONICAL_METHODS` catalog in
`contracts/canonical*.py`, declared with `canonical_method(...)`. `gateway/session_controls.py::
AuthorityConnection` validates parameters and successful results against it; unknown/missing
parameter keys return `4001 invalid_params`. Reuse a standalone model only when its wire is
identical: shared method names can carry different snapshots, admission receipts and producer
results. The same generator emits `CanonicalRpcMethods` and OpenRPC `x-canonical-methods` without
widening `RpcMethods`. `tests/gateway/test_canonical_wire_contract.py` checks handler coverage.
A method family whose names exist only at runtime (`plugin.<plugin_id>.<name>`) is one
`canonical_namespace(...)` entry in `CANONICAL_NAMESPACES` instead: a pattern, a prefix, open params and the
`runtime.describe` capability clients gate on (`CanonicalRpcNamespaces` / OpenRPC `x-canonical-namespaces`).
New question for the user = `gateway/session_server_requests.py::ask_viewer` (`ask_viewer_result` for a
structured answer) on the gateway, which owns the
chats (`_ask(...)` covers only a standalone `serve`/dashboard backend and app-level cards), a handler in
`apps/desktop/.../gateway-event/server-requests.ts` and `ui-tui/src/app/createServerRequestHandler.ts`,
and a `server_request(...)` in `contracts/server_requests.py`.
New event = `event("<type>", Payload)` in `contracts/events.py`; the emitter is checked against it.

## Profile scope in RPC methods

One gateway (or standalone `serve`) process hosts sessions from several profile homes. The launch
profile is a profile: "default" means the launch home, never `~/.hermes`. A multi-home host calls
`set_multiplex_active(True)` at boot, else when it first hosts a non-launch home
(`launch_profile_policy.py`); without it every fail-closed guard is silently off. Every method that reads or writes home-, config- or `.env`-derived state runs under
`server.py::@_profile_scoped` (the explicit `profile` argument, else the live session's
`profile_home`, else the socket ticket's profile) and, for tool/agent construction,
`methods_tools.py::_profile_scoped_rpc`; the tokens come from `model_switch.py::
_profile_runtime_scope_tokens(profile_home)` — home + secret scope + terminal scope together.
**A method that sets only `get_hermes_home_override()` is half-bound**: config paths resolve to the
right profile while credentials and `TERMINAL_*` policy still come from the launch profile.
Off-turn paths bind the same way: `session_lifecycle.py::_finalize_session` / `_teardown_session`
enter `_session_profile_runtime_scope(session)` around `on_session_end`, the memory commit and
`agent.close()` (their callers are unscoped reapers, Timers, atexit and pool threads); background
threads start via `agent.memory_provider.spawn_context_thread`, never bare `threading.Thread`;
children act for the served profile through `terminal_backends/local.py::served_profile_child_env`
(`hermes -p X` workers, `key_cmd` helpers, browser drivers), never `dict(os.environ)`. Find
unscoped handlers before adding one: `search_files` for `^(async )?def ` with
`file_glob="methods_*.py"` in `tui_gateway/`, `context=1`, and check each for `_profile_scoped`. Probe with two on-disk homes and a `.env` name present only in the secondary:
call the method for that session and assert the secondary's value resolves and the launch
profile's does not, and that `os.environ` is unchanged afterwards.

## Key surfaces

| Surface | Ink component | Gateway method / event |
|---|---|---|
| Chat streaming | `streamingAssistant.tsx` + `messageLine.tsx` | `prompt.submit` → `message.delta` / `message.complete` |
| Tool activity | `thinking.tsx` | `tool.start` / `tool.generating` / `tool.complete` |
| Approvals | `prompts.tsx` | gateway: `approval.request` event → `approval.respond`; standalone: server→client request `approval` |
| Clarify / sudo / secret | `prompts.tsx`, `maskedPrompt.tsx` | server→client requests `clarify` / `sudo` / `secret` (`server_requests.py`) |
| Session picker | `activeSessionSwitcher.tsx` | `session.list` / `session.resume` |
| Slash commands | `app/createSlashHandler.ts` | `slash.exec`, then `command.dispatch` (§ Slash command flow) |
| Completions | `useCompletion` hook | `complete.slash`, `complete.path` (under a non-local `terminal.backend`, `complete.path` lists the directory through the session's terminal backend — never the gateway host, whose same-named tree would look right and be wrong) |
| Theming | `theme.ts` + `branding.tsx` | `gateway.ready` carries skin data |
| Connection operations (desktop card) | desktop `store/connection-request.ts` | `connection.request` → `connection.update`* → `connection.respond {op_id}`; `connectors.operation.status`. The op lives in `tools/connectors/live.py`; the card never parks the tool thread (`methods_connectors.py`). |

## Shared subagent snapshots

Two implementations share this wire: `methods_subagents.py` (standalone backend) and
`gateway/session_ancillary.py` (the gateway); change both.
`subagent.list({session_id})` returns `{subagents, delegations, outcomes}` for the calling
transport's live session. The roster is read-only and follows the CONVERSATION: exact-owner
records plus children whose durable lineage (`owner_agent_session_id` → compression tip, the
same spine as in-process `delegate_task(action="list")`) is the session's agent, because a
Desktop reconnect / resume remints the UI session id and compression rotates the key while the
children keep running. Control (`steer` / `interrupt` / `tail`) stays pinned to the
exact session record and transport. Child authority is resolved at RPC time against the owning session's
LIVE transport slot, so every authenticated reattach path (prompt.submit, queued drain,
resume, activate, viewer failover) carries it with no registry bookkeeping — never add a
per-record transport sync at an attach site; foreign or retired generations remain uncontrollable. `last_tool` is the last started tool, not an in-flight
indicator. `delegations` (recently failed background
tasks, with their error) and `outcomes` (one status per finished task) come from the durable store.
Dispatch context, result text, callbacks and routing keys are never sent. Clients hydrate from this snapshot
on their existing poll and avoid updates when unchanged.

`subagent.tail({session_id, subagent_id})` returns
`{subagent_id, available, text, truncated}`: the last 16 KiB of the live child's
existing transcript. Poll only the selected detail. Missing/finished/foreign
children return an unavailable empty snapshot; no client-supplied path is opened.
This is live-only, not persisted completion history. Invalid session/transport
returns error 4001. The child's stored rows (live or finished, polled from a cursor)
are the canonical owner's `session.transcript` with `subagent_id`; list rows name the
child's `child_session_id` on both transports. `subagent.steer({session_id, subagent_id, text})` remains the
shared control: `status: queued` acknowledges acceptance, not delivery; final
boundary races are reported by the existing runtime as `missed_steer`.
`subagent.interrupt({session_id, subagent_id})` requires the same exact live
session/transport/generation ownership, including for subtree members. Missing
RPC session authority is rejected; direct in-process `interrupt_subagent(id)`
retains its legacy unscoped contract.

## Slash command flow

1. Built-in client commands (`/help`, `/quit`, `/clear`, `/resume`, `/copy`, `/paste`, ...) are
   handled locally (`ui-tui/src/app/slash/`, `createSlashHandler.ts`).
2. Everything else → `slash.exec`, which the gateway answers in-process (next section) and a
   standalone backend in its `_SlashWorker` subprocess → `command.dispatch` fallback, resolved into a skill / alias / exec directive
   (a skill command resolves to `{type: "skill", message}` and is submitted as a normal prompt).

`commands.catalog` (empty-query list) includes built-ins, user `quick_commands`, plugin commands,
and skill-derived commands. `complete.slash` uses the existing CLI completer (registry, plugins,
skills/bundles, argument completions); quick commands remain catalog-only. Shared data builders
live in `tui_gateway/command_discovery.py`, without importing the legacy server. Definitions
come from `hermes_cli/commands.py` (`hermes_cli/AGENTS.md`).

The canonical gateway exposes the same two discovery RPCs through `gateway/session_discovery.py`.
It requires authenticated `session:read` capability and the authority's exact profile before any
discovery. An optional `profile` reaches a served sibling only on a host-scoped grant (Desktop's
shared socket); any other foreign selector returns `profile_mismatch`. Discovery runs off-loop in the authority's profile scope, without creating a
legacy session or execution runtime. Catalog warnings, categories, aliases, desktop metadata,
skill usage/origin, and completion replacement offsets retain their legacy shapes. Discovery is
not an assertion that every listed slash execution command is implemented by the canonical RPCs.

## Canonical local slash execution

`gateway/session_commands.py` adapts both `slash.exec({session_id, command})` and
`command.dispatch({session_id, name, arg})` without loading the legacy server or
slash worker. Only
server-registered local sources belonging to the authenticated actor may dispatch;
caller-supplied source, routing, credentials, or platform fields are rejected.

`command_verdict` over that file's tables decides what a registry command may do: reads need
`session:read`, `/approve` and `/deny` `session:approve`, the rest `session:control`; a command in no
table is refused. After changing one run `scripts/dump_slash_exec_verdicts.py`. Registry aliases are
accepted; busy policies apply, except that `/toolsets`, `/platforms` and `/cron` run mid-turn.
`_refuse_unsupported` also refuses cron writes on a connection subscribed to the session. Results are
`{type: "exec", output}`, plus `markdown: true` when `output` is a messaging handler's chat Markdown, or
`{type: "send", message}` for a turn the client submits.

Profile skills and configured quick-command aliases to these commands/skills are
supported. Skill resolution requires `session:submit` and returns the existing
`{type: "skill", name, message, display}` directive. Desktop and Ink already submit
that message through `prompt.submit`, retaining their own durable input identity.
Resolution itself does not start a turn or change the cached system prompt; the
normal durable admission path owns FIFO, retries, approvals, and execution.

`type: exec` quick commands and plugin slash commands require `session:control` and
run through the messaging gateway's own dispatch (`gateway/run_inbound_hooks.py`: slash
access policy, 30 s sanitized-env exec with redacted output, plugin session env).
Anything else, including invoking a skill bundle and lifecycle commands, returns
`unsupported_command` (`REFUSAL_HINTS` adds what to use instead). Catalog presence alone does not imply execution support: each registry command's catalog
meta carries `slash_exec` (this owner's `command_verdict` for the bare command), and Ink offers a
registry command in completion and `/help` only when it handles it itself or `slash_exec` is true
(`ui-tui/src/app/slashOffer.ts`). No legacy
fallback is installed on the canonical transport.

## Canonical native projections

`gateway/session_config.py` exposes profile-authorized `config.get` presentation
reads and `model.options` through the shared provider inventory. `full` contains
display, approval and paste preferences plus voice record/submit settings, not
provider/MCP/plugin credentials. Session reasoning/model selection comes from the
retained agent or frozen launch policy. `mtime.mcp_rev` is pinned to that policy;
cosmetic edits do not request a cache-breaking live MCP reload. Busy overrides
remain session-scoped; composer model changes use `session.mutate`, never global
`config.set`. Discovery can refresh provider metadata, but never starts inference.

## Legacy session boundaries

Agent construction and same-ID resume do not emit `on_session_reset`. Legacy UI `/new`
first creates the replacement, then calls `session.close` on the predecessor with
`reset_to_session_id` set to the replacement's live runtime ID. The close owner validates
the same client/profile, finalizes the predecessor, then emits exactly one reset with both
actual stored IDs. Plain create/close and keep-current opens have no reset semantics.
On the gateway the same field goes on `session.detach`, with an `end_reason`.

## Dev commands

```bash
cd ui-tui
pnpm install       # first time
pnpm run dev       # watch mode (rebuilds hermes-ink + tsx --watch)
pnpm start         # production
pnpm run build     # full build
pnpm run typecheck
pnpm run lint      # oxlint
pnpm run fmt       # oxfmt
pnpm test          # vitest
```

From the repository root, `just tui` runs the same watch mode.

New TUI copy: the English key in `ui-tui/src/i18n/`, its translation in every `locales/<lang>.tui.yaml`,
then `pnpm run i18n:keys` (writes `locales/_keys.tui.json`).

Python tests: `tests/tui_gateway/` via `scripts/run_tests.sh`. TS tests: vitest in `ui-tui`. A
Python test that asserts about `package.json` / `.ts` sources will not run on a JS-only PR — keep
JS-side assertions in vitest (root testing rules). Root TypeScript style rules apply.
