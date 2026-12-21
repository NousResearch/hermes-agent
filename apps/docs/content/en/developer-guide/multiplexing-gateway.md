---
title: "Multiplexing Gateway Internals"
description: "Design of the one-gateway-for-all-agents mode: scope composition, secret scope, inbound routing, persistence"
---

# Multiplexing Gateway

One gateway process can serve every agent in the install. The mode is on by
default (`gateway.multiplex_profiles`, default `true`), and everything it
changes reverts the moment the flag is off. An *unset* flag is settled at boot
by `hermes_cli/gateway_multiplex_mode.py::resolve_multiplex_mode`, which runs
the `hermes gateway migrate` preflight and keeps the gateway standalone when a
secondary still runs its own gateway, a blocker exists, or the host cannot be
migrated (see "The mode flag"). This document is the design rationale
referenced from `agent/secret_scope.py` ("Workstream A"): what is isolated per
agent, the mechanism that isolates it, and what deliberately stays
process-global.

## Overview

Without multiplexing, one gateway process serves exactly one agent — its
`.env`, sessions, skills, and platform adapters — and multi-agent installs
run one process per agent. Multiplexing collapses that into a single
process: the default agent plus every served named agent get their own
adapters, secrets, sessions, and cron ticks, while sharing one event loop, one
HTTP listener, one process lock, and one status surface.

The design constraint that shapes everything below: **agent A's turns must
never observe agent B's state**. Secrets, homes, sessions, and adapter lanes
are isolated per agent; anything that cannot yet be isolated fails closed or
is documented as a known limitation at the end of this document.

## The mode flag

- Config: `gateway.multiplex_profiles` (also accepted at top level). Parsed in
  `gateway/config.py` with precedence env > config > unset. `GatewayConfig`
  keeps an unset flag as `None` (readers test truthiness, so it reads as off);
  `load_gateway_config_for_runner` then calls `resolve_multiplex_mode`, which
  writes the boot verdict — `True` on a quiet multi-agent default install,
  `False` with a logged reason otherwise. Explicit values pass through
  verbatim; a config injected into `GatewayRunner(config=...)` is not resolved.
- Other processes read the LIVE gateway's `served_profiles` record first and
  the explicit flag second (`gateway_multiplex_mode.default_gateway_multiplexes`
  / `explicit_multiplex_flag`), never the merged default: `named_profile_served_
  by_running_multiplexer`, the enroll warning, the dashboard's listener guard,
  the cron-fire port resolver, container boot, and the migration plan
  (`_read_multiplex_flag`, so an unset default reads as "not yet multiplexed"
  and the fold proceeds).
- Env override: `GATEWAY_MULTIPLEX_PROFILES` accepts explicit truthy/falsy
  tokens only; a blank or unrecognized value returns "no override" so an empty
  deployment secret cannot shadow a config opt-in.
- At startup, `GatewayRunner.__init__` calls
  `agent.secret_scope.set_multiplex_active(...)` once. `_MULTIPLEX_ACTIVE` is
  a plain module global, not a contextvar: it describes the deployment mode,
  not a per-task value. Its only job is to arm the fail-closed behavior in
  `get_secret()`.
- The dashboard / remote-Desktop backend (`hermes serve`) has no such flag, so
  `hermes_cli/web_server.py::start_server` calls
  `tui_gateway.launch_profile_policy.activate_multi_profile_hosting_eagerly()`
  as its LAST boot step: the host arms the guard when the machine has more than
  one servable agent home, instead of waiting for the first
  `?profile=<other>` request. Activation is one-way, and anything the backend
  had already done by then (idle-reaper transcript flushes, hosted rooms, cron)
  was never re-scoped. It runs last because activation also freezes
  `os.environ` as the launch agent's credentials, and that snapshot is the
  only source for launch keys with no `.env` to rebuild from (systemd
  `Environment=`, `op run`, Compose) — a key injected or rotated after the
  freeze is invisible for the process lifetime. A genuinely single-agent
  host never activates; `gateway.multiplex_profiles: false` is retired and
  deliberately NOT consulted here (honouring it would serve a second agent
  with the launch agent's credentials); an unreadable `profiles/` directory
  fails closed (it activates) and logs a WARNING.
- With the guard armed the **launch agent is a tenant too**: a body with no
  routed agent binds `launch_profile_scope_if_multiplexed()` rather than
  running unscoped on ambient `os.environ`. Note the precedence inside that
  scope: the launch home's **`.env` wins over the frozen env**, so activation is
  not purely stricter for the launch tenant — for a key set in BOTH
  `os.environ` and `<launch home>/.env`, an unscoped read returned the ambient
  value before activation and returns the `.env` value after. Env-only keys are
  unaffected.
- A body whose routed agent name no longer resolves (deleted or renamed
  mid-run) binds **nothing**: its credential reads raise `UnscopedSecretError`
  instead of falling back to the launch agent's. "Whose is this?" with no
  answer is a fail-closed condition, never a borrow.

## Scope composition

Every inbound event composes the same two context-local scopes before any
agent-owned code runs:

```
platform event
   │
   ▼
profile_routes match ──► served-set check ──► SessionSource.profile stamped
   │                                           (gateway/profile_routing.py)
   ▼
_profile_runtime_scope(profile_home)           (gateway/run.py)
   ├── set_hermes_home_override(home)          config / state.db / skills /
   │                                           memory / sessions resolve here
   └── set_secret_scope(profile .env + secret sources)
   │                                           provider keys, platform tokens
   ▼
agent turn (worker thread via copy_context())
   │
   ▼
scope unwound in finally
```

`_profile_runtime_scope` wraps every seam where agent-owned code executes:
secondary adapter startup, connect and reconnect, the primary platform event
handler, inbound preprocessing, `/model` and session-info resolution,
background tasks, and the agent turn itself. Config reloads run under the
default agent's scope so global gateway settings (`#64674`) resolve
consistently.

Both scopes are `contextvars`, so they propagate into executor worker threads
via `copy_context()` and unwind deterministically — nothing is written to
`os.environ`, ever.

### One scope value

The scope, the home override, the secret scope and the terminal policy are one
immutable value, `hermes_scope.ScopeState`, in a single contextvar. The scope is
`hermes_scope.Scope(tenant, agent, actor, owner=, can_administer=)`:

- `actor` is `Principal(id)` (a person) or `System(reason)` (cron, kanban,
  housekeeping).
- `owner` is the agent's one owner: a `Principal` for a personal agent or a
  `Group` for a shared one. Other people may use a personal agent when its owner
  shares it.
- `can_administer` says whether the activity may change the agent itself (keys,
  settings, plugins, cron, deletion). Every turn still updates the agent's memory
  and skills. A hosted scope must name both, from the signed claim; a local scope
  defaults to the local person as owner, administering.
- A `TurnScope` adds `session`, `turn` and `fence`: the `Fence(epoch, generation)`
  the turn's admission was claimed under (`agent.runtime_scope.claim_fence(row)`).

`agent/runtime_scope.py` is the only module that turns a scope into agent
state:

- `bind_profile_scope(home)` binds the scope plus all three pieces as
  one change and removes it on exit. The process's own home keeps its launch
  semantics; any other home is hydrated from that agent's sources and stamped
  as routed. It refuses inside a hosted scope.
- `bind_state(scope, ...)` returns the change's token, for a host that holds it
  across calls (the TUI turn, the managed worker) or deliberately binds less.
- `bind_turn(session_id, turn_id, fence)` marks a turn inside a bound scope.

Inside a hosted scope, a bind must keep the tenant, agent, actor, owner and
administration right; anything else raises `ScopeSwitchRefused`.

A reset removes its own change and replays the later ones, except those made
inside a scope the result no longer has. A reset that is stale, repeated, out of
order or made from a copied context therefore lands on a state that whole binds
produce, never one agent's home beside another's secrets. Leaving a hosted
agent by any reset other than the bind that entered it raises
`ScopeSwitchRefused`.

The legacy setters (`set_hermes_home_override`, `set_secret_scope`,
`set_terminal_scope`, `install_profile_terminal_scope`) keep working. Inside a
bound scope, a call naming another agent moves the whole scope in a local
install and raises `ScopeSwitchRefused` in a hosted one. Clearing one piece of a
bound scope (`set_secret_scope(None)`, `set_terminal_scope(None)`) refuses. A
raw terminal policy (a session's frozen policy) goes through
`bind_terminal_policy(policy, profile_home=...)`, which inside a bound scope
accepts only a policy owned by the bound agent. The code-health rule HX016 blocks new direct calls, including
through relative imports; existing ones migrate when their function is next
edited.

## Workstream A: context-local secret scope

`agent/secret_scope.py` exists because the obvious implementation — union all
agent `.env` files into `os.environ` — leaks agent A's keys into agent
B's turns and into every subprocess spawned with `env=dict(os.environ)`.

- `build_profile_secret_scope(home)` returns the agent's secret mapping, built by
  `hermes_cli/secret_snapshot.py` in `PROFILE_SECRET_PRECEDENCE`, lowest first: the
  `config.yaml` allow-all grant (the process's own agent only), the agent's `.env`, its
  configured secret sources, then the administrator-managed `.env`. Sources and the managed
  layer add no process-global names of their own. The launch agent's `launch_secret_scope` adds its launch env under all of
  them.
- `set_secret_scope(mapping)` installs it for the current task.
- `get_secret(name)` resolves: global allowlist → active scope → fallback.
  The fallback is the load-bearing part:
  - multiplexing **off**: reads `os.environ`, so single-agent gateways and
    every non-gateway caller behave exactly as before;
  - multiplexing **on**, no scope installed: **raises `UnscopedSecretError`**
    rather than silently reading the process environment. An un-migrated call
    site fails loud at that exact line instead of leaking another agent's
    value.
- A small allowlist (`HERMES_HOME`, `HERMES_PROFILE`, proxy settings,
  `API_SERVER_*` listener settings — but deliberately not `API_SERVER_KEY`)
  stays global because those describe the process, not an agent.
- Cloud SDK *default credential chains* are ambient by construction
  (`google.auth.default()`, `DefaultAzureCredential`, `boto3.Session()` with
  no keys): every source they walk — process env, CLI caches, instance
  metadata — is the launch context's identity. Under multiplexing a served
  agent without a complete credential of its own is **refused** by the
  Vertex, Entra ID and Bedrock adapters rather than minting that identity
  against its own `base_url`; standalone runs keep the chain.

Because the per-turn `.env` reload is a no-op under multiplexing, rotated
credentials are picked up through the agent scope on the next turn — never
via `os.environ`. This holds at the loader boundary, not just the gateway's
reload helper: `hermes_cli.env_loader.load_hermes_dotenv` skips the
process-global load whenever multiplexing is active *and* an agent-home
override is installed (import-time and cron callers hit it mid-turn), while
still hydrating the agent's external secret sources into its private
snapshot (`#77562`). The unscoped startup load is unchanged.

The same scope-authoritative rule covers the other `os.environ` seams a
routed turn can reach: `${VAR}` / `${env:VAR}` references in an agent's
`config.yaml` resolve through `get_secret` when a scope is installed
(`#84079`), and `.env` writes made under a scope (`save_env_value`, e.g. a
`/pair` grant mirror) update the installed scope mapping instead of the
process environment (`#88441`).

## The HERMES_HOME override

`hermes_constants.py` holds a context-local override consulted by
`get_hermes_home()` before the `HERMES_HOME` env var. Everything that resolves
paths through it — config, `state.db`, skills, memory, SOUL, sessions, kanban,
goals, plugin discovery, MCP startup — follows the active agent
automatically. `get_process_hermes_home()` exists for the few machine-level
assets that must not follow the override. `hermes_home_key()` gives
per-home registries a stable scope key. A one-shot warning (`#18594`) fires if
agent-scoped code runs without the override where one is expected.

## Inbound routing

`gateway.profile_routes` maps `(platform, user_id, guild_id, chat_id, thread_id)` to a
agent; matching is conjunctive, most-specific-first, with parent-chain chat
matching for threads. Routing only runs when multiplexing is active, and a
matched route whose target is outside the served set is rejected (the event is
dropped, not misdelivered). Full schema and matching rules:
[Routing shared-bot chats to agents](../user-guide/multi-profile-gateways.md#routing-shared-bot-chats-to-profiles-profile_routes).

## Serving selected agents [#serving-selected-profiles]

`profiles_to_serve(multiplex, profile_allowlist)` in `hermes_cli/profiles.py`
is the single chokepoint for which agents a multiplexer serves: default plus
every valid agent directory, optionally filtered by allowlist. A malformed
allowlist fails safe to default-only. The served set gates adapter startup,
cron ticking (`#69377`), `/p/<profile>/` HTTP admission, route eligibility,
and the runtime status surface. An excluded agent stays installed and can
still run its own standalone gateway.

## Per-agent persistence [#per-profile-persistence]

`SessionStore` binds no database handle at construction (`#88532`). Session
DB handles are resolved at call time through the active HERMES_HOME override —
one cached handle per resolved `profiles/<name>/state.db` — so sessions land
in the owning agent's store even when the store object itself is shared.
Pairing stores are constructed per served agent.

## Per-bot session lanes

Session keys are namespaced by agent (`agent:main` for default,
`agent:<name>` for named agents). Every inbound event carries ONE frozen
`RoutingIdentity` (`gateway/session_identity.py`), resolved by
`resolve_identity()` at the runner's ingress handlers and pinned on the source
as a wire-invisible attribute: `transport_profile` (the bot that received it —
credential, allowlist, `authorization_home`), `runtime_profile` (the routed
agent that executes — `runtime_home`, key `namespace`, `store_path`) and a
weak `transport` ref to the receiving adapter. `"default"` is spelled out;
`None` never means default. Under multiplexing a route to an unserved agent
raises `IdentityUnresolved` and the event is dropped.

Adapters also carry `_owner_profile` (installed at adapter configuration time,
before any inbound event). Every ingress path canonicalizes the identity FIRST
— `BasePlatformAdapter._canonicalize` runs at `handle_message`, text/photo/album
batching, the busy path and every adapter-derived session key; the runner's
per-agent and default handlers, the auth-check callback and the shared
`_handle_message` gate do the same — so no lane is keyed before the receiving
bot is known. Text/media batching, active-session tracking, the busy-session
guard, `/stop` `/new` `/reset` and clarify replies are all keyed per lane, so
two bots sharing a chat do not share a session lane and a control command on one
bot cannot reach the other's run. A route to an unserved agent is dropped with
one WARNING at the first seam it reaches, never keyed into `agent:main`. Copy a
source with `session_identity.replace_source`, not `dataclasses.replace`, or the
copy loses its transport and identity.

## Intake vs delivery: which bot acts on an event

Two runner seams answer the two questions a multiplexed gateway keeps
conflating (`gateway/authz_mixin.py`):

- `_intake_adapter_for(source)` — the bot that **received** the event. Live
  provenance only: the transport ref `build_source` pinned, the process-level
  relay adapter for relay-delivered events, or the adapter currently
  registered for the identity's `transport_profile` after a reconnect. It
  gates intake policy (Slack ignored channels, relay fronting, re-dispatch of
  a queued live event) and returns `None` for a source with no live
  provenance — nothing may re-admit a restored row on a guessed bot.
- `_delivery_adapter_for(source)` — the bot that **answers**: sends, edits,
  typing, progress, pickers, pending-message slots. The receiving bot whenever
  it is known; otherwise the unique owner of `(platform, runtime_profile)` —
  a secondary's own adapter, the primary for a shared-bot satellite, and
  `None` for a secondary whose bot is disconnected (it never borrows the
  default bot).

| Topology | Runtime (`runtime_profile`, key namespace, home) | Intake | Delivery |
| --- | --- | --- | --- |
| Per-credential bot, no route | The bot's own agent | Owner adapter | Owner adapter |
| Shared credential → satellite via `profile_routes` | Routed agent | Receiving (shared) adapter | Receiving adapter; after a restart the satellite still drains through the primary |
| Shared bot → an agent that owns its own bot | Routed agent | Receiving adapter | Receiving adapter — the conversation stays with the bot the user wrote to |
| Secondary-owned bot → `default` (`bot_profile: <secondary>`) | `default` (`agent:main`, default home) | Receiving (secondary) adapter | Receiving adapter |
| Restored / synthetic source, no live provenance | Stored `source.profile` | **None** (fail closed) | Unique owner of `(platform, runtime)`, else the Relay in that agent's map when it fronts the platform, else `None` |

Outside multiplexing there is one adapter per platform, so both seams return
it. `tests/gateway/test_multiplex_transport_matrix.py` asserts every row.

### Restore, relay, callbacks and thread hops

The routing entry persists `transport_profile` next to the key (and the
`sessions.transport_profile` column in `state.db`), so after a restart a
revived lane still knows which bot received it: `_restored_source(entry)`
re-pins a `RoutingIdentity` with no live adapter and `_delivery_adapter_for`
delivers through that bot's adapter or fails closed — a satellite routed
through the default bot keeps answering from the default bot, a lane owned by
a secondary never falls back to the default bot's credential. Entries written
before the column existed carry `null` and keep the shared-bot heuristics.
The relay-delivery marker is never persisted, so a restored lane that arrived
over the relay finds no native adapter for its logical platform; delivery then
falls back to the Relay registered in that agent's map when its transport
advertises the platform (the same rule as `resolve_delivery_transport`). Only
the primary serves the Relay, so a secondary's lane still fails closed.
Auto-resume, heartbeats and plugin injection warm the Relay's per-chat egress
routing from the restored source before dispatch, and a reconnecting Relay
resumes the sessions of every platform it fronts.
Over the relay, every outbound frame's `metadata.profile` (and `follow_up`'s
key namespace) tells the connector which agent to stamp on the next
`passthrough_forward`, so a button press after a routed slash command stays in
the same agent. Deferred callbacks (`/model` picker) capture the routed home
at command time and the gateway's executor hops copy the ContextVar scope.

## Control plane

Desktop plugins reach the gateway only through the ws JSON-RPC door, so
agent enumeration and configuration live in
`tui_gateway/methods_profiles.py`: `profiles.list`, `profiles.create`,
`profiles.describe`, `profiles.configure`, `profiles.set_asset`,
`profiles.get_asset`. Reads and writes run under the target agent's
HERMES_HOME override. Asset writes are atomic, type- and size-capped.

## Failure modes

- Fatal at startup: multiplex config errors (`MultiplexConfigError`), such as
  a secondary agent opening `dm_policy` / `group_policy` to everyone without
  the matching allow-all flag.
- Shared listener, not a second port: a secondary agent's port-binding
  platform (SMS, LINE, Teams, BlueBubbles, …) never binds its own port. The
  default agent owns the one HTTP listener and forwards `/p/<agent>/<path>` to
  it (`gateway/platforms/shared_ingress.py`). If the default agent runs neither
  `api_server` nor `webhook`, that adapter is not started and its status reads
  `multiplex_no_shared_listener`.
- Skipped, not fatal: a single misconfigured secondary adapter is skipped with
  a warning rather than taking down the multiplexer.
- Fail-closed: unscoped `get_secret()` under multiplexing raises; a routed
  event targeting an unserved agent is dropped; an unscoped `/p/` request
  enters the default agent's scope (`#61276`) rather than an undefined one.
- Fail-closed, per agent: a remote MCP server whose `url` / `headers` still
  carry a literal `${VAR}` after rendering under its owner agent's scope does
  not connect (`MCP server 'x': ${VAR} in url/headers is not set in this
  profile's .env or secret source`); the reference is re-rendered under the
  owner's fresh scope at every connect and reconnect, so it heals once that
  agent's `.env` or secret source supplies the value. The launch agent's
  mapping still includes its frozen launch env (systemd `Environment=` /
  `op run` credentials resolve); a secondary resolves from its own files only.
- Per-agent config.yaml settings: a secondary's YAML→env bridge never writes
  the process env; it records what it would have exported for that agent, and
  the agent's scope-aware reads (`get_secret`, `get_scoped_secret`,
  `platform_gate_env`) return it after the agent's own `.env`. Allowlists,
  per-platform `allow_all_users`, `reply_to_mode` and home channels written in
  a secondary's config.yaml therefore apply exactly as they do for the launch
  agent. The top-level `allow_all_users` grant (`GATEWAY_ALLOW_ALL_USERS`)
  stays the launch agent's own; a secondary sets it in its `.env`.
- Scoped platform gates: A2A (`A2A_PORT`) and Buzz enablement are read through
  the agent's own scope / `platforms.<name>` section, so a launch-agent
  env var no longer enables an inbound listener in every secondary.
- Fallback: an external `cron.provider` does not support multiplexing and
  falls back to the built-in ticker with a warning.

## Known limitations

Process-global state that is not yet agent-scoped:

| Surface | State at time of writing |
| --- | --- |
| MCP discovery and tool registration | Process-global; the first agent to start wins the discovery slot. Full per-agent MCP registries are tracked in `#67605`. |
| Terminal / sandbox env (`TERMINAL_*`) | Global by allowlist; tools read it from the process environment. |
| Built-in tool registry | Built-ins are process-global; plugin-registered tools are overlaid per agent via `hermes_home_key()`. |
| Provider/capability registries | Same hybrid overlay pattern (browser, image-gen, TTS, transcription, video-gen, web-search, secret sources). |
| HTTP listener, relay ingress, process lock | One per process, owned by the default/active agent. Per-agent `runtime_status.json` is still written. |

## Non-goals

Multiplexing isolates *agents*; it does not authenticate or authorize *end
users*. An agent is a configuration, not a person: the gateway trusts its
transport and its routing table to decide which agent an event belongs to.
Request-level identity and per-user authorization above the agent layer are
out of scope for this document.

## Related

- [Multi-agent gateways](../user-guide/multi-profile-gateways.md) — user-facing guide, including `profile_routes`
  and the standalone one-gateway-per-agent alternative.
- `agent/secret_scope.py`, `hermes_constants.py`, `gateway/profile_routing.py`,
  `gateway/run.py` (`_profile_runtime_scope`), `hermes_cli/profiles.py`
  (`profiles_to_serve`), `gateway/session.py`, `tui_gateway/methods_profiles.py`.
