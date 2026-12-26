# gateway/ — messaging gateway, adapters, delivery

Applies on top of the root `AGENTS.md`. Long-form: `apps/docs/content/en/developer-guide/gateway-internals.md`.
New platform adapter: follow `gateway/platforms/ADDING_A_PLATFORM.md` step by step.

## Shape

`gateway/run.py` is the facade; phases live in the existing `run_*.py`, sessions in `session*.py`, slash
handlers in `slash_commands_*.py` mixins, authorization in `authz_mixin.py`. Chat adapters live in
`plugins/platforms/<name>/` over `platforms/base.py`; `platforms/` keeps the base and the HTTP ingress.
Gateway config readers get `config.yaml` plus the managed overlay WITHOUT `DEFAULT_CONFIG`
(`run.py::_load_gateway_config`), so each supplies its own fallback (`hermes_cli/AGENTS.md`). A
platform's base toolset is `default_toolset` in `hermes_cli/platforms.py` (`hermes-telegram`).

Slash commands: `_command_handler_table` finds handlers by name for commands listed in `_IDLE_COMMANDS`
or `_PLAIN_COMMANDS` (`run_busy.py`); no `if canonical == ...` chains. Adding one: `hermes_cli/AGENTS.md`.

## The gateway has TWO message guards — both must bypass approval/control commands

While an agent runs, an inbound message passes two guards: (1) the **base adapter**
(`platforms/base.py::_handle_message_while_active`) dispatches any recognised slash command inline and
hands other input to the session authority's durable FIFO (`_pending_messages` only without an
authority); (2) the **runner** (`run_busy.py::_dispatch_busy_slash_command`) routes the command by
`CommandDef.busy_policy` / `busy_handler`. The default policy is `reject`: a command that must work
mid-run (approval prompts) sets `busy_policy="dispatch"` AND is in `_PLAIN_COMMANDS` or has a
`_busy_<key>_command`. Dispatch it inline, never via `_process_message_background()`, which races
session lifecycle.

- **Relay and webhook input never reaches `_handle_message`.** It commits through
  `platforms/webhook_ingress.py::admit_producer`, so typed-answer or busy-mode behaviour added to
  `_handle_message` that relay chats need also goes in `session_ingress_live_turn.py`.
- **Durable admission checks the event itself.** Adapters keep private notes off `event.metadata`: an
  unlisted key refuses the whole message (`session_envelope.py::_native_metadata`). Code that rebuilds
  an event before admission calls `session_ingress_context.carry_callback(old, new)`.

## Streaming delivery contract (stream-is-the-message adapters)

Where the stream IS the final message (relayed Slack, decided per chat by
`RelayAdapter.stream_is_message_for_chat`), a turn keeps ONE cumulative native stream. Breaking any of
these four invariants re-creates a duplicate or frozen stream:

1. **Draft frames are prefix-stable.** Frame N must be a string prefix of frame N+1. Never mutate
   drafts per tick — no fence-closing (`ensure_closed_code_fences`), cursor suffix, segment-state
   resets at tool boundaries, or mrkdwn conversion. A non-prefix frame forces a whole-snapshot
   re-append ("stacked copies"). The finalize path may still transform the real final.
2. **The consumer declares the final; the adapter never guesses.** `finish(final_text)` carries the
   completed `final_response` (verifier footer, completion explainer included). New post-stream
   augmentation MUST ride this payload — mutating `final_response` after the seal re-opens the
   `delivered_final_matches` mismatch → corrective duplicate send.
3. **Interim sends carry `metadata["_interim_send"] = True`.** Any consumer-side `adapter.send()`
   that is not the turn-final (commentary, segment-tail flushes) must set it or seal-interception
   seals the live stream with interim text. Seal-interception exists at BOTH egress doors (`send()`
   and `send_for_platform()`); a new egress door needs the same two checks.
4. **Reconcile by edit, never by plain send.** A lane delivering a final beside a sealed stream
   (queued follow-ups, media-accompanied finals) first tries `edit_message` on the consumer's
   `message_id`; plain `send()` only when no editable message exists. A sealed native stream is a
   regular message — `chat.update` works.

Contract tests: `tests/gateway/test_stream_final_contract.py`. Slack: `chat.*Stream` speaks STANDARD
markdown, not mrkdwn; `stopStream.markdown_text` APPENDS; `startStream`/`stopStream` are Tier 2
(~20/min). Ask the consumer's `_stream_is_message()`, never the raw attribute.

## No user content in INFO+ logs

Logs reach `hermes debug share` uploads: never log bodies, subjects, display names, addresses or
phones at INFO+. Log `len(text)`, an id, `hash_for_log(chat_id)` or `redact_phone(...)`; the raw
value goes to DEBUG (HX017).

## Background process notifications

`terminal(background=true, notify_on_complete=true)` arms a watcher on the gateway loop
(`run_notifications.py::arm_process_watcher`) that wakes the session on completion; verbosity is
`display.background_process_notifications`. A notice is delivered only on an admission receipt
(`session_automation.admit_process_notice`, or `wake.admit_internal_event` without an authority); a
handler returning None is not one. A refusal refunds every claimed batch sibling unless it is proven
permanent (`WakeNotAccepted.permanent`). Long form: `gateway-internals.md` § Background process notifications.

Local CLI/TUI/Desktop sessions admit completion and watch events into the same durable FIFO as human
input; observers never own or consume those turns. With no viewer a result may be stored as a note
instead of a turn (`session_completion_notes.py`). After an owner restart, a lost automation turn or
chat message settles as interrupted; a lost Desktop, TUI or API prompt stays unknown and pauses its
followers (`session_unattended_unknown.py`).

## `/login` (off-turn, paired DM only)

`GatewayLoginCommandsMixin` refuses outside a real paired DM (ntfy, raft and a2a report `dm` for
broadcast surfaces) and binds the WHOLE install's `providers.nous`, so shared gateways must set
`allow_admin_from`. It drains `anon_auth.run_sign_in` on its private single-worker `_login_executor`
(never the shared pool), allows one attempt per process, and on completion evicts agents still on
`nous/welcome` instead of writing a model override. Long form: `gateway-internals.md` § `/login`.

## Gateway lifecycle

**Warm pool: a live claim must match an owned cold boot without a restart.** Keep owner-dependent
services dormant while unclaimed. Share their startup with `gateway/pool_claim/apply.py`: claim
reruns neither gateway startup nor the HTTP lifespan. Extend the shared assertions in
`tests/gateway/test_pool_claim_lifecycle.py` for cold boot, live claim and restart.

**Desktop:** a local Desktop attaches to the host gateway through `hermes gateway ensure` and never owns
it. `/api/gateway/*` start, stop and restart spawn detached (`_spawn_hermes_action`). Never re-parent the
gateway under the app or widen the Windows tree-kill (`forceKillProcessTree`: one owned PID); updates
stop gateways through the `pause-for-update` control verb. `status.py` stamps
`code_sha`/`code_version` in `gateway_state.json` for fleet verification.

## Profile scope (adapters, turns, and everything between turns)

- **One identity per inbound event, canonicalized FIRST.** `gateway/session_identity.py::resolve_identity`
  answers "which bot received it / who may admit it / where does it run" ONCE per event and pins a
  frozen `RoutingIdentity` on the source. Every
  ingress path calls the canonicalize seam before it derives a key: the adapter side
  (`platforms/base.py::_canonicalize`) and the runner side (`run_adapters.py::_canonicalize`). No key
  derivation before it; an unresolved identity under multiplexing (route to an unserved profile) is dropped
  with one WARNING at the first seam it reaches, never keyed into `agent:main`
  (`parked_route_refusal.drop_rejected_route`; a route to a *parked* profile also tells the sender
  in-channel to resend, since a direct bot's update is already confirmed and never redelivered; a
  relay frame is ACKed and refused alike (`ParkedProfileRefusal`: a withheld one stalls the
  ack-gated drain); a
  dispatch its transport has not acknowledged yet, e.g. Google Chat HTTP events, runs in
  `retryable_ingress()` and answers `ParkedRouteRefused` (503) instead, releasing its dedup claim).
  `_authorization_home_for_source`, `_resolve_profile_home_for_source`, `_session_key_profile` and
  `_resolve_profile_for_key` read the identity first and fall back only for sources nothing resolved
  (restored rows, hand-built sources). Never derive a second answer
  next to the identity; extend the object. `transport_profile` ≠ `runtime_profile` is normal
  (shared bot → routed satellite). A source copy goes through `session_identity.replace_source`
  so the identity travels with it.
- **Intake vs delivery adapter.** `authz_mixin.py::_intake_adapter_for(source)` is the bot that
  RECEIVED the event (live transport ref → relay socket → identity's `transport_profile`); it gates
  intake policy (ignored channels, relay fronting, re-dispatch of a still-live event) and fails
  closed to `None` for a source with no live provenance. `_delivery_adapter_for(source)` is the bot
  that ANSWERS — the receiving bot whenever known, else the unique owner of `(platform,
  runtime_profile)` via `_adapters_for_profile`. Never read `self.adapters[platform]` for a source;
  never add a third resolver. With no source (a home channel) use `delivery.resolve_delivery_transport`,
  or a relay-fronted platform looks unconnected. The matrix (`tests/gateway/test_multiplex_transport_matrix.py`):

  | Topology | runtime | intake | delivery |
  |---|---|---|---|
  | per-credential bot, no route | owner | owner adapter | owner adapter |
  | shared credential → satellite (`profile_routes`) | routed | receiving adapter | receiving adapter (`_is_shared_bot_satellite` after restart) |
  | shared bot → profile that owns its own bot | routed | receiving adapter | receiving adapter (conversation continuity) |
  | secondary-owned bot → `default` (`bot_profile`) | default (`agent:main`) | receiving adapter | receiving adapter |
  | restored / hand-built, no live provenance | stored `source.profile` | **`None`** | unique owner of `(platform, runtime)`, else that map's Relay when it `fronts_platform` (`_fronting_relay`, the `resolve_delivery_transport` rule); a disconnected secondary → `None`, never the default bot |
- **Identity survives the process.** `SessionEntry.transport_profile` (routing index +
  `sessions.transport_profile`, nullable, reconciled by `SCHEMA_SQL`) persists the receiving bot
  next to the key namespace; the namespace says where a lane RUNS, the column says which bot may
  DELIVER to it. Anything reviving a session from durable state (auto-resume, heartbeat restore,
  plugin injection, background-process events) reads `entry.origin` through
  `authz_mixin.py::_restored_source`, which re-pins a `RoutingIdentity(transport=None)` via
  `session_identity.restore_identity`; `_delivery_adapter_for` then delivers through that bot's
  adapter or nothing (never the default bot by heuristic). Restored relay lanes use `_fronting_relay`;
  revival paths warm egress with `delivery.prime_revived_egress`. Rows without the column
  keep the `_is_shared_bot_satellite` fallback. Deferred callbacks capture the identity/home at
  command time (`/model` picker); `_run_in_executor_with_context` carries the scope over thread
  hops. Relay: `_with_scope` echoes the routed `profile` on every outbound frame and `follow_up`
  derives it from the key namespace so the connector stamps it on the next `passthrough_forward`.
  A path with an identity reads `identity.runtime_profile`, not ambient `get_active_profile_name()`;
  boot-only ambient reads are marked `# launch profile, pre-identity`.
- **Token locks.** An adapter that connects with a unique credential (bot token, API key) calls the
  base `_acquire_platform_lock(scope, identity, desc)` in `connect()` and `_release_platform_lock()` in
  `disconnect()`, so two profiles cannot share one. Canonical: `plugins/platforms/irc/adapter.py`.
- **Multiplex profile-scoped env reads MUST fail closed — never borrow from `os.environ`**
  (`agent/secret_scope.py`). Under `gateway.multiplex_profiles`, `os.environ` holds
  the DEFAULT profile's values; a secondary profile's `.env` exists only in its secret scope,
  bound per profile *activity* by `_profile_runtime_scope`. All profile-level env config — credentials
  (`app_secret`, tokens) AND authorization (`FEISHU_ALLOWED_USERS`, `{PLATFORM}_ALLOW_ALL_USERS`,
  `GATEWAY_ALLOW_ALL_USERS`, `group_policy`, `allow_bots`) — is read scope-aware: adapters via
  `gateway.platforms._shared.get_scoped_secret` (the ONE implementation; adapters import it as
  `_get_scoped_secret`; `extra_or_secret` / `seed_extra_from_env` / `env_is_connected` build on it),
  gateway authz via `_shared.platform_gate_env` (imported by `authz_mixin.py` as `_auth_env`). Scope installed +
  multiplex active → a scoped miss returns the **default**, NEVER `os.environ` (a leaked allowlist
  skips the allow-all check and silently rejects every secondary-profile sender, #86905). The
  unscoped default-profile path (`UnscopedSecretError`) and single-profile deployments keep the
  `os.environ` read — there it IS the profile's own value. Never re-implement the reader in an
  adapter; import the shared one. Add a plugin with `_env_enablement`
  to `_ENV_ENABLEMENT_PLUGINS` in `tests/gateway/test_shared_platform_boilerplate.py`.
- **Scope is bound per profile activity, not per turn.** `run.py::_profile_runtime_scope(home)`
  (one `Scope`: `agent/runtime_scope.py`, HX016) wraps a routed turn (`run_turn.py::_profile_scope_for_source`); the same binding wraps every path
  that touches a session's home, secrets or terminal scope with no turn on the stack: release and
  eviction (`run_agent_cache.py::_run_release_in_profile_scope` — TTL, LRU and memory-pressure
  eviction all route through it so `on_session_end`/memory flush hit the OWNING profile's provider),
  shutdown (`run_shutdown_session_end.py::_finalize_session_off_loop`), post-turn media delivery
  (`platforms/base.py::_media_delivery_scope`), deferred callbacks (pickers, reactions — capture the
  routed home at command time, re-enter the scope in the callback), notifiers and outbound webhooks.
  Resolve the owning home from the session record (`profile_home`, `agent:<profile>:` key), never
  from `os.environ`, which holds the launch profile. Release a popped agent through
  `_spawn_release_thread`, never while holding `_agent_cache_lock`: teardown blocks on sockets.
- **`api_server` rebuilds the agent per request but not the memory provider.** The adapter bypasses
  `TurnRunner` and the agent cache, so
  `platforms/api_server_memory_sessions.py` parks each session's initialised `MemoryManager` between
  requests (exclusive check-out in `_create_agent`, check-in in the turn's `finally`, keyed by profile
  home + `agent.session_id`; idle/LRU eviction shuts down under the owning home) and
  `AIAgent(memory_manager=...)` adopts it without a second provider init.
- **`multiplex_profiles: false` is not "no scope ever".** A native hosted room serving a second
  profile flips the process-wide guard (`tui_gateway/launch_profile_policy.py::
  activate_multi_profile_hosting`) inside the gateway process, after the adapters were wired; every
  standalone entry point (`run_turn.py::_profile_scope_for_source`, the primary adapter's message /
  busy / platform-event handlers via `run_adapters.py::_standalone_scoped`) then binds the launch
  profile's OWN scope through `run_turn.py::_standalone_launch_scope` — `.env` over the env frozen at
  activation, never a `.env`-only rebuild (systemd / `op run` keys have no file) and never live
  `os.environ`. Gate a new standalone path on that helper, not on the config flag (#112878).
- **Hooks and observers register per served profile.** `agent.shell_hooks.register_from_config`
  and lifecycle observers are prepared under each profile's scope at startup
  and on profile add/remove; idempotence keys include the profile, and `hooks/` paths resolve at call
  time (a module constant freezes to the first importer). Only
  `shell_hooks.sync_from_config` unregisters shell hooks: on local session create/resume
  (`session_policy.refresh_profile_hooks`) and when a served home's config or hook allowlist changes.
- **Adapter YAML never reaches `os.environ` under multiplex.** `platforms/_shared.py::
  apply_yaml_bridge` seeds `PlatformConfig.extra` and skips the environ write under a secondary
  profile's scope; gate/allowlist reads go through `platform_gate_env`. A `if not os.getenv(X):
  os.environ[X] = …` bridge is first-profile-wins across the process — test two profiles with
  conflicting flags before touching precedence.
- **Unserved is reported, never silent.** Shared-ingress platforms (Relay) run on the default
  profile only; a secondary enabling one the default does not run is logged once with the remedy
  and stamped into runtime
  status (`run_adapters.py::_note_unserved_secondary_platform`). The WhatsApp bridge is per profile:
  a paired secondary gets its own adapter and port (`plugins/platforms/whatsapp/bridge_ownership.py`),
  an unpaired one is reported as `whatsapp_unpaired`, and a secondary never adopts or signals a
  bridge its own pidfile (pid + start time + port) does not identify. `needs_attention` is
  set and cleared at the single writer (`_update_platform_runtime_status`) on the connect path.
- **One launch-home identity.** "Does this task serve a routed profile?" compares the override
  with `hermes_constants.get_routing_process_hermes_home()`
  (`agent/secret_scope.py::serves_routed_profile`), never with `os.environ["HERMES_HOME"]` read
  live: an embedding host that mirrors the served profile into the env var per turn (Hermes
  WebUI) pins its own home with `pin_process_hermes_home()`, and without a pin the resolver is
  `get_process_hermes_home()` unchanged. Do not add another routing decision that compares
  against `get_process_hermes_home()` directly; that resolver is for process-level assets.

## Tests

`tests/gateway/`. Adapter tests exercise the real delivery path with a fake transport; never
assert on hardcoded platform lists or command counts (root: no change-detectors). Session-key and
guard behaviour are invariants worth a test; platform API quirks belong in connector comments +
tests, not in prose.
