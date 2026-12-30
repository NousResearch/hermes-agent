---
sidebar_position: 7
title: "Gateway Internals"
description: "How the messaging gateway boots, authorizes users, routes sessions, and delivers messages"
---

# Gateway Internals

The messaging gateway is the long-running process that connects Hermes to 20+ external messaging platforms through a unified architecture.

## Canonical group metadata and agent discovery [#canonical-group-metadata-and-profile-discovery]

The authenticated canonical WebSocket exposes `groups.capabilities`, `groups.list`,
`groups.state`, and `groups.log` with `session:read`; `groups.create`,
`groups.rename`, and `groups.disband` require `session:control`. These reuse the
hosted-room metadata protocol in the owning authority's database. An explicit
`profile` selector must resolve to that authority's home. Disband refuses rooms
with unsettled driver work rather than bypassing Stop.

This is **metadata management, not hosted-room inference**. The existing local
hosted-room driver still uses legacy TUI session handlers; the canonical surface
therefore reports `driver: false` and does not advertise send, retry, approval,
or peer-grant operations. It never imports that driver to execute a group turn.

`profiles.list` requires `session:read` and returns the authenticated agent
first, with its display metadata and avatar presence, then the served siblings and
hosted-room destinations as discovery metadata. `include_sessions` defaults to
true: `canonical_session` resolves the exact `Bot Chat` title, not the most recent
conversation, and `last_session` is the newest visible local conversation (a hidden
row never wins). Both count only local chats the actor owns or reads as an operator:
minted `local-*` chats, and pre-upgrade chats adopted under their durable binding
(they keep their old id). A sibling's row carries the same fields only when this
connection already routes session verbs to it (a host-scoped grant: the Desktop's
shared socket, the dashboard), read from that sibling's own authority with this
connection's subject and capabilities. An agent-bound ticket gets metadata alone,
and so does a sibling that is retiring, listed under a name that routes elsewhere,
or whose store doesn't answer; a sibling still starting is not listed yet. Rows are
reused while an agent's store has not moved. Discovery does not create, restore,
or unarchive sessions, open a database handle of its own or reopen one an unserve
closed, or run inference.

## Canonical ancillary reads

Desktop and Ink use authenticated `session.control.read`, `process.list`,
`subagent.list`, and `subagent.tail` with `session_id`. They require
`session:read` and the owning agent/session identity. These polls never restore
a cold session: use `session.resume` first. A retired route binding returns
`stale_generation` rather than exposing its replacement conversation.

Control reads project the physical transcript's persisted goal, loop and heartbeat
through the existing frontend field allowlists, without constructing managers or
clearing wait barriers. Revisions hash the visible snapshot; timed wait barriers
can disappear when their deadline passes without changing persisted state.
Process reads use already-owned registry objects and include a bounded output tail;
they do not recover processes, consume notifications or scan retained receipts.
Subagent reads require the current parent's live object ancestry, not merely equal
session IDs; tails are bounded to 16 KiB. Missing or retired children return
`available: false`. These are reads, not child steering or stop controls.

`subagent.list` rows also carry `child_session_id`: the child's own stored session
(`null` until it has one). A child's stored transcript, live or finished, is
`session.transcript` with `subagent_id` (see [Gateway local sessions](./gateway-local-sessions.md)).

Managed-worker policies return `unsupported_projection` for process/subagent reads:
the owner's process-local registry cannot truthfully describe another interpreter.
Control mutations (`session.control`), process mutations and subagent steering are
not enabled by these read projections.

## Kanban cancellation (`kanban.cancel` / `kanban.cancel_all`, B3)

Cancelling is a terminal operator action, not a failure and not a pause: the
card's work is abandoned on purpose, never retried, and the card never
re-opens. `kanban.cancel` cancels one card and its non-terminal descendants
(recursion over `task_links`); `kanban.cancel_all` cancels every non-terminal
card whose `tasks.session_id` is the given origin session (stop-all for that
session). Both verbs require `session:control` and the actor's profile
matching this authority's; a foreign profile answers `profile_mismatch` with
no data. Neither verb is a `RESTART_WAIT_WS_METHODS` read — a mutation is
refused during the restart drain, like any other control write.

Semantics (`hermes_cli/kanban_db.py::cancel_task`):

- `cancelled` is a real terminal status: `tasks.status` holds it,
  `_TERMINAL_STATUSES_SQL` already counts it, and `list_tasks(status="cancelled")`
  (hence `state.read`'s `list_kanban_tasks`) lists cancelled cards. No board
  column is added — cancelled cards are history, like archived ones.
- The transition is a CAS from a non-terminal status only. A card already
  terminal is an idempotent no-op (no event, no error); the caller learns the
  current status from the result. A worker whose result lands after the cancel
  finds `complete_task` refusing it, so the card never re-opens.
- A live worker is signalled before the card is marked, reusing the reclaim
  machinery (`SIGTERM`, short grace, `SIGKILL`, pid + spawn fingerprint must
  agree — a recycled PID is never signalled, an unverified fingerprint is
  never signalled while live). The flip happens first inside the write
  transaction and the kill runs after commit, the `archive_task` order: the
  kill can block for seconds and must not hold the write lock, and the
  terminal status makes the post-release kill safe. The kill is contingent on
  winning the CAS (pid + claim are snapshotted inside the transaction), and
  every write the worker attempts meanwhile (heartbeat, completion) is refused
  by its own status guard. A worker that survives (unverified fingerprint) is
  reported in `workers_survived` and reaped by the terminal-worker sweeper
  once its run closes; its result is still discarded.
- Cancellation is not a failure: `consecutive_failures` is untouched, so it
  never trips the circuit breaker. The workspace is kept (partial work stays
  inspectable) and nothing already persisted is rewritten — a detached result
  recorded before the cancel stays history; only future work stops.
- The actor is recorded in `tasks.cancelled_by` (CLI `--by`, RPC
  `cancelled_by`; default `$HERMES_PROFILE` / `user`), and each transition
  appends a `cancelled` event with the reason, the actor and the prior status.
  A cancelled parent does not release its children for promotion (only
  `done`/`archived` do) — the children are cancelled with it, not promoted.
- No new hook is fired: cancellation is observed through
  `list_kanban_tasks(status="cancelled")`. Stopping the live reply
  (`/stop`, `agent_loop_stopped`) is not cancelling the work — the card and
  its worker keep running until cancelled here.

The `session_id` the stop-all keys on is the column the board already carries:
it is stamped at creation from the originating `HERMES_SESSION_ID` (verified
before stamping) and indexed (`idx_tasks_session_id`). Cards with no session
(`NULL` — CLI/dashboard creations, legacy rows) are never touched by a
stop-all, only by id. `hermes kanban cancel <id>... [--reason ...] [--by ...]`
is the CLI twin of `kanban.cancel`; `hermes kanban cancel --session <id>` is
the twin of `kanban.cancel_all`. A delegated child cannot cancel: `cancel` is
in `_DELEGATED_CHILD_DENIED_ACTIONS`, like `archive`.

## Shared authority pending-input snapshots

`session.resume` returns each pending admission with its original `input_id` and
committed public `text`, alongside the canonical `admission_id`, sequence and status.
This includes native messaging inputs and local-client inputs. Snapshots do not expose
private native routing, source, or authorization envelopes. Submission and receipt
ACKs retain their existing shape. Clients must use `admission_id` for cancellation
and receipt queries rather than assuming it equals the original input ID.
Queue admission, claim, cancellation and settlement also publish `session.info` to
attached viewers. Its `pending` rows use the same projection as resume. Settlement
publishes this state before `message.complete`, retaining the terminal event as the
last event of that turn. Desktop translates both paths into its existing
`pending_submissions` queue store.

A turn that was `started` when its owning gateway died is recovered by the next owner
as `unknown`: Hermes cannot prove which side effects happened, so it neither replays
the input nor lets the queued turns behind it run. `prompt.resolve_unknown`
(`session:control`, params `session_id`, `admission_id`, `execution_generation`)
acknowledges the loss: the row settles as `interrupted`, the session FIFO resumes and
the follower runs exactly once. The generation must be the one stamped on the unknown
row (visible in the resume/`session.info` projection), so a stale or already-resolved
row is refused with `stale_generation`. Desktop shows such a row in the queue panel as
"Turn lost during restart" with a **Discard** button; the gateway CLI exposes it as
`/discard <admission_id>`. The lost input stays in the transcript for the user to resend; the
discard closes it with a Hermes notice (like a failed turn), so it is never merged into the
follower's model request.

A messaging user's own chat message (Telegram, Discord, Slack, WeChat, ...: a native envelope,
not a hosted room dispatch) does not pause its chat. Its lost turn settles `interrupted` through
the same fenced resolution (never re-run, with a transcript notice), the chat is told that the
request was stopped, was not re-run, may have partly run, and that the conversation continues, and the messages
queued behind it run. Startup recovery does this as soon as the chat's adapter is connected, so
nobody has to write first; the drain does the same for a turn fenced while serving, and so does a
redelivery of that same message arriving before recovery (`gateway/session_unattended_unknown.py`).
The settlement uses `resolve_unknown(owner_settle=True)`: exactly one caller wins the transition
(any concurrent one gets `stale_generation`) and only the winner tells the chat, on a tracked task
bounded at 60 s so a slow send never holds up another chat's recovery (a retiring owner gives those
sends 5 s before its adapters go, and logs any it cancels).
Every such lost turn gets that one note, which says it may have partly run and asks the user to
check before resending, even when its reply was already written before the crash: nothing infers
that a lost turn finished. Turns that had settled before the crash keep their ordinary delivery. A redelivery
re-reads the exact admission and generation before it would pause.

A messaging user whose session is still paused this way (a lost Desktop, TUI or API turn on it) is told, through
the adapter's ordinary reply path, that the conversation is paused and how to get it moving
again (`/discard` the lost turn, or `/reset` to start a fresh conversation). Because only the user can lift this pause, a later message is
told again once 15 minutes have passed since the last notice; messages in between are admitted
silently and stay queued. A transient pause (a restart drain, a head blocked behind running
work) lifts on its own and is announced once per episode. The notice clock resets when the FIFO
moves again. Their delivery waiters are released with the pause reason instead of parking the
adapter loop. `/reset` rotates the route to a new session (the lost turn and its followers stay
on the old one); the operator can alternatively resolve the unknown row from Desktop or the CLI.

## Shared authority prompt attachments

`prompt.submit` accepts an optional `attachments: [{path, mime}]` list beside `text`.
The client stages image bytes in the agent image cache (`cache/images/` under the
served `HERMES_HOME`, the same place messaging adapters stage downloads); paths must be
regular files directly in that directory, `mime` must be an image type
(`image/png`, `image/jpeg`, `image/gif`, `image/webp`), at most 10 per submission, each
under `gateway.max_inbound_media_bytes`. The authority copies the bytes into its
immutable `native-inputs` store at admission and stores the sha256-checked reference in
the private payload, so later mutation or cache cleanup of the staging file cannot
change what executes, including after an owner restart. Execution restores them onto
`MessageEvent.media_urls`/`media_types`, and the ordinary image routing
(`agent.image_input_mode`, native `image_url` parts vs. text pre-analysis) applies.
Text-only submissions keep the `{text}` payload and fingerprint. The ACP transport
agent uses this for image, image resource-link and embedded-image prompt blocks;
Ink and Desktop still attach through the legacy `image.attach`/`file.attach` RPCs.

## Hosted gateway ownership

A warm-pool gateway starts its Webapp listener **before it has an owner**.
An authenticated, single-use `POST /api/pool/claim` installs the owner in the
running process. Neither gateway startup nor the HTTP lifespan runs again.

When adding a service that needs the owner's login or configuration, share its
initialisation between cold startup and `gateway/pool_claim/apply.py`. Keep it
dormant until ownership is established. For example, `_start_owner_watchers`
arms idle sleep and status reporting, while `machines.start_discovery` runs on
signed-in boot, claim and interactive sign-in. A slow Portal must not hold up
the claim. An interrupted claim must never make the slot available for reuse.

Extend the shared assertions in `tests/gateway/test_pool_claim_lifecycle.py`
for cold boot, live claim and restart. Observe the service's effect before any
UI action that could trigger it independently. Run that file together with
`tests/gateway/test_pool_claim.py` via `scripts/run_tests.sh`.

## Native admission startup recovery

Ordinary gateway startup recovers accepted native inputs after adapter connection,
route publication, and the startup restore gate. Only never-started queued work is
eligible. Recovery uses the current routing index and connected adapter, rechecks
sender authorization and the retained connector/agent binding, and leaves rows
queued when a route, transport, or authorization is unavailable. Restoring that
configuration permits recovery on a later startup.

An interrupted started admission becomes `unknown` and pauses its session's FIFO;
its followers do not automatically run, except behind a person's chat message or an automation
delivery, which settle `interrupted` and let the followers run (see above). Legacy synthetic restart turns are excluded
from sessions with canonical admission history, so they cannot race the durable
queue or bypass an unknown pause. Completed inputs are not reinferred on restart.
Under `gateway.multiplex_profiles` the bootstrap builds one session authority per
served agent home (the default plus every directory under `profiles/`), each bound
to that home's `state.db` and entered under that agent's runtime scope. Every
admission path (bot message, `/p/<profile>/` API and webhook, cron fire, kanban
dispatch, native CLI/Desktop/ACP attach) resolves its authority from the routed
agent's home, so recovery, FIFO order and exactly-once settlement hold per agent
and a secondary's rows never land in the default's ledger. A served secondary's
clients discover the multiplexer through the default home's descriptor
(`served_profiles`) and attach to its control socket with their own `profile_id`
([Local control socket](#local-control-socket-public-client-contract)).

## Shared authority local slash commands

Authenticated local sessions accept `slash.exec({session_id, command})` and
`command.dispatch({session_id, name, arg})`. Both use the existing command registry
and gateway handlers, without a legacy slash worker or second execution runtime.
An optional `profile` selector must match the owning daemon's agent. Caller source
and routing overrides are rejected; another authenticated actor cannot operate the
session.

Supported read commands are `/help` (including `/help <page>`), `/status`, `/context`, `/version`,
and `/whoami` (`session:read`). `/title` requires `session:control`, even for a query,
and retains the existing busy rejection. Registry aliases work. Handler results use
`{type: "exec", output}`.

Skill names and configured quick-command aliases to supported commands or skills
are resolved in the owner's agent. Skill resolution requires `session:submit` and
returns `{type: "skill", name, message, display}`. Desktop/Ink send the expanded
message through their normal identified `prompt.submit`; resolution is not an
admission ACK. The authority's durable FIFO owns retries and execution, and skill
content remains a user message without changing the cached system prefix.

`type: exec` quick commands and plugin slash commands require `session:control` and run
through the messaging gateway's own quick/plugin dispatch (slash access policy,
sanitized-env exec with a 30 s cap and redacted output, plugin session env).

Other commands return `unsupported_command`: bundles, configuration/runtime changes,
lifecycle commands, and approval/secret slash shortcuts are not exposed. Existing generation-bound approval and interrupt
RPCs remain separate. Catalog discovery is broader than this reviewed execution set.

## Shared authority busy input and corrections

`config.get({session_id, key: "busy"})` projects the session's frozen busy-input
preference. `config.set({session_id, key: "busy", value})` accepts `interrupt`,
`steer`, or `queue` and changes only that live session's preference, shared by its
viewers until owner restart. Neither operation changes agent settings or the
cached agent/system prompt. Other config keys are not handled by this adapter.

`session.steer` and `session.redirect` require `session_id`, `text`, and the current
`execution_generation`, plus authenticated session-control rights. Optional
`profile` must match the authority. Controls target the existing running agent:
steer uses the ordinary correction drain; redirect cancels an active model request
and continues the same turn (or steers at a tool boundary). They never create a
queued admission or silently fall back to a new turn. `queued` (steer) and
`redirected` acknowledge runtime acceptance, not crash-durable delivery; do not
automatically retry an ambiguous reply. `rejected` means the runtime missed the
active correction window, while `stale_generation` rejects settled/replaced work.
Managed-worker corrections currently return `unsupported_control`; normal durable
queue submission and Stop remain separate controls.

## Shared authority setup readiness

Authenticated local clients can call `setup.status` and `setup.runtime_check` before
creating a session. Both require `session:create` and run against the daemon's owned
agent; a selector for another agent is rejected. Runtime readiness reuses the
existing provider resolver off the event loop and does not create a legacy session
runtime. Missing provider credentials remain a failed readiness result, not a bypass
of onboarding.

## Shared authority clarification protocol

When the HTTP/WebSocket surface is bound to a `SessionAuthority`, attached authorized
viewers receive `clarify.request` events and pending questions in the `session.resume`
`prompts` snapshot. This is an authority API contract; it does not imply that every
native frontend already renders the shared form or that ordinary bootstrap is complete.

A response uses `clarify.respond` with `session_id`, `execution_generation`, `prompt_id`,
and an `answer` string. The connected viewer must be subscribed and have
`session:respond`. The authority checks the running generation and resolves the existing
native clarify waiter by exact prompt ID, without adding a user prompt to the admission
queue. The first response wins; detach does not cancel it. Native answers and timeouts
retire the same prompt and emit `clarify.settled`; response text is not placed in the
control replay stream, although the normal clarify tool result becomes part of the
conversation. Questions and choice labels use the existing display redactor.

Publication follows successful native card delivery. A failed native delivery does not
create an actionable shared form. Ordinary approvals use the separate `approval.respond`
permission path; sudo/secret prompts and durable control restoration after daemon restart
are not implemented by this clarification path.

## Revision-checked session metadata

The authority-bound WebSocket accepts `session.mutate` for a registered session.
Parameters are `session_id`, `request_id`, `expected_revision`, `operation`, and
`payload`. `rename` accepts only `{"title": "New title"}`; `archive` accepts only
`{"archived": true}` or `{"archived": false}`. The caller needs `session:control`.
The session handle in `session.resume` supplies the current revision.

The edit and its retry receipt commit together. Repeating the same request returns
the original result without incrementing the revision again; reusing its ID with
different contents returns `admission_conflict`. A competing edit with a stale
revision returns `revision_conflict`. Draining rejects new mutations and fresh
session registration before routing or transcript creation. These edits
do not interrupt a running turn. Canonical reset, delete, rewind, model, branch,
and compression operations use the same receipt boundary. `branch` accepts an optional
`title` and `through_message_id` (the row id of the last message to keep; tool results
answering an assistant boundary come with it); without it the whole active transcript is
copied. A request disconnect
does not cancel its owner-held mutation: the commit, live projection and queue
wakeup finish together, and agent retirement joins that work before releasing
the store. An exact old receipt cannot evict a newer running agent.

Canonical wire models live in `tui_gateway/contracts/canonical*.py` and generate
`CanonicalRpcMethods` plus the OpenRPC `x-canonical-methods` catalog, separately
from the standalone protocol. Both parameters and successful results are checked.

ACP and finite CLI viewers detach with an explicit recovery notice if an accepted
input becomes blocked behind an unknown execution. The accepted input remains
queued: resolve the lost turn before continuing, rather than resending it.

## Private control request workers

The POSIX control listener owns two executors of its own: one for hosted producer
requests and one for every other control request. A `hosted-producer` operation
synchronously calls back through `hosted-attest` and `identify`, then waits for
canonical session work on the owner loop, so its callbacks must not queue behind
the producers waiting for them, and neither pool occupies the loop's default
executor used by session work. Each pool's worker count is the
`ThreadPoolExecutor` default and its queue is unbounded: enough simultaneous
slow requests of one kind still queue behind each other; the split only removes
the producer-to-callback dependency cycle. Request scheduling does not replace
the existing peer and envelope checks.

Stopping the listener cancels queued work and retires both pools. Already-running
handlers retain their existing RPC deadlines; a restarted listener gets fresh
pools. The Windows named-pipe listener retains its native worker lifecycle.

Hosted-room recovery handles persisted stops before policy checkpoint work. An
uncertain canonical attempt is resolved only for a saved Stop naming the exact
task and execution generation, and only when the member reports it inactive.
The member's canonical queue must acknowledge cancellation before the room task
is marked cancelled; an inactive `unknown` attempt is not itself an acknowledgement.
Resolving it reports the outcome the member's queue actually committed: when that
owner still held the turn's finished answer (only its settlement write failed),
the answer is committed and the room settles and publishes it once instead of
cancelling the task. Discard of an indeterminate attempt follows the same rule.
This preserves history and lets the next group input proceed without replaying
the lost turn.

## Private native HTTP authentication

The authoritative daemon accepts a **fresh, one-use HTTP grant per request** from
its same-user private control socket. Send `session-ticket` with exactly
`profile_id` (the canonical served primary home), `instance_id` (the ready daemon's
boot ID), and `purpose: "native-http"`. The returned ticket expires after 30 seconds
and carries only `http:owner`; send it in `X-Hermes-Gateway-Ticket` from the native
main process. Never place it in a URL, cookie, public descriptor, renderer config,
or log, and never obtain a dashboard token by scraping the public page.

The existing HTTP authentication seam redeems the grant only for the matching
ready daemon and primary agent. It requires an actual loopback socket peer,
captured before trusted-proxy rewriting, and **no Origin header at all** (even an
empty Origin is refused). An invalid, duplicate, expired, replayed, or wrong-purpose
header returns 401 without falling back to a supplied static token or OAuth cookie.
Draining/unready listeners refuse admission; restart and shutdown revoke grants.
HTTP grants do not authenticate WebSockets, and interactive/exposure/worker grants
do not authenticate HTTP. Requests without this header keep the existing static
session-token, OAuth bearer/cookie, Host, and route-specific token-provider gates.

This local bootstrap is an explicit same-OS-user administrative boundary, not an
OAuth bypass for remote clients. An exposure proxy must not replace remote callers'
credentials with its own native grant. It is not a filesystem sandbox against code
already running as the same OS user.

A native grant does not retarget the daemon through a URL or JSON `profile` selector:
each supplied selector must resolve to the served primary home. The existing
config `current`/empty/default-name contracts are preserved rather than treating
`default` as an alias for any arbitrary launch home. Cross-agent targets return
403 `profile_scope_mismatch`, including conflicting duplicate query selectors.
`GET /api/profiles` and `GET /api/profiles/active` retain their discovery metadata
contracts; discovery does not confer another agent's data authority. Aggregate
session/sidebar routes require an explicit own-agent selector, and cron job routes
require an explicit own-agent query. All-agent project/transcript aggregation,
agent creation/import/activation, and agent rename/delete are not granted by
this primary-agent credential. Native clients must not rewrite `all` to `current`
or borrow the primary grant to hide a cross-agent failure.

Creating or importing an agent from native Desktop uses a separate, same-user
`purpose: "native-profile-create"` grant carrying only `profiles:create`. It is
accepted exclusively by `POST /api/profiles` and `POST /api/profiles/import` (which
refuses a name that exists); it does not authorize agent reads, activation, rename, deletion, or WebSocket access. The existing create
handler validates the name and clone options. Optional `soul` content is written
inside the staged agent before publication, so creation does not need a follow-up
write or a running new-agent gateway; `soul_set` confirms it was applied. Older
remote backends retain the separate, explicitly agent-scoped SOUL update.
Desktop mints this grant per create
request, never sends it to the renderer, and still uses ordinary agent-bound
grants for subsequent requests. The same expiry, one-use, daemon, socket-peer and
Origin checks apply. Ordinary `native-http` grants still receive 403 on creation.

The native HTTP integration is covered by real ordinary-daemon/control-socket/TCP
probes in `tests/gateway/test_native_http_auth.py`, alongside gated OAuth/cookie and
actual non-loopback-peer controls. This does not establish native Desktop UI parity
or platform-specific Windows/macOS bootstrap validation.

## Frozen local launch credentials

Local `session.create` receipts retain the launch policy, not plaintext API keys.
Inline credentials in the agent config are borrowed from that existing private
source after restart: the canonical agent home, credential path, value fingerprint,
and frozen policy identity must match. Provider endpoints and request settings still
come from the frozen policy, not the current config. Missing or changed credentials
fail closed rather than selecting a different key. No second secret store is created.
Credential-bearing headers, environment maps, and terminal projections are redacted
from durable policy JSON and hydrated privately through the same source checks.

Retrying a creation request returns its original session and policy without binding
current replacement credentials. An ad-hoc `--api-key` remains authority-lifetime-only;
restart revokes that key, not config-based sessions. Older receipts that contain only
an instance-bound credential reference cannot securely recover a lost value and remain
fail-closed. Their history is still readable; create a new session to adopt current
credentials. Credential fingerprints are private metadata, never public API responses.

CLI cost/data-training consent runs before gateway discovery and session creation,
including top-level one-shot launches. It does not become a process-wide option.

## Key Files

| File | Purpose |
|------|---------|
| `gateway/run.py` | `GatewayRunner` facade — composes the `gateway/run_*.py` sibling mixins (startup, adapters, inbound, turn, busy, goals, notifications, shutdown, …) and `gateway/slash_commands_*.py` handlers |
| `gateway/session.py` | `SessionStore` — conversation persistence and session key construction |
| `gateway/delivery.py` | Outbound message delivery to target platforms/channels |
| `gateway/pairing.py` | DM pairing flow for user authorization |
| `gateway/channel_directory.py` | Maps chat IDs to human-readable names for cron delivery |
| `gateway/hooks.py` | Hook discovery, loading, and lifecycle event dispatch |
| `gateway/mirror.py` | Cross-session message mirroring for `send_message` |
| `gateway/status.py` | Token lock management for agent-scoped gateway instances |
| `gateway/platform_registry.py` | Adapter registry, factories, and deferred (lazy) loaders for bundled platform plugins |
| `plugins/platforms/<name>/` | Bundled messaging adapters (most platforms: `adapter.py` + `plugin.yaml`) |
| `gateway/platforms/` | Shared `base.py` plus legacy/direct adapters (Signal, API server, webhooks, …) |

## Optional service installation

A running gateway and an installed OS service are different things. `hermes gateway run`
works without a service, including with no messaging platforms configured.

`hermes setup`, quick setup, and `hermes gateway setup` ask interactive users once, with
**Yes** as the default (`[Y/n]`), whether or not a messaging platform is connected yet:

> Run Hermes in the background at login? Routines and phone connections work without opening Hermes.

Hermes-Setup and Desktop onboarding show the same choice as a switch that is on by default:
**Run Hermes in the background at login**, with an info tooltip: "Routines and phone connections
work without opening the app. If this is off, open Hermes after you log in to use them. You can
change this anytime in Settings → System → Startup."

The agent's `gateway.service_install_choice` stores `null`, `install`, or `decline`.
Whichever surface asks first (CLI setup, the installers, Hermes-Setup, Desktop onboarding)
records the answer, and later surfaces respect it, or an already installed service, without
asking again. Declining records `decline` without creating, enabling, or removing a service.
In the gateway wizard, choosing **Start now** but declining service installation launches an
unmanaged gateway; it does not create a disabled service. Without service persistence, mobile,
messaging, and routines stop at logout/reboot. Routines cannot run while the host is off.

Noninteractive setup and imports do not install a missing service, even when the imported
config says `install`. Existing installed services remain authoritative and can be started
regardless of the saved preference. To opt in explicitly later, run `hermes gateway install`;
the choice is recorded only after successful installation. The installers' step after setup,
`hermes gateway install --if-missing`, is not a second opt-in: it installs nothing after a
recorded decline and asks the same question when setup never did. To be asked again during setup,
reset the choice with `hermes config set gateway.service_install_choice null`.

The installers carry an explicit choice that needs no terminal:

| Flag | Effect |
|---|---|
| `install.sh --install-gateway-service` / `install.ps1 -InstallGatewayService` | Runs `hermes gateway install --if-missing --start-on-login --no-start-now`, also under `--non-interactive`. Best effort: a container, managed (Nix) install, Termux, or a host without a service manager prints guidance and the install still succeeds. |
| `install.sh --no-gateway-service` / `install.ps1 -NoGatewayService` | Runs `hermes gateway install --decline`; nothing is installed. |
| neither, with `--non-interactive` / `-NonInteractive` | Skips the gateway stage. CI, Docker, and scripted installs stay non-installing. |

Hermes-Setup passes the first or second flag from its checkbox.

Machine interface for Desktop and installers (the `--profile` flag selects the agent):

- `hermes gateway service-status --json` prints one JSON line,
  `{"available", "backend", "installed", "choice", "managed", "reason"}`, and never starts or
  installs anything. `reason` is `container`, `managed`, `termux`, `unsupported`, or
  `alias_unavailable` (a Microsoft Store install whose app execution alias is off) when
  `available` is false.
- `hermes gateway install --start-on-login --no-start-now` installs and enables the login
  service without restarting a running gateway and records `install`. On Windows, a non-admin
  account with no console to answer, and setup's default-on offer, use the per-user Startup
  folder instead of asking for UAC.
- `hermes gateway install --decline` records `decline` and installs nothing.
- `hermes gateway uninstall --decline` uninstalls the service, then records `decline`. Plain
  `uninstall` leaves the choice as it was.

Setup orchestration lives in `hermes_cli/gateway_setup_service.py`. Its
`ensure_gateway_service` helper is not a general runtime discovery or auto-start API:
ordinary calls never reinstall a missing service based only on stored preference.

## `hermes gateway ensure`

Clients (Desktop, `hermes chat`, the TUI) discover or start the agent's session
runtime with `hermes gateway ensure --json --timeout 60`; the summary is in the
[CLI reference](../reference/cli-commands.md#local-runtime-discovery-and-startup).
On Linux and macOS a Desktop launch first asks the
[local control socket](#local-control-socket-public-client-contract), and runs `ensure` only when
that does not name a ready gateway running the installed commit.

The timeout is a finite, positive total deadline in seconds (default `60`, enough for a
cold daemon boot on a loaded host). An
existing reservation or starting owner is waited for, not replaced. When absence
is established, an existing service takes precedence; an unmanaged process is
requested only when no service is found. This command never installs or rewrites
service definitions, enables linger, elevates privileges, or clears update fences.
One exception: on Windows it re-renders the gateway launcher scripts (the `.vbs` the
Scheduled Task and the Startup entry run, and the `.cmd` beside it) when they are
the installer's own for the home whose gateway serves the agent (the multiplexer
root for a served agent) and the interpreter they name no longer exists, as after
a Microsoft Store update. The task and the Startup entry themselves
are left unchanged. Ambiguous or inaccessible ownership fails closed.

Before requesting a service start, `ensure` checks its canonical agent directory
and execution account, not just its unit/task name. Linux uses the manager's
loaded command and environment (including effective drop-ins), macOS checks the
loaded launchd job rather than assuming the on-disk plist is current, and Windows
queries the actual task XML, principal, and installed launcher.

- `profile_mismatch`: the installed service selects a different home or agent.
  Inspect the selected service's `HERMES_HOME` and command-line agent selector;
  use the matching agent or explicitly repair the service configuration.
- `service_account_mismatch`: the service belongs to another account. Run the
  client as that account, or explicitly configure a service for the intended user.
- `service_identity_unverified`: the manager did not expose enough identity data,
  or the definition uses unsupported dynamic configuration. Inspect it with
  `systemctl [--user] show <unit> --all`, `launchctl print <domain>/<label>`, or
  `schtasks /Query /TN <task> /XML`. Linux environment files, PAM/dynamic users,
  start-time hooks and alternate root filesystems require operator review;
  arbitrary shell launchers and modified Windows launcher scripts are not
  interpreted by `ensure`. Restore an explicit supported definition through an
  intentional service-management operation before retrying.
- `profile_runs_elsewhere` (state `inaccessible`): a plugin runs this agent's
  backend somewhere other than this host and has marked it under
  `<hermes root>/profiles_run_elsewhere/<profile>.json`. `detail` names the
  agent and the plugin. Turn it off in that plugin to run the agent here.

These refusals do not start a service, rewrite configuration, or launch an
unmanaged replacement. Standard explicitly bound default and custom-root installs
remain eligible; a successful start request still must pass live readiness checks.

On POSIX, local bootstrap checks the agent directory before it trusts the
control socket inside it. Newly reserved homes are created with mode `0700`;
existing permissions are never changed by `ensure`. The home keeps the operator's
mode (a symlinked `~/.hermes`, `HERMES_HOME_MODE` `0701`/`0750`, or a `0755`
home all work): read and search bits grant nothing against the owner-only (`0600`)
socket. Only write access another user could use to swap the socket is refused
with `inaccessible / unsafe_control_permissions`: world-write always, and
group-write unless the group is the owner's private group (the umask-`002`
user-private-group default) with no other members and no access ACL. The socket,
its pointer file and the fallback socket directory stay strictly owner-only.
Remove the extra write bit (`chmod o-w,g-w`) before retrying local attachment.

| Exit code | Meaning |
|-----------|---------|
| `0` | Compatible session runtime ready. |
| `2` | Invalid invocation, including invalid timeout or unknown arguments. |
| `3` | Incompatible runtime protocol or capabilities. |
| `4` | Authorization or agent mismatch. |
| `5` | Deadline reached; startup may still be pending. |
| `6` | Runtime draining or update in progress. |
| `7` | Inaccessible runtime, conflicting supervisor, or startup failure. |

A service start command or process creation is not a readiness acknowledgement.
A gateway that has not exposed the session-authority capability can remain
`starting` until the deadline even while its messaging adapters work. Do not treat
exit `5` as permission to replace that owner. On Windows, a Startup-folder-only
installation requires login rather than an unmanaged fallback; failure to detach
from a parent job is reported instead of retried with weaker process isolation.

Service persistence is separately opt-in during setup. Imports and noninteractive
setup do not install a missing service based on an imported preference. See
[optional service installation](#optional-service-installation).

## Local control socket (public client contract)

Each gateway listens on a local control socket. It is how a client on the same machine finds the
gateway that serves its agent and gets a WebSocket ticket, without spawning Python. Three verbs
are public: `identify` (read-only), `resolve-profile` and the public form of `session-ticket`.
Every other verb, the `session-ticket` parameters `subject` and `scope`, and purposes other than
`interactive` are internal to Hermes (Desktop, the dashboard, the updater) and may change.
Starting or recovering a gateway stays `hermes gateway attach --start` / `--recover`
([below](#hermes-gateway-attach)).

**Envelope.** One connection carries one request: one UTF-8 JSON object plus `\n` (at most
64 KiB), then one reply line (at most 512 KiB), then the server closes. A request is
`{"protocol": 1, "id": 1, "verb": "<verb>", "params": {...}}`, with `protocol` the integer `1`
and `id` an integer or a string of at most 128 characters. `resolve-profile` and `session-ticket`
refuse any other top-level key and `params` that is not an object. The reply is `{"ok": true, "protocol": 1, "id": <your id>, "result": {...}}` or
`{"ok": false, "protocol": 1, "id": <your id>, "error": "<text>"}`. The `error` strings below are
part of the contract.

**`resolve-profile`** takes `{"home": "<absolute profile home>"}` and answers with the verdict
`hermes gateway attach` discovery gives for that home (a verdict that is not attachable is still
`ok: true`). Send a plain absolute path: one with a `.` or `..` component, a repeated separator or
a trailing separator is refused as invalid parameters. Symlinks in it are resolved.

| Field | Meaning |
|---|---|
| `resolve_protocol` | `1` |
| `state`, `reason_code`, `detail` | The discovery verdict: `ready`, `draining`, `starting`, `absent`, `inaccessible`, `incompatible` or `conflict`, with its bounded code and remedy |
| `attachable` | `ready`, or a restart's after-turn wait (`draining`/`restart_wait`) |
| `update_fenced` | An update owns the install. `hermes gateway attach --start` would not return this verdict as it is, so a client that wants to start goes through the CLI |
| `control` | `self` (this is the agent's own socket), `host` (the multiplexer answering for an agent it may serve) or `null` (a home outside this gateway's root) |
| `message` | When not attachable: the `gateway <state>: <reason>` lines `attach --json` prints |
| `endpoint` | `null`, or `attach --json`'s `endpoint` plus `ws_url`, `ws_protocol` and `ticket_protocol_prefix` |
| `install_code_sha` | The commit installed on disk now. When it differs from `endpoint.code_sha`, the gateway outlived `hermes update` |

**`session-ticket`, public form:** `{"profile_id": <endpoint.profile_id>, "instance_id":
<endpoint.instance_id>, "purpose": "interactive"}`, plus `"restart_wait": "refuse"` for machine
pollers. Send `profile_id` exactly as `resolve-profile` returned it (the gateway compares it as a
string) on the same socket that answered. Check that the reply echoes `profile_id`, `instance_id`
and `runtime_protocol: 1`; its `ticket` expires after `expires_in_seconds` (30). Then dial
`ws_url` with the subprotocols `[ws_protocol, ticket_protocol_prefix + ticket]`, from loopback,
with no `Origin` header, and check that the server selected `ws_protocol`. Mint a new ticket for
every connection and reconnect.

| Case | `error` |
|---|---|
| `resolve-profile`: bad envelope | `PermissionError: invalid resolve envelope` |
| `resolve-profile`: `params` other than one absolute `home` | `PermissionError: invalid resolve parameters` |
| A gateway older than the verb | `unknown verb: 'resolve-profile'` (plus `supported_verbs`): use `hermes gateway attach --json` |
| Peer not verified as your OS user | `PermissionError: authenticated runtime bootstrap unavailable` |
| `session-ticket`: bad envelope | `PermissionError: invalid bootstrap envelope` |
| Missing or unknown parameters, `restart_wait` other than `refuse` | `PermissionError: invalid bootstrap parameters` (an owner older than `restart_wait` answers this too: retry once without it) |
| The owner restarted since `resolve-profile` | `PermissionError: stale runtime instance`: resolve again |
| An agent this gateway does not serve, an unknown purpose | `PermissionError: bootstrap binding rejected` |
| 1024 tickets outstanding | `PermissionError: bootstrap capacity exhausted` |

**Rendezvous.** The socket node and its `gateway.sock.path` pointer are the only files in an
agent home a client touches. They are a rendezvous, not Hermes data: read no lock, state file or
config. Try the agent home, then, for a named agent `<root>/profiles/<name>` (name not starting
with `.`), the root, whose multiplexer answers for the agents it serves. For each candidate,
canonicalized like Python's `Path.resolve`:

- **POSIX (Linux, macOS):** the candidate must be a directory you own that others cannot write
  (a group-writable home needs the group-privacy check Python does: use the CLI). Use
  `<candidate>/gateway.sock` when it exists and is a socket you own with no group or other access.
  An owned socket that still has group or other access (a shared mount such as a Docker Desktop
  bind mount that ignores chmod and cannot remove the node) is replaced by the pointer: when the
  pointer below passes every check, use its target; otherwise refuse with the direct socket's
  permission error. Without a direct socket, read `<candidate>/gateway.sock.path` (opened without following links: a
  regular file you own, mode 0600, at most 4096 bytes). Its target must be absolute and end in
  `hermes-gw-<sha256 of the canonical home, 16 hex>/control.sock`, inside a 0700 directory you own,
  and be a 0600 socket you own. Do not compare the target's temp root with your own `TMPDIR`: a
  gateway started by **launchd** has its own `$TMPDIR` (`/var/folders/…/T/`), and the pointer is
  the authority. No node, or a refused connection (a crashed gateway's leftover), means try the
  next candidate. Any other failed check is a refusal: stop, do not try the next candidate.
- **Windows:** the pipe `\\.\pipe\hermes-gateway-<sha256 of the normcased canonical home, 16 hex>`.
  A client must verify that the pipe server runs as your SID before trusting its answer; a client
  that cannot (Node) uses `hermes gateway attach --json` on every connect.

Ask the first candidate that answers `resolve-profile`. A `profile_mismatch` from the agent's
own socket means try the next candidate; otherwise that answer is the verdict, and that socket
mints the ticket. No candidate answering means no gateway runs.

**Security model.** The boundary is the same OS user on the same machine; the socket is never a
TCP port. On POSIX the socket is 0600 in a home others cannot write (or in a 0700 private
directory), and the gateway reads the kernel's peer uid on every connection (`SO_PEERCRED` on
Linux, `getpeereid` on macOS): it mints tickets only for its own uid, and none at all where the
platform reports no peer credentials. On Windows the pipe has a protected DACL that grants only
the user's SID, refuses remote clients, claims the first instance, and requires the client's token
SID to equal the gateway's. A ticket is 256 random bits, stored only as a hash, valid for 30
seconds, single-use, bound to the gateway instance, the agent and the purpose, and revoked when
the gateway stops. It authenticates `/api/ws` only. The gateway never logs it; a client must not
log it, the subprotocol list or the CLI's stdout, or put it in a URL. `resolve-profile` carries no
credential and answers any peer that can connect, like `identify`. It checks the home against
the answering gateway's root before it looks inside it: the resolved home must be the gateway's
own home or a named agent `<root>/profiles/<name>` directly under it, so a symlink that leads
out of the root resolves outside and is refused. Only then does it follow a private overlay's
`gateway.lock` link, and only to an owner home that passes the same check. Any other home gets
`profile_mismatch` with `control: null`, and nothing outside the root is opened, created or
changed (the only calls that reach outside are resolving the home's path and an in-root
`gateway.lock` link). For a home it accepts it does what discovery does: an unserved agent's
same-user lock left at mode 0644 by an older Hermes is narrowed to 0600, as
`hermes gateway attach` does. None of this protects against code already running as your user,
or root.

The contract is pinned by `apps/shared/src/node/control-socket.vectors.json`: request and reply
pairs a client in any language can replay, run against the gateway by
`tests/gateway/test_control_socket_vectors.py`.

## `hermes gateway attach`

`hermes gateway attach --json` is the public attach step for a local client that has its own UI
and dials the gateway itself. It runs `hermes_cli/gateway_runtime_attach.py::attach_gateway`, the
same function behind the Ink TUI's `ui-tui/scripts/gateway_bootstrap.py`, so both clients get the
same discovery, start, recovery and verdicts.

| Flag | Meaning |
|------|---------|
| (none) | Discover the owner that serves the active agent. Never start one. |
| `--start` | Ensure the owner, as `ensure` does (a client's first launch). |
| `--recover` | Discover; when the owner is not ready (it crashed, ended by its idle exit, was stopped, or an older Hermes's gateway answers), ensure it. Bound how often a client uses this, as Ink does with `OWNER_RECOVERY_LIMIT`, so a crash-looping owner is not restarted without pause. |
| `--timeout S` | Start deadline for `--start`/`--recover` (default `60`). Discovery and the ticket mint each add at most 5 seconds. `--start` and `--recover` are mutually exclusive. |

When no service is installed, `attach` starts an unmanaged gateway with the idle exit: it stops
itself once no client, adapter or job needs it, and the next `attach --start` starts a new one. An
installed service that `attach` starts keeps running, as with `ensure`. A restart's after-turn
wait (`draining`/`restart_wait`) is attachable, so a client can still answer a parked prompt.
Launch policy (model, provider, toolsets, cwd, Kanban board) belongs in `session.create`; the
command removes those variables from its own environment before it can start a daemon.

Success (exit `0`) prints one JSON line: `ensure`'s fields (`state`, `reason_code`, `detail`,
`endpoint`, `client_code_sha`) plus:

```json
{"url": "ws://127.0.0.1:<port>/api/ws", "protocol": "hermes-gateway-v1",
 "protocols": ["hermes-gateway-v1", "hermes-gateway-ticket.<ticket>"], "ticket": "<ticket>"}
```

`endpoint` holds `profile_id`, `instance_id`, `capabilities`, `code_sha` and the other discovery
fields. Dial `url` with `protocols` as the WebSocket subprotocols, from loopback, with **no
`Origin` header**, and check that the server selected `protocol`. Then speak `hermes-gateway-v1`:
`runtime.describe` for the owner's `session.create` contract, then `session.create` or
`session.resume`. When `client_code_sha` and `endpoint.code_sha` differ, the gateway outlived
`hermes update`: restart it (`hermes gateway restart`) rather than keep attaching to old code.

The ticket is the WebSocket's only credential. It is minted by the control socket's
`session-ticket` verb (purpose `interactive`, scope `profile`) over the same-user socket, or the
SID-checked named pipe on Windows; an agent served by the default multiplexer gets its ticket
from the multiplexer's control socket. It is single-use, bound to the caller's agent and that
owner's `instance_id`, and expires after 30 seconds. `attach` prints it to stdout for the calling
process only; it never logs it. Run `attach` again for each new connection and each reconnect.
A client that speaks the control socket itself gets the same verdict and ticket without the spawn:
see [Local control socket](#local-control-socket-public-client-contract).
A client that reaches the host over SSH also needs HTTP tickets, and a WebSocket ticket that is
not bound to one agent (`hermes gateway tickets`): see
[Gateway over SSH: client contract](./gateway-ssh-clients.md).

Every `attach` reply from a parsed invocation, success or refusal, also carries
`"start_context": {"windows_service_session": <bool>}`. It is `true` when the caller runs elevated
in Windows session 0, which is what an administrator's OpenSSH login gets, and `false` everywhere
else, including off Windows. A gateway such a login spawns itself inherits both, so the user's own
desktop apps are refused with `gateway_other_session` until it exits. A registered Scheduled Task is
the exception: `--start` runs it, and it starts the gateway in the signed-in user's session at normal
integrity. `attach --start` still starts the gateway and exits as before, and prints a one-line
warning on stderr first. A remote client that
sees `true` should run `attach` without `--start` (a gateway the user's own session started
serves both), and when none is running ask the user to start Hermes from a normal
(non-administrator) window on that machine's desktop. Do not suggest `hermes gateway install`
there: approved through the administrator prompt it can start the gateway elevated, which normal
windows are refused by as well (`gateway_elevated`).

With no owner to attach, the JSON adds `message` and has no `url` or `ticket`. `message` is
the verdict Ink shows: `gateway <state>: <reason_code>` (`not ready` when there is no code),
then one `gateway <state>: …` line per line of the refusal's remedy, or a failed start's
redacted output. The same text goes to stderr. The exit code is `ensure`'s for that verdict. When
the owner was attachable but no ticket could be minted (it went away, or refused the grant), the
verdict is `inaccessible`/`ticket_unavailable` (exit `7`) with the bounded cause, or the local
repair command, in `detail`; run `attach` again. Invalid arguments exit `2` with `ensure`'s
`invalid_invocation` line.

## Architecture Overview

```text
┌─────────────────────────────────────────────────┐
│                  GatewayRunner                  │
│                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Telegram │  │ Discord  │  │  Slack   │       │
│  │ Adapter  │  │ Adapter  │  │ Adapter  │       │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘       │
│       │             │             │             │
│       └─────────────┼─────────────┘             │
│                     ▼                           │
│              _handle_message()                  │
│                     │                           │
│         ┌───────────┼───────────┐               │
│         ▼           ▼           ▼               │
│  Slash command   AIAgent    Queue/BG            │
│    dispatch      creation   sessions            │
│                     │                           │
│                     ▼                           │
│                 SessionStore                    │
│              (SQLite persistence)               │
└───────┴─────────────┴─────────────┴─────────────┘
```

## Message Flow

When a message arrives from any platform:

1. **Platform adapter** receives raw event, normalizes it into a `MessageEvent`
2. **Base adapter** checks active session guard:
   - If agent is running for this session → queue message, set interrupt event
   - If `/approve`, `/deny`, `/stop` → bypass guard (dispatched inline)
3. **GatewayRunner._handle_message()** receives the event:
   - Resolve session key via `_session_key_for_source()` (format: `agent:{namespace}:{platform}:{chat_type}:{chat_id}`; the namespace is `main` for the default agent, `<profile>` under multiplexing — see [Multiplexed agents](#multiplexed-profiles))
   - Check authorization (see Authorization below)
   - Check if it's a slash command → dispatch to command handler
   - Check if agent is already running → intercept commands like `/stop`, `/status`
   - Otherwise → create `AIAgent` instance and run conversation
4. **Response** is sent back through the platform adapter

### Session Key Format

Session keys encode the full routing context:

```
agent:{namespace}:{platform}:{chat_type}:{chat_id}
```

For example: `agent:main:telegram:private:123456789` for the default agent, or
`agent:work:telegram:private:123456789` when the multiplexer routes that chat to agent `work`
(`gateway/session.py::_session_key_namespace`; an agent literally named `main` is marked `main~`).

Thread-aware platforms (Telegram forum topics, Discord threads, Slack threads) may include thread IDs in the chat_id portion. **Never construct session keys manually** — always use `build_session_key()` from `gateway/session.py`.

### Two-Level Message Guard

When an agent is actively running, incoming messages pass through two sequential guards:

1. **Level 1 — Base adapter** (`gateway/platforms/base.py`): Checks `_active_sessions`. If the session is active, queues the message in `_pending_messages` and sets an interrupt event. This catches messages *before* they reach the gateway runner.

2. **Level 2 — Gateway runner** (`gateway/run_inbound.py`): Checks `_running_agents`. Intercepts specific commands (`/stop`, `/new`, `/queue`, `/status`, `/approve`, `/deny`) and routes them appropriately. Everything else triggers `running_agent.interrupt()`.

Commands that must reach the runner while the agent is blocked (like `/approve`) are dispatched **inline** via `await self._message_handler(event)` — they bypass the background task system to avoid race conditions.

## Authorization

The gateway uses a multi-layer authorization check, evaluated in order:

1. **Per-platform allow-all flag** (e.g., `TELEGRAM_ALLOW_ALL_USERS`) — if set, all users on that platform are authorized
2. **Platform allowlist** (e.g., `TELEGRAM_ALLOWED_USERS`) — comma-separated user IDs
3. **DM pairing** — authenticated users can pair new users via a pairing code
4. **Global allow-all** (`GATEWAY_ALLOW_ALL_USERS`, or `gateway.allow_all_users` in `config.yaml`, bridged to the env var by `gateway/config_loader.py::bridge_core_env_settings`) — if set, all users across all platforms are authorized
5. **Default: deny** — unauthorized users are rejected

### DM Pairing Flow

```text
Admin: /pair
Gateway: "Pairing code: ABC123. Share with the user."
New user: ABC123
Gateway: "Paired! You're now authorized."
```

Pairing state is persisted in `gateway/pairing.py` and survives restarts.

## Slash Command Dispatch

All slash commands in the gateway flow through the same resolution pipeline:

1. `resolve_command()` from `hermes_cli/commands.py` maps input to canonical name (handles aliases, prefix matching)
2. The canonical name is checked against `GATEWAY_KNOWN_COMMANDS`
3. `_handle_message()` (`gateway/run_inbound.py`) looks the handler up by name — `_handle_<name>_command` on the `gateway/slash_commands_*.py` mixins — via `_command_handler_table` over `_IDLE_COMMANDS` / `_PLAIN_COMMANDS` in `gateway/run_busy.py`; there is no `if canonical == ...` chain
4. Some commands are gated on config (`gateway_config_gate` on `CommandDef`)

### Running-Agent Guard

Commands that must NOT execute while the agent is processing are rejected early:

While `_quick_key in self._running_agents`, `_dispatch_busy_slash_command()` in `gateway/run_busy.py` routes each recognized command by its `CommandDef.busy_policy` / `busy_handler`: a mid-run variant (`_busy_<key>_command`) if one exists, otherwise the normal handler when `busy_policy` allows it, otherwise a reject message ("⏳ Agent is running — `/model` can't run mid-turn…").

Bypass commands (`/stop`, `/new`, `/approve`, `/deny`, `/queue`, `/status`) have mid-run handlers and are dispatched inline.

## Config Sources

The gateway reads configuration from multiple sources:

| Source | What it provides |
|--------|-----------------|
| `~/.hermes/.env` | API keys, bot tokens, platform credentials |
| `~/.hermes/config.yaml` | Model settings, tool configuration, display options |
| Environment variables | Override any of the above |

Unlike the CLI (whose `load_cli_config()` is `load_config()`, with the shared `DEFAULT_CONFIG` merged in, plus a few CLI-only defaults), the gateway reads `config.yaml` and the managed overlay without defaults (`load_user_config_effective()`). A key neither sets is absent there, so a gateway reader supplies its own fallback.

## Platform Adapters

Every messaging platform ships as a plugin adapter under `plugins/platforms/<name>/`; `gateway/platforms/` keeps the base class and the HTTP ingress adapters (`api_server`, `webhook`, `msgraph_webhook`). All extend `BasePlatformAdapter` from `gateway/platforms/base.py`:

```text
plugins/platforms/                  # plugin-packaged adapters (one dir each)
├── telegram/adapter.py     # Telegram Bot API (long polling or webhook)
├── discord/adapter.py      # Discord bot via discord.py
├── slack/adapter.py        # Slack Socket Mode
├── whatsapp/adapter.py     # WhatsApp via the local Baileys bridge
├── whatsapp_cloud/adapter.py # WhatsApp Business Cloud API
├── matrix/adapter.py       # Matrix via mautrix (optional E2EE)
├── mattermost/adapter.py   # Mattermost WebSocket API
├── email/adapter.py        # Email via IMAP/SMTP
├── sms/adapter.py          # SMS via Twilio
├── line/adapter.py         # LINE Messaging API
├── teams/adapter.py        # Microsoft Teams
├── signal/adapter.py       # Signal via signal-cli HTTP daemon (SSE + JSON-RPC)
├── irc/adapter.py          # IRC (canonical scoped-lock example)
├── bluebubbles/adapter.py  # Apple iMessage via BlueBubbles macOS server
└── …                       # google_chat, ntfy, photon, raft, simplex, a2a, …
                            # (feishu, weixin, qqbot, homeassistant, dingtalk,
                            #  wecom, yuanbao ship as catalog plugins)

gateway/platforms/                  # core base + HTTP ingress adapters
├── base.py              # BasePlatformAdapter — shared logic for all platforms
├── msgraph_webhook.py   # Microsoft Graph change-notification webhook (Teams, Outlook, etc.)
├── webhook.py           # Inbound/outbound webhook adapter
└── api_server.py        # REST API server adapter
```

**Deferred loading:** Bundled `kind: platform` plugins register cheap `register_deferred` loaders in `gateway/platform_registry.py` (via `hermes_cli/plugins.py`) so platform SDKs import only when the gateway starts, delivers, or runs setup/status — not on plain `hermes chat`. Resolution loads one adapter on lookup; full enumeration runs pending loaders only on paths that need every platform.

Experimental connector-backed platforms use the generic relay adapter in `gateway/relay/` instead of a direct platform module. When `GATEWAY_RELAY_URL` or `gateway.relay_url` is configured, the gateway registers the `relay` platform, dials the connector over an outbound WebSocket, and receives `descriptor`, `inbound`, and `interrupt_inbound` frames on that same socket. The connector advertises a `CapabilityDescriptor`; Hermes can send normal outbound replies, token-less `follow_up` operations, and interrupt frames back through the relay. The source-grounded wire contract lives in [Relay ↔ Connector contract](relay-connector-contract.md).

Adapters implement the four abstract methods of `BasePlatformAdapter`:
- `connect(*, is_reconnect=False)` / `disconnect()` — lifecycle management (`is_reconnect=True` when the reconnect watcher re-establishes a dropped adapter)
- `send(chat_id, content, reply_to=None, metadata=None)` — outbound message delivery
- `get_chat_info(chat_id)` — chat or channel metadata

Inbound events take a separate path: `GatewayRunner` installs its callback with `set_message_handler()`, and each adapter's platform listener normalizes events into a `MessageEvent` and forwards it via the base `handle_message()`.

Internal push wakes use `gateway.wake.admit_internal_event`: the public
`handle_message()` still returns `None`, but the event's process-local
`_gateway_accepted` receipt is set only after scheduling or queue insertion.
A missing handler, mismatched explicit session key, or queue-cap drop is not
acceptance. Custom adapters overriding ingress should delegate internal events to
`BasePlatformAdapter.handle_message()` (or explicitly record actual admission),
not equate a consumed/dropped callback with acceptance. This receipt is separate
from heartbeat execution accounting and does not bypass authorization, emergency
stop, or later turn-preparation gates.

### Token Locks

Adapters that connect with unique credentials call `acquire_scoped_lock()` in `connect()` and `release_scoped_lock()` in `disconnect()`. This prevents two agents from using the same bot token simultaneously.

A lock conflict is emitted as `{scope}_lock` with `retryable=True` so a **mid-run** reconnect can recover once the other holder exits. At **startup**, though, a live foreign holder is a configuration conflict: `gateway/restart.py::is_global_startup_conflict()` recognizes the `*_lock` / `lock_conflict` code families and the startup router parks the platform `fatal` instead of retry-queueing it. With nothing else connected the gateway exits `78` (`EX_CONFIG`, `gateway_state=startup_failed`) so the supervisor stops restarting it: systemd via `RestartPreventExitStatus=78`, s6 via finish→125, launchd via `KeepAlive.SuccessfulExit=false` after the stderr wrapper maps 78→0. Alongside a genuinely transient peer failure the gateway stays alive and only the peer retries.

## Delivery Path

Outgoing deliveries (`gateway/delivery.py`) handle:

- **Direct reply** — send response back to the originating chat
- **Home channel delivery** — route cron job outputs and background results to a configured home channel
- **Explicit target delivery** — the send engine specifying `telegram:-1001234567890`, exposed via the [`hermes send` CLI](../guides/pipe-script-output.md) for shell scripts and via cron `deliver:` targets
- **Cross-platform delivery** — deliver to a different platform than the originating message

Cron job deliveries are NOT mirrored into gateway session history — they live in their own cron session only. This is a deliberate design choice to avoid message alternation violations.

## Hooks

Gateway hooks are Python modules that respond to lifecycle events:

### Gateway Hook Events

| Event | When fired |
|-------|-----------|
| `gateway:startup` | Gateway process starts |
| `session:start` | New conversation session begins |
| `session:end` | Session completes or times out |
| `session:reset` | User resets session with `/new` |
| `agent:start` | Agent begins processing a message |
| `agent:step` | Agent completes one tool-calling iteration |
| `agent:end` | Agent finishes and returns response |
| `command:*` | Any slash command is executed |

Hooks are discovered from `<profile home>/hooks/` (user-installed; `~/.hermes/hooks/` for the default agent, one directory per served agent under multiplexing — paths resolve at call time, never at import). Each hook is a directory with a `HOOK.yaml` manifest and `handler.py`.

## Memory Provider Integration

When a memory provider plugin (e.g., Honcho) is enabled:

1. Gateway creates an `AIAgent` per message with the session ID
2. The `MemoryManager` initializes the provider with the session context
3. Tools registered by the active memory provider are routed through:

```text
AIAgent._invoke_tool()
  → self._memory_manager.handle_tool_call(name, args)
    → provider.handle_tool_call(name, args)
```

4. On session end/reset, `on_session_end()` fires for cleanup and final data flush

### Memory Flush Lifecycle

Explicit conversation boundaries (such as `/new`, `/reset`, or `/resume`) flush and finalize the outgoing session. Idle time and daily boundaries never finalize it.

Resource-only TTL, LRU, and memory-pressure eviction commits the cached transcript to configured memory providers before releasing the agent's clients. It does not close the durable conversation: the next turn reloads the same transcript and identity.

## Background Maintenance

The gateway runs periodic maintenance alongside message handling:

- **Cron ticking** — checks job schedules and fires due jobs
- **Session housekeeping** — reclaims cached resources without ending transcripts
- **Memory flush** — commits memory before soft cache eviction
- **Cache refresh** — refreshes model lists and provider status

## Process Management

The gateway runs as a long-lived process, managed via:

- `hermes gateway start` / `hermes gateway stop` — manual control
- `systemctl` (Linux) or `launchctl` (macOS) — service management
- PID file at `~/.hermes/gateway.pid` — agent-scoped process tracking

**Agent-scoped vs global**: `start_gateway()` uses agent-scoped PID files. Standalone (one gateway per agent), `hermes -p x gateway stop` stops only that agent's gateway. Under multiplexing there is ONE gateway process per host, owned by whichever agent launched it (`gateway/host_rendezvous.py` publishes its PID, home and served set; `gateway/host_attach.py` is the attach/rescan/refuse decision every lifecycle verb goes through): `hermes gateway stop` on the owner takes every served agent down, and `hermes -p x gateway stop` for a served secondary refuses with exit 78 (it has no gateway of its own). A second `gateway run` for a served agent attaches and exits 0 — under a service supervisor it exits 75 (EX_TEMPFAIL) instead, so the redundant unit is RETRIED rather than parked: "someone else serves me right now" is a runtime observation that ends when that process does, and 78 (which systemd, s6 and launchd all treat as permanent) would strand the agent. ATTACH requires a live `identify` answer from the owner; a rendezvous record with nothing answering behind it proves an owner exists but never that it serves you, so it yields a transient refusal (exit 75), never an attach. An owner that answers `multiplex: False` to the rescan is another agent's *standalone* gateway, not a multiplexer that excluded you: the verb starts this agent's own gateway beside it (the one-process-per-agent topology), it does not refuse — refusing there exited 78 and parked every launchd unit but the first to claim the host lock. `hermes gateway stop --all` uses global `ps aux` scanning to kill all gateway processes (used during updates). Liveness is decided by `gateway.status.live_gateway_pid_for_home` (PID + start-time fingerprint), never bare PID existence.

## Background process notifications

`terminal(background=true, notify_on_complete=true)` starts a gateway watcher that detects
completion and triggers a new agent turn. Verbosity: `display.background_process_notifications`
(or `HERMES_BACKGROUND_NOTIFICATIONS`): `concise` (default; one line, failures append an output
tail), `all` (running updates + final raw output), `result` (final raw output only), `error`
(final raw output only on non-zero exit), `off`.

The watcher is armed on the gateway loop at registration time (`terminal_tool_background.py::
_register_completion_watcher` → `run_notifications.py::arm_process_watcher`); `pending_watchers`
is only the fallback for processes registered before the gateway serves (checkpoint recovery) or
while it stops, drained at startup and post-turn. Agent-notify watchers send no user-facing
receipt (the agent's next turn is the report) unless the launching turn is still running at exit
— then the injection only queues a follow-up, so the concise receipt goes out immediately.

The idle completion watcher also drains `watch_match` / `watch_disabled`; no user follow-up is
required. Notify-off drains these without waking. Transport failures are retried; unavailable
durable completion owners/transports do not spend delivery attempts. Agent-namespaced process
events keep their owning adapter, including raw progress/final notices. Adapter acceptance is
at-least-once admission, not proof that a model turn or final outbound reply completed. API-server
async completions remain durable delivery rows, never autonomous new model turns. Require the
`admit_internal_event` receipt for completion/watch injection: a handler returning None is not
acceptance. Refused admission refunds every claimed batch sibling without spending an attempt;
actual delivery errors keep their bounded retry policy. Recognized raw API routes resolve after
persisted messaging origins and defer quietly when unavailable; malformed routes still warn.

Completions that land while the session is busy fold into ONE queued turn
(`session_automation.py::_admit_folded_completion`): a completion whose route already has a
completion waiting at the very end of the FIFO replaces it with a combined admission (both texts,
every producer identity, a "N background process results" header), cancelling the waiting row in
the same transaction. Only the tail folds, so a prompt queued after a completion keeps its place
between them; a waiting row claimed first leaves the new completion to queue alone.

Cron execution has its own session. Eligible continuable deliveries may mirror or seed the
reply-facing conversation: origin, origin-less home fallback, user-written bare-platform home,
or opted-in explicit targets. `all` expansions do not gain home mirror eligibility. Mirrored
briefs are labelled user turns appended at a turn boundary, preserving role alternation
(`cron/AGENTS.md`).

## `/login` (off-turn, paired DM only)

`/login` is registered in `hermes_cli/commands.py` with `busy_policy="dispatch"` and
`desktop="settings"`, listed in `run_busy.py::_PLAIN_COMMANDS`, and handled by
`GatewayLoginCommandsMixin` (`gateway/slash_commands_login.py`). It refuses outside a paired DM:
`chat_type in {"dm","private"}`, a truthy `chat_id`, and a platform whose `"dm"` really is a paired
conversation — ntfy, raft and a2a all report `chat_type="dm"` for a broadcast topic, a channel and
an agent peer, so posting a sign-in link and code there would publish them.

**It binds the whole install.** The sign-in writes the singleton `providers.nous`, so whoever
approves the code owns this gateway's inference and connectors for every chat it serves. Slash
gating is opt-in (`gateway/slash_access.py`): with no `allow_admin_from` set, every user allowed to
DM the bot can run it. Operators of shared gateways must set it.

The handler returns its ack at once and drains `anon_auth.run_sign_in` on a **private single-worker
executor** (`_login_executor`), never the shared 10-thread gateway pool — the token poll can last
the code's full expiry, and a live worker in the shared pool makes shutdown skip the session store's
close/checkpoint. One attempt per process, stamped with the identity that started it: the same
identity's second `/login` cancels the first (the loser ends with the cancelled copy pushed into its
own chat); a different identity is refused. `task.cancel()` cannot interrupt a blocking poll inside
a worker thread, so shutdown and the replacement both work through `attempt.cancelled`, which the
token poll checks on a ≤1 s tick and once more before the save. A cancelled attempt saves nothing.
A shutdown-cancelled attempt pushes nothing — the task is dying and its adapters may already be
gone. The completion copy carries what the free tier's handoff moved.

On completion the handler **evicts** every cached agent still on `nous/welcome` and clears any
session model override pinned to it. It does not switch agents in place and does not write a model
override: `settle_after_upgrade` already moved `model.default`/`model.base_url` in the config, every
turn re-resolves the config and the credentials, and `_agent_config_signature` already forces a
rebuild when the route changes — so an in-place swap buys no cache warmth and an override would pin
an expiring access token that nothing refreshes.

## Multiplexed agents [#multiplexed-profiles]

With `gateway.multiplex_profiles: true` one process serves the default agent plus every live directory under `profiles/` (`hermes_cli/profiles.py::profiles_to_serve(multiplex=True)`). `os.environ` and module globals hold the **launch** agent's values, so every activity for a secondary binds its scope explicitly — an agent is home + secret scope + terminal scope together:

| Activity | Binding |
|---|---|
| Routed turn | `gateway/run.py::_profile_runtime_scope(home)` via `run_turn.py::_profile_scope_for_source` |
| Agent release / eviction (TTL, LRU, memory pressure) | `gateway/run_agent_cache.py::_run_release_in_profile_scope` |
| Shutdown | `gateway/run_shutdown_session_end.py::_finalize_session_off_loop` |
| Post-turn media delivery | `gateway/platforms/base.py::_media_delivery_scope` |
| Cron tick | `cron/scheduler_provider.py::_profile_cron_scope(home)` (one ticker, agents in sequence) |
| Child processes (`hermes -p X` workers, relay turns, browser drivers) | `terminal_backends/local.py::served_profile_child_env` |
| Background threads | `agent/memory_provider.py::spawn_context_thread` |

Secret reads fail closed (`agent.secret_scope.get_secret` raises `UnscopedSecretError`) only after `set_multiplex_active(True)`, which the gateway, cron, `gateway migrate` and the Desktop/dashboard `serve` backend set. Adapter YAML never reaches `os.environ` under multiplex: `gateway/platforms/_shared.py::apply_yaml_bridge` seeds `PlatformConfig.extra` and skips the environ write under a secondary's scope; gates read through `platform_gate_env`. Shared-ingress platforms (WhatsApp bridge, Relay) run on the default agent only; a secondary that enables one is logged once and stamped into runtime status (`run_adapters.py::_note_unserved_secondary_platform`). Per-agent isolation as the user sees it: [Multi-agent gateways § What is isolated per agent](../user-guide/multi-profile-gateways.md#what-is-isolated-per-profile).

## Mid-run plugin loading

Plugins that load after the adapters connected (install/enable from the CLI, Desktop, dashboard or
`plugins.manage`; a tool-triggered force re-discovery) re-wire their platform handlers without a restart
(#87770). The pieces, all in `gateway/run_plugin_rewire.py`:

- **Discovery listener** — `_start_recover_previous_run` subscribes `PluginManager.on_plugin_loaded` for the
  launch agent and `_load_secondary_profile_config` does so per served agent. The event fires from inside
  `discover_and_load` (never from an RPC) for the newly loaded plugins; the callback hops onto the gateway
  loop with `call_soon_threadsafe`.
- **Idempotent re-wire** — `BasePlatformAdapter.rewire_plugin_handlers()` re-reads
  `get_platform_handler_factories(platform)` and runs only factories not yet wired on the live native
  client (keyed `(plugin, qualname)` because a force reload hands back new function objects). Telegram
  hoists the added handlers ahead of core's catch-alls; Slack also re-registers missing
  `register_slack_action_handler` callbacks once per `AsyncApp`.
- **`reload-plugins` control verb** — other processes (`hermes plugins install`, `hermes serve`) ask the
  running gateway to force-rescan the requested (served) home; the answer carries `plugins`, per-plugin
  `activations` and `adapters_rewired`, so the caller can say "active now" truthfully.
- **Updated platform plugins** — an adapter's build print carries the owning plugin's code revision (a
  digest of its source, equal across reloads of an untouched plugin). The reload reconciles the
  profile's platforms, so a platform plugin whose code changed gets its adapter drained and rebuilt from
  the reloaded module (`platforms_restarted` in the answer) while every other adapter keeps running.
- **Scope limit** — handlers only. Tools and system-prompt sections of a late plugin wait for the next
  session (prompt-cache invariant); portable MCP servers wait for `mcp.reload`. Nothing un-wires on disable.

## Related Docs

- [Session Storage](./session-storage.md)
- [Cron Internals](./cron-internals.md)
- [ACP Internals](./acp-internals.md)
- [Agent Loop Internals](./agent-loop.md)
- [Messaging Gateway (User Guide)](../user-guide/messaging/index.md)
