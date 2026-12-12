# ADR-001 — A2A delegation sessions

Status: accepted · Scope: `plugins/platforms/a2a` · Supersedes: nothing

## Context

A2A is Hermes' only bidirectional, long-lived, *external* agent surface. Until now
it had no session concept of its own. Inbound continuity was keyed on whatever
`contextId` the caller happened to send:

- A client-chosen `contextId` was used verbatim as the transcript key, so two
  peers that picked the same string shared one `a2a_conversations/*.jsonl`, and
  `a.b` and `ab` collided after sanitising.
- Nothing distinguished "the same conversation, still open" from "a conversation
  that was closed"; a peer could keep a context alive forever.
- Transcripts were written and never pruned.
- There was no idempotency: a client that retried `message/send` after a timeout
  could start a second run of the same work.
- Nothing ever ended the Hermes session a forwarded task had opened.

At the same time the outbound side is being consumed by a second surface — an
MCP adapter for LLM UIs. Two surfaces calling one dispatch core need one
definition of a session, or they will diverge.

This ADR fixes the session model and the wire contract for it. The
implementation lives in `sessions.py` (registry) plus the adapter's send path.

## Decision

**(a) One dispatch core, two transports.** A2A is the engine; the MCP adapter is
a thin client over this contract. Session semantics are defined once, here, and
are transport-independent. An MCP tool call and an A2A `SendMessage` reach the
same registry and the same forwarding path.

**(b) The Hermes session is not tied to a transport session.** The MCP transport
session (`Mcp-Session-Id`) dies on every reconnect and is controlled by the
client's HTTP lifecycle. A delegation session outlives it. The handle below is
the only identity both transports share.

**(c) External callers never write memory directly.** A peer can only cause
work through a run. Ephemeral runs do not write long-term memory by default;
memory extraction is a property of the run, not of a caller's request body.

Three identities, deliberately distinct:

| id | lifetime | owner |
| --- | --- | --- |
| session handle (A2A `contextId`) | until closed/expired | server (`hs_` + `secrets.token_urlsafe(24)`) |
| task id | one run | server |
| request id | client's idempotency key, ≤128 chars | client |

## Session model and lifecycle

A session row lives in a SQLite registry (`a2a_sessions.db`, WAL) under the
active Hermes home, next to the existing A2A state. In-memory structures are
caches only: continuity must survive a gateway restart, so the durable row is
always the authority.

Ownership is the triple **(peer identity, agent route, handle)**. A handle
belonging to another peer or another served agent is reported as *not found*
(`-32001 context not found`), never as a forbidden error — the answer must not
disclose that someone else's session exists. `-32001` is also the code a missing
task reports, and both are spelled the same on purpose: a caller never learns
which of the two it hit.

The per-peer cap is the one refusal with its own code. Exceeding
`max_concurrent_per_peer` answers JSON-RPC `ERR_RATE_LIMITED` (`-32051`) with
message `session limit reached`, on both the send path and
`hermes.session.open`. Every other refusal — unknown, foreign, closed, or
already due — is `-32001`.

Sessions settle terminally: once `closed` or `expired`, nothing in flight for
that session may move it again. Every state write is guarded so a late reply
cannot resurrect a session the reaper or a `close` already settled.

```
open ──► running ──► idle ──► closed
  │         │          │
  └─────────┴──────────┴──► expired ──► purged
```

- `open` — the nominal entry state, no run in flight. The registry records a
  freshly created session as `idle`, which is the state `hermes.session.list`
  reports; `open` names the transition, not a stored value.
- `running` — a task is being produced for it.
- `idle` — no run in flight: a freshly created session, or a continual one that
  reached a terminal state, awaiting the next send.
- `closed` — closed explicitly (`hermes.session.close`) or auto-closed
  (ephemeral, terminal state reached).
- `expired` — reaped by `idle_ttl` or `max_lifetime`.
- `purged` — row and transcripts deleted after retention.

Modes:

- **ephemeral** — a delegation of one piece of work. Closed automatically as
  soon as its task reaches a terminal state, *except* `input-required`, which
  keeps it open until answered or until it idles out. The auto-close waits until
  the session has no other live task: closing cancels whatever is still in
  flight, so a second concurrent run on the same ephemeral session defers the
  close to the last one. Ephemeral sessions are intended to be invisible to
  search and recall; no clean hook exists today (see *Out of scope*), so the
  registry row is authoritative and the marking is deferred.
- **continual** — resumes the same Hermes session on every send until closed or
  expired.

Legacy client-chosen ids (not starting with `hs_`) keep working, namespaced per
peer and treated as continual. `sessions.require_server_handles` refuses them
instead, for deployments that want server-issued handles only.

On close or expire the core, in order: cancels the in-flight run, asks the
gateway to end the Hermes session through its normal end path, and evicts the
in-memory caches and forward locks.

Idempotency entries outlive the session. The common retry is a client whose
ephemeral run already completed and auto-closed; dropping the entry at close
would turn that retry into a second run, which is exactly what the window
exists to prevent. Entries are therefore pruned by `idempotency_window`, not by
closure. Closing a handle that is already closed is idempotent (`{closed:
true}`) for the owner; an unknown or foreign handle stays `-32001`.

A reaper does a lazy expiry check on every access plus a periodic sweep owned
by the adapter's start/stop — no system cron, so an operator never has to
install a unit for correctness.

At startup the manager resets every `running` row to `idle` before serving
traffic. This process owns every live run by definition, so a `running` row at
boot is a leftover from the process that died mid-run; left alone it would pin
the session for `max_lifetime` and count against the per-peer cap. The reset is
what makes `running` mean "in flight" rather than "in flight once, some time
ago".

Stuck work is found by two sweeps that run for different reasons:

- The **task watchdog** fails a task whose reply nobody is producing after the
  reply timeout, but exempts `TASK_STATE_INPUT_REQUIRED`: such a task waits on
  the peer, not on us, so it stays open until the peer answers or until its
  session expires. Expiry cancels it through the session path, which is the
  intended way for a clarification round-trip to end unanswered.
- The **session reaper** only *counts* a `running` session with no live task as
  orphaned — it does not fail it — and only when the row was created since this
  process started, so a previous process's rows are never reported.

Limits (all under `platforms.a2a.sessions`, all env-overridable):

| key | default | meaning |
| --- | --- | --- |
| `idle_ttl` | 2h | no activity ⇒ expire |
| `max_lifetime` | 7d | hard ceiling from creation |
| `max_concurrent_per_peer` | 20 | live sessions per peer |
| `retention_ephemeral` | 7d | keep closed ephemeral rows/transcripts |
| `retention_continual` | 30d | keep closed continual rows/transcripts |
| `idempotency_window` | 24h | request-id replay window |
| `sweep_interval` | 60s | reaper period (floor 5s) |

Audit-log retention is unchanged: closing a session does not rewrite history.

## Wire contract

Frozen — an MCP client is being built against it concurrently.

**Three ids.** Session handle = A2A `contextId`, server-generated
(`hs_` + `secrets.token_urlsafe(24)`). Task id = one run. Request id = client
idempotency key.

**`Message.metadata.hermes`** (optional object):
`{"mode": "ephemeral"|"continual", "requestId": "<str, ≤128 chars>"}`.

**`SendMessage` / `message/send` without `contextId`** — the server creates a
session. `mode` defaults to `ephemeral`. The returned `Task` carries the
`contextId` plus `metadata.hermes = {"mode", "expiresAt" (ISO-8601 UTC),
"ephemeral": bool}`.

**Ephemeral** — closed automatically as soon as its task reaches a terminal
state, except `input-required`, which keeps it open until answered or until it
idles out; the close also waits for the session's last live task. Sending to a
closed handle ⇒ JSON-RPC error `-32001`, message `context not found`.

**Continual** — resumes the same Hermes session on every send until closed or
expired.

**Ownership** — sessions are keyed (peer identity, agent route, contextId). A
contextId owned by another peer or another agent route ⇒ `-32001 context not
found`, never a forbidden error. Existence is not leaked. The per-peer cap is
the one exception, and it says so: `-32051 session limit reached`.

**Legacy ids** — client-chosen `contextId`s not starting with `hs_` are
accepted, namespaced per peer, as mode `continual`; with
`sessions.require_server_handles` true they get `-32001`.

**Idempotency** — the key is `(peer, agent route, requestId)`: two served agents
may legitimately see the same client request id, and a replay is read back
through the route that claimed it. The same key within 24h returns the *existing*
task (same task id, current state) and never starts a second run. The claim is
taken atomically (`INSERT … ON CONFLICT DO NOTHING`) **before** the run is
dispatched, so two concurrent retries cannot both dispatch: the loser answers
the winner's task, and an existing claim inside the window is never overwritten.
A claim older than the window is replaced, so a retry after it runs again.

**Expiry is enforced on access, not only by the sweep.** A send, `close` or
`list` that reaches a session past `expires_at`, or idle past `idle_ttl`, expires
it on the spot through the same path as `reap` (cancel the run, end the Hermes
session, evict caches) and answers `-32001`.

**Owner-scoped internals** — the wire carries the peer's own `contextId`, but
every internal key (the gateway conversation, the turn counter, the pending
reply queue) is derived from the storage key `sha256(peer, agent, handle)`. Two
peers that pick the same legacy id get two conversations and two transcripts.

**Non-blocking** — `configuration.blocking == false` (or `returnImmediately ==
true`) returns the `Task` immediately in `submitted`/`working`. A forwarded
delegation honours this too: the forward runs on a worker and the outcome lands
through the same completion path, so `tasks/get`, `tasks/cancel` and the
ephemeral auto-close behave as they do for a local run. `tasks/get` and
`tasks/cancel` respect ownership.

**Discovery** — an authenticated `GET /` (or any request in localhost-only mode)
returns `served_agents`: one entry per served route, `{slug, name, url, tenant,
profile, local, description, capabilities}`, where `capabilities` is that
route's advertised toolsets. An unauthenticated GET carries the health payload
only — profile and tenant topology is not leaked to a caller that has not
proved who it is. The Agent Card has no `agents` member; this list is how a peer
finds routes, not the card.

**Push-notification configs are peer-owned.** The config RPCs
(`tasks/pushNotificationConfig/{create,get,list,delete}`, plus the inline
`configuration.taskPushNotificationConfig` on a send) resolve their task in the
caller's own scope — agent route, tenant, peer. Another peer's task is
indistinguishable from an unknown one and answers `-32001 task not found`: a
task id is not a capability, and registering a callback on someone else's task
would hand that peer's reply to whoever guessed the id.

**New JSON-RPC methods**, on every served-agent route:

```
hermes.session.open  {mode?, ttlSeconds?} -> {contextId, mode, expiresAt}
hermes.session.close {contextId}          -> {closed: true}
hermes.session.list  {pageSize?, pageToken?} -> {sessions: [{contextId, mode, state,
                                              agent, createdAt, lastActiveAt, expiresAt}],
                                              nextPageToken, totalSize}
```

`state` is one of `open | running | idle | closed | expired`; `list` includes
settled rows, ordered by most recent activity. A freshly created session is
reported `idle` — `open` is vocabulary, not a stored value. `open` defaults to
`continual` when the caller asks for a session by hand, and a requested
`ttlSeconds` is capped at `max_lifetime`. `pageSize` defaults to 100 and is
capped at 100; `pageToken` is an offset, and `nextPageToken` is empty on the
last page.

`list` returns the caller's own sessions on that agent route only. It expires
the caller's own due rows before reading them and never sweeps the registry —
a list must not expire, let alone purge, another peer's sessions. `close` cancels
the in-flight run; an unknown or foreign handle is `-32001`, and closing an
already-closed handle is idempotent (`{closed: true}`).

## Storage and observability

Two tables under `a2a_sessions.db`: `a2a_sessions` (one row per session, keyed
by the owner-scoped storage key, with the wire handle stored alongside, plus
peer, agent route, profile, Hermes session id, mode, state, `created_at`,
`last_active_at`, `expires_at`, `closed_at`) and `a2a_requests` (the
idempotency claims, keyed `(peer, agent route, requestId)`, carrying the winning
task id, its handle and the last state noted for it).

Indexes follow the four access paths the reaper and the send path actually take:
the owner triple for admission and lookup, a unique `(peer, agent, handle)` so
one route cannot hold two rows for one handle, `(state, closed_at)` for retention
purge and `(state, last_active_at)` for idle expiry — without the last two, both
reaper scans degrade to a table scan over every session ever created.
`a2a_requests` is indexed by handle (purge deletes with the session row) and by
task id (state updates on completion).

A pre-ADR `a2a_requests` table is migrated in place at open: its rows are valid
claims that predate agent routes, so they are kept and attributed to the root
route rather than dropped.

`/metrics` exposes session gauges — live sessions per mode and the idle count,
refreshed from one grouped query by the reaper and after each session RPC — and
three counters: expired, purged, orphaned. The counters are folded in by
whichever thread ran the sweep, which in production is the reaper, so a value
cannot be lost with a request's local scope.

Background work — a non-blocking run and a forwarded profile dispatch — runs on
one bounded `ThreadPoolExecutor` per adapter (`A2A_FORWARD_WORKERS`, default 8,
capped at 64), not on a thread per task. Admission is workers + one queued slot
per worker; beyond that a task is refused with an explicit capacity message
instead of growing the backlog, and the refusal is counted. The pool is created
on first use and shut down in `disconnect()`, so an adapter that only answers
synchronously pays for no threads. `/metrics` carries three further series:
`a2a_forwards_active` (running), `a2a_forwards_queued` (admitted, waiting) and
`a2a_forwards_rejected` (refused since start).

**The task result is the final answer, and only that.** A peer parses
`status.message` as the answer, so nothing the gateway adds for human surfaces
may be spliced into it: no reasoning preview, no tool-progress bubble, no
interim message, no runtime footer. The platform therefore registers with the
MINIMAL display tier and with `projects_reasoning=False` on its `PlatformEntry`.
The tier alone is not sufficient — a global `display.show_reasoning: true`
outranks every tier default — so the capability is a hard gate the gateway
consults before it composes the reply.

## One listener per port per process

Under multiplexing one gateway process serves every profile. A profile's
`.env` is not evidence that it should bind an inbound listener: copied from the
default profile it carries *that* profile's `A2A_PORT`, and there is no second
process to hold a second socket. Binding is therefore decided at connect time
against a process-wide registry of `(host, port) → profile` claims:

- a profile whose port is already claimed by a sibling is refused with one INFO
  line and a **non-retryable** fatal error (`port_served_in_process`) — the
  claim is a permanent property of the running process, so retrying it every
  reconnect interval only repeats `[Errno 98]` in the log;
- the claim is made against the port that the socket actually bound (so
  `A2A_PORT=0` behaves), and released on disconnect **only** by the profile that
  made it, so a refused sibling cannot free the winner's port for a third one;
- a profile running its own gateway (`gateway.standalone`, or a single-profile
  process) is not a secondary: env-based enablement keeps working there.

## Consequences

- Continuity, isolation and cleanup stop depending on client behaviour. A
  hostile peer cannot read, hijack or extend another peer's session, and a
  correct client gets exactly-once dispatch for a retried send.
- Two transports share one definition of "session", so the MCP adapter cannot
  drift from A2A.
- The registry is durable: a gateway restart resumes continual sessions instead
  of falling back to a title lookup.
- A turn the gateway *defers* (inbound parked for startup-restore replay) is not
  mistaken for a finished one: the task stays in flight and is answered by the
  replayed turn, or failed at `A2A_REPLY_TIMEOUT` by the sweep if that replay
  never comes. No peer is left holding a WORKING task indefinitely.
- Cost: one SQLite file plus a sweep thread per A2A adapter. Both are bounded
  and local; there is no new daemon, unit or cron entry.
- A2A now has a *closed* state, which the v1.0 Task model has no field for. The
  session state lives in the session object (`hermes.session.*`), not on the
  Task, so no proto-incompatible field is introduced.
- Old transcripts become reachable only through the namespaced path; the reader
  keeps a legacy fallback so history written before this change still answers
  `a2a_history`.

## Out of scope / later phases

- **MCP adapter for LLM UIs** as a thin client over this contract — separate PR.
  It introduces no session semantics of its own.
- **Ending a *forwarded* profile's Hermes session.** Closing a local session
  goes through the gateway's normal end path in-process. A forwarded session
  lives in another profile's gateway, which exposes no end verb today; the
  registry marks it closed and the owner's idle policy retires the row. The
  follow-up is an owner-side `a2a.session.end` RPC, not a subprocess.
- **Ephemeral runs excluded from search and recall.** `session_search` already
  skips rows with `display_kind = 'hidden'`, but an A2A run's rows are written by
  the gateway's forwarding path, which has no per-run flag today. Plumbing one
  through touches the message-write path, so it belongs with the MCP adapter
  work rather than in this change.
- **Cross-profile memory search** for delegation sessions.
- **Remote Streamable-HTTP MCP with OAuth** — the transport, not the model.
- **Per-credential profile and operation scopes plus spend caps** — who a
  credential may reach, and what it may cost, is authorization layered on top of
  this contract.
- **True run abort.** Closing cancels the A2A task and drops its reply; it does
  not abort a tool mid-execution. Documented in `DESIGN.md` already.
