# A2A — Agent-to-Agent protocol for Hermes

Talk to other agents, and let other agents talk to you, over the open
[A2A protocol](https://a2a-protocol.org) **v1.0**. Works with any A2A-compliant
peer (another Hermes, LangChain, CrewAI, Google ADK, OpenClaw, …). Stdlib only —
no `a2a-sdk` dependency.

## Enable

```bash
hermes gateway setup      # pick A2A, or:
```

```yaml
# ~/.hermes/config.yaml
gateway:
  platforms:
    a2a:
      enabled: true
      extra:
        port: 9900

# peers you want to call (outbound):
a2a_agents:
  researcher:
    url: "http://localhost:9999"
    auth: { type: bearer, token: "sk-..." }
    timeout: 120
    capabilities: [web_search, research]
```

## Outbound — call other agents

The agent gets five tools:

- `a2a_discover(url)` — what can this agent do?
- `a2a_call(agent, message, context_id?)` — send it a task, get the reply.
- `a2a_list()` — configured peers, saved conversations, metrics.
- `a2a_history(context_id)` — recall a saved A2A conversation.
- `a2a_orchestrate(capability, message, mode?)` — fan-out a task to every
  peer advertising a capability (`all` / `first` / `best`).

## Inbound — be callable

When the `a2a` platform is enabled, Hermes serves a v1.0 Agent Card at
`http://<host>:<port>/.well-known/agent-card.json` (the legacy
`/.well-known/agent.json` path is also answered for pre-1.0 clients) and
accepts JSON-RPC
`message/send`, `message/stream` (SSE), `tasks/get|list|cancel|subscribe`,
and push notification configs (inline or via
`tasks/pushNotificationConfig/create`). Incoming tasks are injected into your
**live** agent session — the same agent that's talking to you, with full
memory — and the reply is returned over A2A. Completed tasks stay queryable
via `tasks/get`.

## Security

- **No token ⇒ localhost only.** The server binds `127.0.0.1` and refuses to
  widen unless you configure a token *and* set `A2A_HOST`.
  Without a token it also refuses browser-originated POSTs (`Origin`,
  cross-site `Sec-Fetch-Site`, a missing or non-JSON `Content-Type`).
- **No token ⇒ loopback `Host` only.** Every route refuses a `Host` that is
  not a loopback name (`localhost`, `127.x.x.x`, `[::1]`) or the
  `A2A_PUBLIC_URL` host, so a DNS-rebound page cannot reach it. Only set
  `A2A_PUBLIC_URL` to a name you control.
- **Per-peer tokens**: `A2A_PEER_TOKENS="alice:tok1,bob:tok2"` gives each
  remote agent its own credential; that authenticated name (never anything
  in the request body) drives rate limiting, trust, and audit.
- Inbound text — including `/`-prefixed text — is run through
  prompt-injection filters and framed as untrusted peer input; remote peers
  cannot invoke operator slash commands.
- Outbound text is scrubbed of credential-shaped strings.
- **Peer Agent Card signatures** (A2A v1.0 §8.4). A peer's card — its endpoints
  and skills — is attacker-controlled until its signature is checked against a
  key you trust. Configure `A2A_TRUSTED_SIGNERS` (a JWKS) and a card whose
  signature does not verify against one of those keys is refused by
  `a2a_discover` / `a2a_call`, so a card forged under a legitimate `kid` can no
  longer steer a call. Inert until configured. An attacker who controls the
  card can instead drop its signature, so set `A2A_REQUIRE_CARD_SIGNATURE` to
  also reject unsigned or unfetchable peer cards.
- Push callbacks are SSRF-guarded and HMAC-SHA256 signed (`X-A2A-Signature`).
- Every exchange is logged to `~/.hermes/a2a_audit.jsonl`.
- Conversations persist to `~/.hermes/a2a_conversations/` — they survive context
  compaction and restarts (`a2a_history` recalls them).

## Recovering a late reply without sending another job

For a configured, individually authenticated peer that advertises the optional Hermes result-receipt
extension on its local-agent route, `a2a_call` records a request ID **before** sending. If the response
window expires, use `a2a_history(context_id=..., request_id=...)`. This issues only `GetTask` on the
original configured route. Ordinary history stays offline and shows the pending request ID. Once a
terminal is verified, future reads use the sender's journal even if the receiver is offline.

Receipt negotiation is **direct-call only**. `a2a_orchestrate` uses ordinary synchronous
`SendMessage` for `first`, `best` and `all`, even when a peer advertises receipts. Its existing
text-based selection is unchanged: it does not rank receipt guidance, issue a receipt with which
to recover a fan-out job, or automatically retry. Use `a2a_call` directly when a job must be
recoverable; do not resend an uncertain fan-out job as a new direct call.

The per-profile `a2a_conversations/result-receipts.sqlite3` journal contains non-credential route and
request bindings, issue times, dispositions and reply text. Keep it with that profile's private conversation data.
The receiver reserves the request before dispatch; a repeated envelope cannot start another handler.
An eligible direct job for a busy conversation is terminal `REJECTED` **before** it enters the
gateway queue. The running job retains its own binding. If a receiver stops after accepting work,
its replacement settles the receipt only when a process-held journal lock proves that owner is
gone. The terminal failure reports *interruption, effects unknown*; it cannot reconstruct the
reply or authorize resending the job. Still-owned reservations stay `WORKING`/unknown. A new
message is a new job.

Each receipt request carries its sender's issue time (`urn:hermes:a2a:result-receipt:v1:issuedAt`,
integer Unix seconds). A receiver accepts a **new** receipt job only if that time is at most ten
minutes ahead of its own clock and at most 65 minutes old (one hour, plus five minutes for a sender
clock that runs behind). The forward allowance and the age limit are separate settings. A job whose
issue time is missing, not an integer, outside SQLite's signed 64-bit range, more than ten minutes
ahead or too old is terminal `REJECTED` before the journal is written: nothing is stored, charged to
the route's allowance or run, no owner slot is taken, and the reply never repeats the stamp. The
refusals for a stamp that is too far ahead or too old ask you to check both hosts' clocks; keep them
synchronised (NTP). A copy of a request that is already recorded still returns its recorded result,
whatever its stamp.

In this journal each terminal reply can be recovered for seven days. The existing maintenance tick
then clears its text, leaving the original IDs, binding and disposition as a deduplication fence; an
expired read returns no reply artifact. The fence is deleted, at most 64 entries per journal write or
tick, once its text has been cleared for the 75-minute acceptance horizon (the forward allowance plus
the age limit) and its issue time is older than that horizon, so any later copy of its request is
refused by its age. A finished entry therefore lives about seven days and 75 minutes. A busy refusal
holds no result: it is kept for one horizon and deleted one horizon later, about two and a half hours
in all. Both deadlines derive from the horizon, so widening either limit lengthens fences rather than
shortening them.

Deduplication is therefore finite: it covers a request's IDs only while its entry exists. After the
entry is deleted, a copy with its original issue time is refused, but the same IDs with a fresh issue
time would run as a new job (only the authenticated peer can send that, and Hermes never reuses IDs),
and so would a plain send that reuses its message ID. Fresh work always uses new IDs and a new issue
time. Never refresh the stamp of an earlier request or resubmit its IDs to recover an old result; read
it with `a2a_history` instead, and treat an expired or missing result as unknown, not as not run.

An issue-time refusal (missing, invalid, too far ahead or too old) records nothing. It means that
this delivery did not run, but it is not a durable receipt: if a duplicate delivery of the same
request arrives later with an issue time that is acceptable by then, for example after the
receiver's clock has caught up with a sender that was ahead, it may be accepted and run. Do not
resend a refused request and do not treat the refusal as proof that it can never run; fix the clocks
and send new work with new IDs.

An unresolved sender entry (the send's outcome is unknown after a transport or journal failure) stays
`WORKING` and counts toward its route's allowance until `a2a_history(context_id=..., request_id=...)`
resolves it. That call is read-only: it issues `GetTask` on the original route and never sends the
job again. Reconcile within the receiver's seven-day retention. After the receiver has deleted its
entry, history can only answer *unverified*, and the sender entry stays `WORKING` and counted. It is
never deleted, settled or retried automatically, because missing data is not proof that the job did
not run.

Each direction and route can hold 4,096 live entries (active, still recoverable or still fencing). A
full route declines a **new** job before execution and never falls back to an ordinary send; it frees
as entries age out. `WORKING` entries are never deleted for age: owners settle inbound ones, and
outbound ones wait for `a2a_history`. As a sizing estimate, not a rate limit: if every job finishes
promptly and there are no refusals or unresolved entries, each finished entry is live for seven days
plus the horizon (609,300 s), so a route sustains about 4,096 × 86,400 / 609,300 ≈ 580 finished
receipt jobs a day; bursts are fine until the allowance is used. Each busy refusal occupies a slot for
about two and a half hours, each unresolved sender entry until it is resolved, and deletion lags by up
to one maintenance tick and 64 entries per write, so the real figure is lower when those occur.

If the final write fails because the journal is locked, full or briefly unwritable, the receiver
keeps that one terminal in memory and the existing maintenance tick retries it, in order and at
most one failing attempt per tick. Until it lands the job reads `WORKING`; a copy of the request
cannot run it again, and nothing reports success early. At most 64 terminals (8 MiB) wait this
way per process; one that does not fit, or that is still waiting when the process exits, stays
unsettled until a successor proves its owner gone and records *interruption, effects unknown*.

A receipt's text is kept only in this journal. The conversation log and `a2a_audit.jsonl` record
the receipt's task ID, state and length instead of a second copy, so its text is recoverable by
the authorized peer's `GetTask` (and the sender's `a2a_history`) only until it expires. The
journal sets SQLite `secure_delete`, so cleared text and deleted entries are overwritten in the
database file. That does not reach copies outside the file: the rollback journal that SQLite
deletes after each write is not overwritten on disk, a WAL (if an operator enables one) keeps old
pages until a checkpoint, and backups, snapshots and logs written by earlier versions keep what
they captured. Expire or remove those through their own retention; this change edits no existing
log, backup or journal.

Keep the journal and the `a2a_conversations/result-owner-*.lock` files with the profile's private
conversation data, and make cleanup tools exclude them. Deleting the journal deletes duplicate
protection: an exact copy of a recorded request that arrives inside the acceptance window would run
again. A missing lock file is never taken as proof that its owner has gone, so jobs that owner left
unfinished stay `WORKING`/unknown.

The journal has no schema migration. This version creates its own schema and does not convert a
`result-receipts.sqlite3` written by another implementation or by a pre-release of this extension.
Over such a file it refuses every new receipt job before execution (`result reservation refused; do
not resend`), maintenance logs a warning, and the file is left unchanged. Enable this version only on
a profile without such a journal. If one exists, keep it: do not delete or edit it to make receipt
jobs work, because it may be the only record of jobs whose outcome is unknown.

Sender-side transport or journal uncertainty is not a definite refusal: keep the original
`context_id` and `request_id` and consult history. Shared-token/IP, unauthenticated, streaming,
forwarded and older peers retain their prior contract; this does not recover pre-extension
timeouts. There is no new polling service or gateway setting.

## Env vars

| Var | Default | Meaning |
|---|---|---|
| `A2A_PEER_TOKENS` | _(unset)_ | Per-peer credentials `name:token,…` (preferred). |
| `A2A_BEARER_TOKEN` | _(unset)_ | Shared token; identity falls back to caller IP. |
| `A2A_HOST` | `127.0.0.1` | Bind host. Only widens with a token set. |
| `A2A_PORT` | `9900` | Inbound port. |
| `A2A_AGENT_NAME` | hostname-derived | Name on the Agent Card. |
| `A2A_PUBLIC_URL` | _(unset)_ | Routable URL advertised on the card (reverse proxies). |
| `A2A_TRUSTED_PEERS` | _(unset)_ | Allow-list of authenticated identities. Required for a non-loopback bind (with a token set) unless `A2A_ALLOW_ALL_USERS=true`; otherwise dispatch is refused. |
| `A2A_ALLOW_ALL_USERS` | `false` | Allow any authed peer (dev only). |
| `A2A_RATE_LIMIT` | `60` | Requests/minute per identity. |
| `A2A_MAX_PINGPONG_TURNS` | `5` | Anti-loop turn cap per context (max 20). |
| `A2A_REPLY_TIMEOUT` | `300` | Seconds to wait for the agent's reply; the orphan sweep never fails a task before this window (floor 300s) or while a request still waits on it. |
| `A2A_TRUSTED_SIGNERS` | _(unset)_ | JWKS (inline JSON or a path) of public keys that may sign a peer's Agent Card. When set, a card whose signature does not verify against one of these keys is refused. |
| `A2A_REQUIRE_CARD_SIGNATURE` | `false` | Also refuse any peer card that is not signed by a trusted signer. |
| `A2A_PUSH_SECRET` | bearer token | HMAC secret for push signing. |
| `A2A_ADVERTISED_TOOLSETS` | all registered | Restrict skills on the Agent Card. |

See `DESIGN.md` for architecture and the requirement-tracing table.
