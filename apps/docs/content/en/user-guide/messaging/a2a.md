# A2A (Agent-to-Agent)

[A2A](https://a2a-protocol.org) is the open Agent2Agent protocol (v1.0, stewarded by the Linux Foundation) for communication between independent AI agents. The Hermes A2A plugin works in **both directions**: your agent can call other A2A agents as tools, and other agents can send tasks to your Hermes over HTTP.

It interoperates with any A2A-compliant peer — another Hermes, LangChain, CrewAI, Google ADK agents, or anything built on the official `a2a-sdk`.

## When to use A2A

- **Hermes ↔ Hermes across machines** — let your desktop agent hand tasks to a Hermes on a server, or vice versa, each with its own memory, tools, and credentials.
- **Delegating to specialist agents** — a peer that advertises `web_search`/`research`/`coding` skills on its Agent Card can be discovered and called mid-conversation.
- **Being a callable service** — expose your Hermes so other frameworks' agents can send it tasks.

When you want multiple agents on the **same machine**, prefer [delegation](../features/delegation.md) (in-process subagents) or the [kanban board](../features/kanban.md) (durable multi-agent work queue) — A2A is for crossing process/machine/framework boundaries.

## Enable

```bash
hermes gateway setup      # pick A2A
```

Or in `~/.hermes/config.yaml`:

```yaml
gateway:
  platforms:
    a2a:
      enabled: true
      extra:
        port: 9900
        input_wait_timeout_seconds: 86400
        task_retention_seconds: 86400
```

The outbound client tools ship as the `a2a` toolset, **off by default** — enable it per platform:

```bash
hermes tools enable a2a --platform cli        # CLI/TUI sessions
hermes tools enable a2a --platform telegram   # or any messaging platform
hermes tools enable a2a --platform a2a        # let inbound A2A tasks call peers (agent chaining)
```

The tools are available in every process type — CLI, TUI, gateway, and cron — without the inbound platform needing to be enabled.

## Outbound: calling other agents

With the `a2a` toolset enabled, the agent gets:

| Tool | What it does |
|---|---|
| `a2a_discover(url)` | Fetch and summarize a peer's Agent Card |
| `a2a_call(agent, message, context_id?)` | Send a task, get the reply; multi-turn via `context_id` |
| `a2a_list()` | Configured peers, saved conversations, metrics |
| `a2a_history(context_id)` | Recall a persisted A2A conversation |
| `a2a_orchestrate(capability, message, mode?)` | Fan a task out to every peer advertising a capability (`all` / `first` / `best`) |

Configure known peers in `config.yaml`:

```yaml
a2a_agents:
  researcher:
    url: "http://research-box.local:9900"
    auth: { type: bearer, token: "..." }
    timeout: 120
    capabilities: [web_search, research]
```

Then just ask: *"Ask the researcher agent to summarize today's arXiv postings."* Direct URLs work too — `a2a_call` accepts any A2A endpoint.

## Inbound: being callable

With the platform enabled, Hermes serves:

- **Agent Card** at `GET /.well-known/agent-card.json` (canonical v1.0 path; the legacy `agent.json` also answers) — advertises your agent's name, skills (derived from enabled toolsets), and auth requirements.
- **JSON-RPC 2.0** at `POST /` — canonical v1.0 methods (`SendMessage`, `SendStreamingMessage`, `GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask`, push-notification config CRUD) plus the pre-1.0 path-style aliases (`message/send`, …).
- **SSE streaming** for `SendStreamingMessage`, with spec-correct JSON-RPC-enveloped frames.
- **Push notifications** (webhooks) for long-running tasks, HMAC-SHA256 signed.

Inbound tasks are injected into a **live gateway session** — the same agent, memory, and tools that serve your other channels — and the final reply is returned to the caller as the task result. Conversations are keyed by the A2A `contextId`, so a peer can hold a multi-turn exchange. A caller-supplied `contextId` may contain only ASCII letters, digits, `-` and `_` (UUIDs and the ids this server hands out qualify); any other is rejected.

### Long-running tasks and disconnected clients

`SendMessage` blocks until a terminal or interrupted outcome. To return promptly,
set `params.configuration.returnImmediately` to `true` and use the returned Task
ID with `GetTask`. A healthy `SendStreamingMessage` connection receives an initial
Task (`id` and `contextId`), updates and keepalives until the outcome is available.
Closing that connection does not cancel accepted work or discard its result.
`SubscribeToTask` begins with a current Task snapshot; losing one subscriber does
not affect the task or other subscribers. Use `GetTask` for terminal results:
`SubscribeToTask` rejects subscriptions to terminal tasks with UnsupportedOperation.

`TASK_STATE_INPUT_REQUIRED` ends the current wait with the clarification question.
Continue the same logical task by sending an answer with `message.taskId` and a
fresh `messageId`. `contextId` is inherited when omitted; an explicit value must
match the task exactly. This also supports `TASK_STATE_AUTH_REQUIRED`. A message
carrying only `contextId` starts a new task rather than implicitly resuming one.
Unknown/purged or inaccessible task IDs return TaskNotFound; terminal tasks reject
further messages with UnsupportedOperation. Callers cannot select a new task's ID.
Retries of an accepted continuation message ID observe that attempt while the
task is nonterminal. After terminal completion, use `GetTask` instead of resending.
Old HTTP observers keep their original clarification outcome across continuation.

`CancelTask` wins once against a reply
but does not abort the underlying model turn. Gateway shutdown releases blocking
requests. Results are kept in memory while this process lives; there is no task
restart/resumption guarantee. Full conversation logs persist independently; Task
responses do not promise a complete wire `history`.

Audit/conversation writes use a separate worker drained on ordinary shutdown.
Admission reserves recording capacity for at most 512 executions or outstanding
recordings. Recording a clarification releases its slot; continuation reserves a
distinct slot. Exhaustion explicitly refuses new execution. Canceling an idle
interrupted task needs a recording slot and can return a retryable capacity error;
retry cancellation once recording capacity is available. Expiry under saturation
leaves the task unchanged and retries on later watchdog sweeps or task reads.
Optional
webhooks use two workers with at most 128 outstanding jobs and may be dropped
on overload or shutdown without dropping local records or stored results.
Local same-context tasks execute individually in sequence; canceling a queued
task skips its execution. Continuations count toward the context turn cap; retries
do not. Push configuration survives interruption for later outcomes.

The plugin-local `extra.input_wait_timeout_seconds` cancels abandoned input/auth
waits with an explicit reason, measured from interruption rather than task creation.
Polling does not extend the wait. `extra.task_retention_seconds` purges terminal
results measured from the terminal transition. Both default to **86400 seconds
(24 hours)** and require positive finite values. These are Hermes policy defaults,
not A2A requirements. Retention is also capped at 500 terminal tasks, so count
eviction may remove results sooner. Healthy owned execution survives age and
disconnection; `A2A_REPLY_TIMEOUT` applies to orphaned work without an execution
owner and also supplies the default forwarded-profile reply timeout.

Interoperability is verified against the official Python `a2a-sdk` (card resolution, `SendMessage`, streaming).

## Forwarded agent sessions after the ownership cutover [#forwarded-profile-sessions-after-the-ownership-cutover]

### Known limitation: adapter-to-owner link failure

Inbound HTTP disconnect safety does **not** guarantee recovery from failure of
the adapter's separate connection to a forwarded agent's gateway owner. On an
owner-link timeout or failure, the public task can become `FAILED` while accepted
owner work continues. Explicit same-task continuation cannot reopen that terminal
task. The existing context-only resend using the same stable `messageId` can
reread the owner's admission through a new public task. This retry mechanism is
distinct from same-task continuation and does not provide complete end-to-end
recovery. This remains a known issue; full A2A conformance is not claimed.

Forwarding to another local agent now submits to that agent's gateway owner;
there is no fallback `hermes chat` process writing its session database. New
forwarded conversations retain the exact agent, tenant, authenticated peer and
context ID in their owner binding.

Historical forwarded sessions cannot be identified safely from their titles.
The old adapter used `a2a-{agent}-{sanitized-context}` and omitted peer and tenant
identity. Different contexts such as `ctx/exact` and `ctx-exact`, even from
different peers, could already share one transcript. The conversation JSONL log
also used a lossy filename and did not retain that complete identity. Peer names
inside user-message text are not ownership metadata.

A matching historical title therefore returns `runtime_coordination_required`
rather than attaching a peer to potentially unrelated history or silently
starting a replacement. The historical session ID, title and messages remain
untouched. Generic CLI resume does not bypass this refusal.

**Automatic migration of these historical forwarded sessions is not yet
supported.** Recovery needs an explicit local-owner decision about the exact
session-to-agent/tenant/peer/context binding, particularly for already mixed
transcripts. It also needs an explicit launch-policy decision: historical rows
can retain the model and some model parameters without the complete original
cwd, system prompt or frozen tool/config policy. A title match or current agent
configuration cannot recover information the old writer never stored. There is
currently no supported migration command; do not retitle or edit database rows
to bypass the ownership check.

## Security model

Secure by default; every widening step is explicit:

- **No token ⇒ localhost only.** The server binds `127.0.0.1`. Remote exposure requires a bearer token **and** an explicit `A2A_HOST`. Without a token it also refuses browser-originated POSTs (an `Origin` header, a cross-site `Sec-Fetch-Site`, or a non-JSON `Content-Type`), so a web page open on the same machine cannot send it tasks. Local agents and SDKs that POST JSON are unaffected, as long as on Linux they run as the gateway's OS user or root (see the next item); otherwise configure a token.
- **No token ⇒ your OS user only (Linux).** Every account on the machine can reach `127.0.0.1`, so without a token the server on Linux accepts only connections owned by the OS user running the gateway (or root), and refuses one whose owner it cannot look up. A local reverse proxy that runs under its own account (distribution `nginx`, `caddy`) is refused too: configure `A2A_BEARER_TOKEN` or `A2A_PEER_TOKENS`. macOS and Windows offer no unprivileged way to see who owns a local connection, so there the server still accepts every local caller and logs a warning at startup; on a machine other people log into, configure a token.
- **The gateway allowlists do not apply.** `A2A_ALLOWED_USERS`, `GATEWAY_ALLOWED_USERS` and pairing are not consulted for A2A callers, and the dashboard's Channels check does not describe A2A access. Access is decided by the token settings above and, once a token is set, `A2A_TRUSTED_PEERS` (which `A2A_ALLOW_ALL_USERS=true` overrides); without a token `A2A_TRUSTED_PEERS` is not consulted either. `A2A_ALLOWED_USERS` authorizes nobody. To let a plugin start turns in an A2A conversation, list the caller (the name of its per-peer token, otherwise `ip:<address>`) in `platforms.a2a.extra.allow_from`, or in `GATEWAY_ALLOWED_USERS` if you use that list.
- **Per-peer tokens** — `A2A_PEER_TOKENS="alice:tok1,bob:tok2"` gives each peer its own credential; the authenticated name drives rate limiting, trust, and audit, and owns its tasks and conversations: another peer gets "task not found" from `GetTask`/`CancelTask`/`SubscribeToTask`, sees none of them in `ListTasks`, and a message naming that peer's `contextId` is rejected. Callers on the shared `A2A_BEARER_TOKEN` (or localhost-only mode) share one pool. Conversations logged before ownership was recorded, or while no named peers were configured, have no owner: once named tokens are configured, the first caller to send to one claims it, a shared-token caller included.
- **Prompt-injection filtering** — inbound text is filtered and framed as untrusted peer input. Remote peers cannot invoke operator slash commands.
- **`@` references stay literal** — `@` context references in a peer's text are not expanded: the gateway attaches no file, folder, git or URL content for them.
- **Outbound redaction** — credential-shaped strings (API keys, JWTs, tokens) are scrubbed from replies.
- **Peer calls stay on the configured origin** — a peer's Agent Card may choose the RPC path and tenant on the scheme, host and port of its `a2a_agents` URL. A card that names another origin, including one served from another host after a redirect, is ignored with a warning, and the call goes to the configured URL; point `url:` at the origin the card advertises if that peer's RPC endpoint lives there.
- **Activity counters need the token** — with a token configured, `GET /metrics` answers `401` unless the request sends `Authorization: Bearer <token>`, so a monitor that reads it must send the token. `GET /health` still answers without one, for up/down checks.
- **Audit log** — every exchange appends to `~/.hermes/a2a_audit.jsonl`.
- **Anti-loop** — per-context turn caps stop two agents ping-ponging forever.
- **Peer Agent Card signatures** (A2A v1.0 §8.4) — off until you set `A2A_TRUSTED_SIGNERS` to a JWKS of the public keys you trust. A peer card whose signature does not verify against one of them is refused by `a2a_discover`, `a2a_call` and `a2a_orchestrate`. An attacker who controls the card can also just drop its signature, so set `A2A_REQUIRE_CARD_SIGNATURE=true` to refuse unsigned or unfetchable cards too; without it an unsigned card is still accepted.

## Configuration reference

| Env var | Default | Meaning |
|---|---|---|
| `A2A_PEER_TOKENS` | _(unset)_ | Per-peer credentials `name:token,…` (preferred) |
| `A2A_BEARER_TOKEN` | _(unset)_ | Shared token; identity falls back to caller IP |
| `A2A_HOST` | `127.0.0.1` | Bind host — only widens when a token is set. IPv6 literals such as `::1` or `::` work too, bare or bracketed (`[::1]`) |
| `A2A_PORT` | `9900` | Inbound port |
| `A2A_AGENT_NAME` | hostname-derived | Name on the Agent Card |
| `A2A_PUBLIC_URL` | _(unset)_ | Routable URL advertised on the card (reverse proxies / k8s) |
| `A2A_TRUSTED_PEERS` | _(unset)_ | Allow-list of authenticated identities |
| `A2A_ALLOW_ALL_USERS` | `false` | Allow any authenticated peer (dev only) |
| `A2A_RATE_LIMIT` | `60` | Requests/minute per identity |
| `A2A_MAX_PINGPONG_TURNS` | `5` | Anti-loop turn cap per context (max 20) |
| `A2A_REPLY_TIMEOUT` | `300` | Grace period before orphaned work is marked failed (seconds, clamped to 300–86400); terminal-result retention removes its record later. Also the default forwarded-profile reply timeout. Does not limit healthy local execution or HTTP waits. |
| `A2A_TRUSTED_SIGNERS` | _(unset)_ | JWKS (inline JSON or a file path) of public keys that may sign a peer's Agent Card. When set, a card whose signature does not verify against one of them is refused |
| `A2A_REQUIRE_CARD_SIGNATURE` | `false` | Also refuse a peer whose card is unsigned or cannot be fetched (calls never fall back to the configured URL) |
| `A2A_PUSH_SECRET` | bearer token | HMAC secret for push-notification signing |
| `A2A_ADVERTISED_TOOLSETS` | all registered | Restrict which skills appear on the Agent Card |

Behind a reverse proxy or Kubernetes Service, set `A2A_PUBLIC_URL` (or rely on `X-Forwarded-Host`/`X-Forwarded-Proto`) so the Agent Card advertises a URL peers can actually call back.

## Quick test

```bash
# From another machine / agent:
curl http://your-host:9900/.well-known/agent-card.json

curl -X POST http://your-host:9900/ \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <token>' \
  -d '{"jsonrpc":"2.0","id":1,"method":"SendMessage",
       "params":{"message":{"messageId":"m1","role":"ROLE_USER",
                 "parts":[{"text":"What tools do you have?"}]}}}'
```

## Troubleshooting

- **Peers can't reach the card URL** — the card was advertising your bind address; set `A2A_PUBLIC_URL` to the externally routable URL.
- **`401 Unauthorized`** — token mismatch; check `A2A_PEER_TOKENS`/`A2A_BEARER_TOKEN` on the server and the peer's `auth:` block. Every `A2A_PEER_TOKENS` entry must be `name:token`: a bare token is ignored, and a value with no `name:token` pair refuses every caller unless `A2A_BEARER_TOKEN` is also set (the gateway log has an ERROR saying which).
- **Server won't bind non-localhost** — by design: set a bearer token first, then `A2A_HOST=0.0.0.0`.
- **`403` "Host must be a loopback name…" with no token** — without a token the server answers only requests addressed to a loopback name (`localhost`, `127.x.x.x`, `[::1]`) or the `A2A_PUBLIC_URL` host, so a web page on another hostname that resolves to your machine cannot read the card or the served-agent list. Call it by one of those names, set `A2A_PUBLIC_URL` to the name a local proxy forwards, or configure a token.
- **`403` "caller runs as another OS user" with no token** — on Linux the connection came from an account other than the gateway's (another user, or a reverse proxy running as its own user), or its owner could not be determined (for example `/proc/net/tcp` is unreadable in a sandbox). Configure `A2A_BEARER_TOKEN` or `A2A_PEER_TOKENS` and have the caller send it.
- **`403` "Content-Type must be application/json" with no token** — the POST had a missing or non-JSON `Content-Type` (plain `curl -d` sends a form type); add `-H 'Content-Type: application/json'`.
- **`403` "browser-originated" or "cross-site request refused" with no token** — the request carried an `Origin` header or a cross-site `Sec-Fetch-Site`, which only browsers send. Call it from a local script or SDK, or configure a token.
- **Long tasks** — use `returnImmediately` and poll `GetTask`, or retain the SSE connection. Client/proxy transport deadlines do not cancel local accepted work. `A2A_REPLY_TIMEOUT` does not limit how long accepted local work may run. Forwarded-profile transport failures still report an unverified reply; retry the same message ID and context to retrieve the owner's durable admission rather than submitting a new turn.
