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
        input_wait_timeout_seconds: 86400
        task_retention_seconds: 86400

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

### Send, retrieve, and continue tasks

Send a task and receive its ID immediately:

```bash
curl http://localhost:9900/ -H 'Content-Type: application/json' -d '{
  "jsonrpc": "2.0", "id": 1, "method": "SendMessage",
  "params": {
    "message": {"role": "ROLE_USER", "messageId": "request-1", "parts": [{"text": "Research this topic"}]},
    "configuration": {"returnImmediately": true}
  }
}'
```

Save `result.task.id` and `result.task.contextId`. Use the returned task ID to
check progress or retrieve the result:

```bash
curl http://localhost:9900/ -H 'Content-Type: application/json' -d '{
  "jsonrpc": "2.0", "id": 2, "method": "GetTask",
  "params": {"id": "<task-id>"}
}'
```

If the task asks for input (`TASK_STATE_INPUT_REQUIRED` or
`TASK_STATE_AUTH_REQUIRED`), answer with its `taskId` and a fresh `messageId`:

```bash
curl http://localhost:9900/ -H 'Content-Type: application/json' -d '{
  "jsonrpc": "2.0", "id": 3, "method": "SendMessage",
  "params": {"message": {
    "role": "ROLE_USER", "messageId": "request-2", "taskId": "<task-id>",
    "parts": [{"text": "Focus on the Python implementation"}]
  }}
}'
```

- Without `returnImmediately`, `SendMessage` waits for a result or request for input.
- Use `SendStreamingMessage` for live updates; save the IDs from its first Task event.
  A disconnected client does not cancel accepted work. Use `SubscribeToTask` for
  a nonterminal task and `GetTask` to retrieve a terminal result.
- A `taskId` continues that interrupted task; `contextId` alone starts a new task
  in the conversation. If both are sent, they must match. Finished tasks cannot restart.
- Use `CancelTask` with `params.id` to cancel a task; this does not guarantee that
  already-running tools stop. Retry requests refused for temporary capacity limits.
- `extra.input_wait_timeout_seconds` cancels unanswered input/auth waits (default
  24 hours). Polling does not extend this deadline.
- `extra.task_retention_seconds` removes terminal results after 24 hours by default;
  retention quotas may remove them sooner. Task IDs do not survive a Hermes restart.
  Neither setting limits healthy running work.

For authenticated servers, add `-H 'Authorization: Bearer <token>'` to each request.
Forwarding to another Hermes profile has additional recovery limits; see
[DESIGN.md](DESIGN.md#forwarded-owner-link-failure-limitation).

## Security

- **No token ⇒ localhost only.** The server binds `127.0.0.1` and refuses to
  widen unless you configure a token *and* set `A2A_HOST`.
  Without a token it also refuses browser-originated POSTs (`Origin`,
  cross-site `Sec-Fetch-Site`, a missing or non-JSON `Content-Type`).
- **No token ⇒ your OS user only, on Linux.** On Linux the server accepts
  only connections owned by the OS user running the gateway (or root). macOS
  and Windows have no unprivileged way to see who owns a local connection, so
  there every local account can send tasks and the server logs a warning at
  startup: on a machine other people log into, configure a token.
- **The gateway allowlists do not apply.** `A2A_ALLOWED_USERS`,
  `GATEWAY_ALLOWED_USERS` and pairing are not consulted for A2A callers.
  Access is decided by the token settings and, once a token is set,
  `A2A_TRUSTED_PEERS` (which `A2A_ALLOW_ALL_USERS=true` overrides).
  `A2A_ALLOWED_USERS` authorizes nobody. To let a plugin start turns in an
  A2A conversation, list the caller (the name of its per-peer token, otherwise
  `ip:<address>`) in `platforms.a2a.extra.allow_from`, or in
  `GATEWAY_ALLOWED_USERS` if you use that list.
- **No token ⇒ loopback `Host` only.** Every route refuses a `Host` that is
  not a loopback name (`localhost`, `127.x.x.x`, `[::1]`) or the
  `A2A_PUBLIC_URL` host, so a DNS-rebound page cannot reach it. Only set
  `A2A_PUBLIC_URL` to a name you control.
- **Per-peer tokens**: `A2A_PEER_TOKENS="alice:tok1,bob:tok2"` gives each
  remote agent its own credential; that authenticated name (never anything
  in the request body) drives rate limiting, trust, and audit, and owns its
  tasks and contexts: other peers cannot read, list, cancel, subscribe to or
  continue them. Shared-token and localhost callers share one pool.
  Conversations logged before this ownership existed, or while no named
  peers were configured, have no owner: once named tokens are configured,
  the first caller to send to one claims it, a shared-token caller included.
- **Peer quotas per adapter:** each named peer can have 32 unfinished tasks
  (including tasks waiting for input), 100 retained terminal results, and 16
  open `SubscribeToTask` streams. Continuing an interrupted task reuses its
  task slot. A new send requires capacity even when the destination profile
  recognizes it as a retry of an earlier admission. The adapter caps all
  callers combined, including the shared pool, at 512 unfinished tasks, 500
  terminal results, and 128 open subscriptions. At the retention caps, the
  oldest results of the over-cap peer are removed first; at the total cap,
  eviction takes the oldest result from the owner with the most results.
  Task admission and subscriptions at capacity return `ERR_RATE_LIMITED`.
  Another peer's task still looks like a missing task. These quotas do not isolate shared HTTP threads,
  sends, completion recording, or push queues.
- Inbound text — including `/`-prefixed text — is run through
  prompt-injection filters and framed as untrusted peer input; remote peers
  cannot invoke operator slash commands, and `@` context references in their
  text stay literal (nothing from this host is attached for them).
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
| `A2A_REPLY_TIMEOUT` | `300` | Grace period before orphaned work is marked failed (seconds, clamped to 300–86400); also the default forwarded-profile reply timeout. Does not limit healthy local execution or HTTP waits. |
| `A2A_TRUSTED_SIGNERS` | _(unset)_ | JWKS (inline JSON or a path) of public keys that may sign a peer's Agent Card. When set, a card whose signature does not verify against one of these keys is refused. |
| `A2A_REQUIRE_CARD_SIGNATURE` | `false` | Also refuse any peer card that is not signed by a trusted signer. |
| `A2A_PUSH_SECRET` | bearer token | HMAC secret for push signing. |
| `A2A_ADVERTISED_TOOLSETS` | all registered | Restrict skills on the Agent Card. |

See [DESIGN.md](DESIGN.md) for architecture, lifecycle internals, and protocol compatibility notes.
