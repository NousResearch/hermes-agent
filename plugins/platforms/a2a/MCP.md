# `hermes-delegate` — MCP bridge to Hermes agents

A small **stdio MCP server** that lets an LLM client (Claude Desktop, Cursor, Codex, any MCP
client) hand work to the Hermes agents running on your machine. It is a *thin* client: it owns no
agent loop and holds no state. Every call is translated into [A2A](https://a2a-protocol.org) v1.0
JSON-RPC over HTTP against the Hermes gateway's A2A listener, which does the actual dispatching.

```
LLM client ──MCP/stdio──▶ hermes-delegate ──A2A JSON-RPC/HTTP──▶ hermes gateway (a2a platform)
                                                                    └─▶ profile agents, tools, memory
```

## Requirements

- A Hermes gateway with the `a2a` platform enabled (`plugins/platforms/a2a/`), listening on its
  usual port (`A2A_PORT`, default `9900`). Loopback binding is the default and is enough.
- A gateway that implements the **delegation-session contract** (the sibling
  `feat/a2a-delegation-sessions` work):

  | Contract point | What this client needs |
  |---|---|
  | Discovery | an authenticated `GET /` answering `served_agents: [{slug, name, url, tenant, profile, local, description, capabilities}]`. The Agent Card carries **no** agent list: there is no `agents` member and no extended card. |
  | Sessions | `hermes.session.open` / `hermes.session.close` / `hermes.session.list` |
  | Envelope | `Message.metadata.hermes = {mode, requestId}` on the way in, `Task.metadata.hermes = {mode, expiresAt, ephemeral}` on the way back |
  | Sends | non-blocking: `configuration.blocking=false` |

  A gateway from before that contract is detected on the first call and refused with a clear error
  (see [Older gateways](#older-gateways-pre-contract)) — not half-supported.
- The `mcp` Python **optional extra**: `pip install "hermes-agent[mcp]"` (or run this with the
  Hermes interpreter from a checkout whose venv has that extra installed).

## Run it

```bash
# from the Hermes checkout
python -m hermes_delegate --url http://127.0.0.1:9900

# or, when the package is installed, the console script
hermes-delegate --url http://127.0.0.1:9900
```

It speaks MCP on **stdio** (stdout is the protocol; logs go to stderr).

| Flag | Env var | Meaning |
|---|---|---|
| `--url` | `HERMES_DELEGATE_A2A_URL` | A2A endpoint. Resolution order: `--url`, then `HERMES_DELEGATE_A2A_URL`, then `http://127.0.0.1:$A2A_PORT` when the gateway sets `A2A_PORT`, then `http://127.0.0.1:9900`. |
| `--token-env` | — | Name of the env var holding the bearer token (default `HERMES_DELEGATE_TOKEN`). The token is never a flag value. |
| — | `HERMES_DELEGATE_TOKEN` | Bearer token, matching the gateway's `A2A_BEARER_TOKEN` / `A2A_PEER_TOKENS` entry. Omit it only when the gateway runs in no-token loopback mode. |
| `--allow-insecure` | — | Permit `http://` to a **non-loopback** host. Refused by default, because the token would cross the network in the clear. |
| `--allow-agent-host HOST` | `HERMES_DELEGATE_ALLOW_AGENT_HOSTS` | Also accept served-agent URLs on `HOST` or `HOST:PORT` (repeat the flag; the env var is comma/space separated). Without it, an agent URL must stay on the `--url` origin. |
| `--timeout` | — | Seconds per HTTP round-trip (default 60, clamped to what is left of the ~55s call budget). |
| `--max-result-chars` | — | Truncate tool results past this many characters (default 50000). |
| `-v` / `--verbose` | — | Debug logging on stderr. |

Env vars are used here rather than `config.yaml` because this process is started by an *external*
MCP client that cannot read Hermes config. The token is a secret (`HERMES_DELEGATE_TOKEN`); the URL
is the only behavioural setting.

## Client configuration

### Host clients (Claude Desktop, Cursor, Codex)

On the host the endpoint is loopback, so no `--allow-insecure` is needed. Prefer letting the
gateway's own `A2A_PORT` decide the URL (see the table above) so the config does not carry a port
that drifts: on this box the gateway runs `8787`, not the `9900` default.

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "hermes-delegate": {
      "command": "/path/to/hermes/venv/bin/python",
      "args": ["-m", "hermes_delegate"],
      "cwd": "/path/to/hermes",
      "env": { "HERMES_DELEGATE_TOKEN": "your-a2a-bearer-token", "A2A_PORT": "8787" }
    }
  }
}
```

Cursor (`.cursor/mcp.json`) uses the same `mcpServers` shape. Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.hermes-delegate]
command = "/path/to/hermes/venv/bin/python"
args = ["-m", "hermes_delegate"]
cwd = "/path/to/hermes"
env = { HERMES_DELEGATE_TOKEN = "your-a2a-bearer-token", A2A_PORT = "8787" }
```

`cwd` must be the Hermes checkout so `python -m hermes_delegate` resolves. With the package
installed, drop `cwd` and use the `hermes-delegate` console script as `command` instead. Passing
`--url`/`HERMES_DELEGATE_A2A_URL` explicitly is always allowed and always wins.

### A Docker client

Containers cannot reach the host's `127.0.0.1`, so the gateway must bind a container-reachable
address (`A2A_HOST=0.0.0.0`, token-gated — see *Remote binds* below) and the client addresses it by
**name**, never by a fixed IP (this lab has no static container addressing):

```text
# A container attached to the `hermes-a2a` Docker network:
http://hermes-a2a:8787

# Any other container, with extra_hosts: ["host.docker.internal:host-gateway"]:
http://host.docker.internal:8787
```

`hermes-a2a` is a tiny relay container on a dedicated external network; it forwards `:8787` to
`host.docker.internal:8787`, so the client never needs the host's LAN address. Both URLs use
`http://` against a **non-loopback** host, so the client must pass `--allow-insecure`: the relay
hop stays on a private Docker bridge that has no route off the host, and the request is still
token-authenticated.

```json
{
  "mcpServers": {
    "hermes-delegate": {
      "command": "/path/in/image/venv/bin/python",
      "args": ["-m", "hermes_delegate", "--url", "http://hermes-a2a:8787", "--allow-insecure"],
      "env": { "HERMES_DELEGATE_TOKEN": "that-container-s-a2a-peer-token" }
    }
  }
}
```

Each container gets its **own** peer token in `A2A_PEER_TOKENS` and its own name in
`A2A_TRUSTED_PEERS`; sharing one token makes every container the same peer, which defeats both the
per-peer session cap and `hermes_session_list`.

Served-agent URLs come from `A2A_PUBLIC_URL`, else the request's `Host` header — which is why the
gateway runs with `A2A_PUBLIC_URL` **unset**: a host client (`127.0.0.1`) and a Docker client
(`hermes-a2a`) then each receive same-origin agent URLs, and the client's cross-origin refusal never
fires. Setting `A2A_PUBLIC_URL=http://127.0.0.1:8787` would hand the Docker client an agent URL it
must reject.

## Tools

| Tool | Read-only | What it does |
|---|---|---|
| `hermes_agents()` | ✅ | Agents this credential can delegate to: `slug`, `name`, `description`, `capabilities`. |
| `hermes_delegate(agent, task, session?, request_id?, keep=false, wait_seconds=20)` | | Sends the task non-blocking, then polls until it settles or `wait_seconds` (max 50) elapses. Returns `{task_id, session, state, request_id, mode, expires_at, result?, needs_input?, poll_error?}`. |
| `hermes_task(task_id, agent, wait_seconds=0)` | ✅ | Current state/result of a task, or the question it is waiting on. |
| `hermes_reply(task_id, agent, session, text)` | | Answers an `input-required` task in the same session. The reply is a new task: `answered_task_id` names the one you answered, `task_id` is the new one. |
| `hermes_cancel(task_id, agent)` | | Cancels a running task. |
| `hermes_session_open(agent, ttl_seconds?)` | | Opens a continual session up front; returns the handle. |
| `hermes_session_close(agent, session)` | | Closes a session. |
| `hermes_session_list(agent?)` | ✅ | Lists open sessions (useful to recover a handle). |

### Sessions

The session handle **is** the A2A `contextId`. Hermes keeps the conversation server-side, so the
MCP connection is not the session: the model passes the handle back to continue, and closing the
client loses nothing.

- `hermes_delegate` without `session` → **ephemeral** session; it auto-closes when the task reaches
  a terminal state.
- `keep=true` or an existing `session` → **continual**.
- **`input-required` stays open.** The task is not swept away while the agent waits: it stays
  answerable with `hermes_reply` until you answer it, or until its session expires. A reply is
  addressed by `contextId`, and the gateway mints a new task id for it.
- `mode` and `expires_at` come from the gateway's `Task.metadata.hermes`, so they reflect the
  server's session policy (its `default_mode`/TTL), not what the client asked for.
- Reusing a closed/unknown/foreign handle returns A2A `-32001`; the tool turns that into "that
  session expired or does not exist — start a new one". A per-peer **session cap** refusal comes
  back as the plugin's `ERR_RATE_LIMITED` (`-32051`) and is reported as "session limit reached,
  close idle sessions or retry later".

### Timeouts and retries

Each tool call is bounded to about **55 seconds in total**: every HTTP round-trip is clamped to the
remaining budget, and `wait_seconds` (capped at 50s) can only use what is left of it. Work that
outlives the call keeps running in the gateway; poll with `hermes_task`.

Polling backs off from 0.2s up to 5s, so one task spends roughly 15 requests per 50s — comfortably
inside the gateway's `A2A_RATE_LIMIT` (60 requests/minute per peer IP, shared by everything on the
same address).

A **transient poll failure no longer loses the task.** A flaky `GetTask` is retried with backoff
until the deadline. If polling cannot succeed at all, the call still returns `task_id`,
`request_id` and `session` (the send was already accepted) plus a `poll_error` note, so a client
that sees an error cannot be tempted to re-send the work as a duplicate run.

Each `hermes_delegate` returns a `request_id` (generated when not supplied). Re-sending with the
same `request_id` within 24h returns the **same task** instead of running the work twice — that is
the safe retry path after a client-side timeout.

## Security notes

- The token is only ever sent as `Authorization: Bearer …`. It is never accepted as a CLI flag,
  never logged, and never echoed into tool output; a log filter scrubs it process-wide, and the
  client's `repr` hides it.
- Plain `http://` to a non-loopback host is refused unless `--allow-insecure` is passed.
- **Agent URLs are peer-supplied data.** Every `url` in `served_agents` is validated and must be on
  the same `scheme://host:port` as `--url`; anything else is refused unless its host is named with
  `--allow-agent-host`. Otherwise a compromised or misconfigured gateway could point a delegation
  at any host and have the bearer token sent there.
- **Redirects are never followed.** urllib replays request headers — including `Authorization` — on
  a 3xx, so following one would hand the token to whatever host it names.
- URLs that embed userinfo (`user:password@host`) are refused, and HTTP error bodies echoed back to
  the model are truncated to about 400 characters.
- Discovery reads the agent list only from the authenticated `GET /` (`served_agents`); an
  unauthenticated `GET /` deliberately hides it.

## Remote binds

`A2A_HOST=0.0.0.0` is refused unless a token exists: with no `A2A_BEARER_TOKEN` and no
`A2A_PEER_TOKENS` the adapter overrides the host back to `127.0.0.1` and logs why
(`A2ASecurityContext.resolve_bind_host`). A non-loopback bind with **no** `A2A_TRUSTED_PEERS` fails
closed — every dispatch is refused — because a network-exposed listener without an allow-list is a
misconfiguration, not a feature. Loopback binds keep the old permissive behaviour.

`GET /metrics` is deliberately unauthenticated on every bind (it is a counters snapshot; it carries
no prompts, handles or tokens). `GET /` discloses the served-agent list only to an authenticated
caller, and `POST /` always requires the bearer token.

## Tests

```bash
python -m pytest tests/plugins/test_hermes_delegate_mcp.py -q
```

Live verification after a deploy (read-only; it only probes an already-running gateway):

```bash
A2A_PORT=8787 scripts/a2a/verify-live.sh
# or against the Docker-facing name, with that container's token file:
A2A_URL=http://hermes-a2a:8787 A2A_TOKEN_FILE=./hermes-a2a.token scripts/a2a/verify-live.sh
```

The suite runs against an in-process fake of the gateway's A2A listener (stdlib `http.server` on a
thread) that reproduces the contract's real wire shapes: `served_agents` on `GET /` with
`description`/`capabilities`, no agent list on the card, `Task.metadata.hermes`, `-32051` for a
session-cap refusal, and a new task id for a reply. It finishes with two real stdio runs that launch
the server as a subprocess and drive it with the `mcp` SDK's `ClientSession`; one of them checks
that a slow `hermes_delegate` does not block a `ping`.

## Older gateways (pre-contract)

A gateway built before `feat/a2a-delegation-sessions` has no `hermes.session.*` methods. There is no
compatible degraded mode, and pretending otherwise is actively harmful: such a server *blocks*
`SendMessage` until the agent answers (`A2A_REPLY_TIMEOUT`, 300s by default), so this client's own
timeout would fire, the model would see a bare timeout, and the obvious retry would run the work a
second time.

So `hermes-delegate` **fails fast**. The first tool call probes `hermes.session.list`, and a
JSON-RPC `-32601` becomes a clear error:

> hermes-delegate needs the A2A delegation-session server (hermes.session.open /
> hermes.session.list): this gateway answered … with JSON-RPC -32601, so it is a pre-contract
> build. Point --url at a gateway built from feat/a2a-delegation-sessions (or later) and restart
> this server.

Upgrade the gateway (or point `--url` at one that has the contract) and start over.
