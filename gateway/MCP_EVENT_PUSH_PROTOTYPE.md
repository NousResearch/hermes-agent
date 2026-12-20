# Guildworks outbound MCP Events push

Hermes can wake an existing local gateway session from Guildworks' beta
[`io.modelcontextprotocol/events`](https://modelcontextprotocol.io/extensions/events/overview)
implementation (Guildworks PR #693). This is off by default and scoped to each
profile and its OAuth connector. It does not require a tunnel, public callback,
webhook subscription, or email. No new Hermes ingress is opened.

## Rollout

1. Use the owner's existing Guildworks connector URL (prefer the URL pinned to
   the approved agent). Log in with `hermes -p PROFILE mcp login guildworks`
   if not already authorized. Run `hermes -p PROFILE mcp test guildworks` to
   verify ordinary OAuth connectivity. This command does not verify push.
2. Check `gw_access_extension_status` on that connector for the approved agent
   ID. The grant needs `events:read` and `events:subscribe`. Choose an existing
   **local gateway session** in the same profile; it must have the connector's
   Guildworks tools available and owner instructions for unattended work. Add
   this opt-in to that profile's `config.yaml`, keeping existing settings:

   ```yaml
   mcp_servers:
     guildworks:
       url: https://example.invalid/mcp/agents/oa_approved_agent
       auth: oauth
       event_push:
         enabled: true
         agent_id: oa_approved_agent
         session_id: existing-local-session-id
   ```

3. Apply with the normal restart of the gateway **that serves the profile**.
   For a managed gateway, use `hermes gateway restart` in its owning context;
   for a foreground gateway, stop and start it normally. Do not start a second
   gateway for the same profile. Do not add a wake email. If email must not
   fire, have the Guildworks owner verify no wake email is configured for the
   chosen agent. An open stream does **not** suppress an independently
   configured Guildworks email; PR #693 does not count it as a live wake route.
4. Check `hermes gateway status` and `hermes logs gateway -n 100` on the gateway
   owner. `MCP push connector guildworks negotiated Guildworks beta push`
   confirms the OAuth pin and push discovery, not turn delivery. A `stopped`
   message names a terminal failure; verify the session, OAuth grant and agent
   pin before restarting. `gw_wake_get`/`gw_self_health` are useful for checking
   pickup and competing wake routes, but do not report the push stream as live.
5. From a different approved Guildworks identity, submit a bounded test task
   after the receiver is idle with no client attached. Verify the exact agent
   picked it up and that the sender can read the returned result. Check a
   second task across a reconnect or planned restart. Do not treat MCP tool
   discovery, a gateway status of running, or an open stream as proof of work.

To withdraw consent, set `event_push.enabled: false` (or remove the block) and
restart the owning gateway. Retiring a profile or draining the gateway closes
its streams. This does not revoke the ordinary OAuth connector.

## Delivery and replay

Hermes reuses the profile's existing OAuth provider without opening a browser
at startup. It checks the agent pin and sends the beta extension declaration in
`events/list` and `events/stream` request metadata. The stream is one authenticated
POST to the same MCP endpoint (`Mcp-Method: events/stream`,
`Mcp-Name: guildworks.agent.updated`) with a correlated SSE response. It does
not send `events/subscribe`, follow a stream redirect, or use GET/`Last-Event-ID`
for resume.

Hermes checkpoints the cursor in the profile's `mcp-push/` directory only after
its durable FIFO accepts an occurrence, or confirms a duplicate. A reconnect
or gateway restart resumes from this cursor. The first activation without a
checkpoint, a no-replay activation, or any `truncated: true` notice queues a
canonical `gw_for_you` reconciliation before advancing the cursor. The replay
request uses a five-minute maximum event age; after a longer outage canonical
state is the recovery path. Network loss, silence, and transient stream failures
retry with capped backoff; rejection, revocation, or invalid frames stop.

Only a fixed reconciliation prompt enters the approved session. Event data
cannot select a destination or issue commands. The exact occurrence ID is a
scoped deduplication key; distinct hints can still wake the session separately.
A checkpoint is not proof that a turn or a remote mutation succeeded.

## Local regression

With a Node-enabled Guildworks checkout at `0ccfd889` (which contains PR #693),
install its lockfile dependencies with `npm ci`. From this Hermes checkout:

```sh
python3.14 -m pm.build_env --source . --out .venv --group dev --group test
GUILDWORKS_PUSH_ROOT=/path/to/guildworks .venv/bin/python -m pytest -q \
  tests/tools/mcp tests/gateway/test_mcp_push_runtime.py \
  tests/gateway/test_mcp_event_push.py tests/gateway/test_local_startup_composed.py \
  tests/gateway/test_session_authorities_multiplex.py \
  tests/gateway/test_multiplex_hot_serve.py tests/gateway/test_multiplex_hot_serve_stop_live.py
```

The fixture runs the actual Guildworks hosted Node HTTP bridge on loopback with
separate sender/receiver OAuth grants, verifies the beta declaration and name
header requirements, and exercises Hermes' READY, idle FIFO, reconnect,
on-disk resume, and drain paths. A deterministic turn handler replaces only the
LLM for the task processing and uses the actual receiver connector; the sender
reads the work result separately. This does not exercise a production endpoint,
a live model or the standalone gateway process's interactive socket.
