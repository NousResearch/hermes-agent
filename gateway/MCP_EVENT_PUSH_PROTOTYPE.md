# MCP Events push prototype (client)

This branch tests whether a Hermes gateway consumer can receive and resume draft
MCP Events without an inbound listener. It uses the
[MCP Events design sketch](https://raw.githubusercontent.com/modelcontextprotocol/experimental-ext-triggers-events/main/docs/design-sketch-proposal.md),
not a finalized extension or the SDK's unrelated `subscriptions/listen` method.

## What runs

`tools.mcp.event_stream` opens one long-lived `POST` to the configured Streamable
HTTP MCP endpoint per subscription, with `events/stream` in the JSON-RPC body.
It consumes the POST's SSE response and correlates frames against the request ID.
It does not send `events/subscribe`, open a callback listener, follow redirects,
or use GET/`Last-Event-ID` to resume. Closing the POST cancels the stream.

`gateway.mcp_event_push.run_push_subscription` is the callable consumer. It takes
an authenticated `httpx2.AsyncClient`, the canonical MCP endpoint, negotiated
protocol version and optional session ID, already-approved subscription arguments,
and the last stored cursor. It takes owner-supplied async callbacks:

- `admit(occurrence)` returns true for a durable admission or a known duplicate.
  It receives only the occurrence fields, not transport control metadata.
- `checkpoint(cursor)` persists the new cursor for this profile, server principal
  and subscription. The consumer awaits admission before checkpointing events.
  `None` explicitly clears replay state when the server does not support replay.
- `reconcile()` reads canonical state when an active confirmation reports no replay
  (`cursor: null`) or truncated replay. For a no-replay server, this runs on initial
  connection and every reconnect, before processing later frames or updating the
  checkpoint. Supply it for Guildworks, whose push notifications are wake hints;
  reconcile against `gw_tasks_inbox` (or `gw_for_you`) using the same OAuth principal.

Network loss, silence and transient HTTP failures reopen the POST with the last
checkpoint and a capped backoff. Explicit termination, authorization/rejection,
or invalid frames stop the consumer. A replay gap is logged without payload data.

## Before enabling this in a gateway

This prototype does not change the existing webhook-only subscription tools or
add a startup hook or config key. Production wiring must attach the pump to a
profile-owned, consent-gated subscription lifecycle, reuse the existing MCP
HTTP authentication and capture negotiated session metadata, restart with a fresh
session if it expires, and bind the callbacks to the profile's durable gateway
admission and checkpoint stores and to the canonical state read used for
reconciliation. Persisted dedup must key on the occurrence ID
plus subscription scope; the prototype's bounded in-memory dedup is not durable.
The endpoint must advertise push and implement the draft on its `/mcp` endpoint.
The opt-in Guildworks interoperability test uses its real Node `/mcp` endpoint on
ephemeral loopback with OAuth fixtures. It does not run a gateway or a live agent turn.

## Verify locally

```sh
python3.14 -m pm.build_env --source . --out .venv --group dev --group test
HERMES_PYTHON="$PWD/.venv/bin/python" scripts/run_tests.sh \
  tests/gateway/test_mcp_event_push.py tests/tools/mcp/test_mcp_elicitation_and_events.py --file-retries 0
```

The prototype tests use loopback HTTP with fixture credentials. They verify the
outbound wire protocol and the callback contract, not a production gateway or a
live MCP server.
