---
sidebar_position: 2
title: "ACP Internals"
description: "How the ACP adapter works: lifecycle, sessions, event bridge, approvals, and tool rendering"
---

# ACP Internals

`hermes acp` is an async JSON-RPC stdio server that shows an editor the sessions of the profile's gateway daemon. The daemon runs the agent, its tools and its MCP servers; the ACP process never builds an `AIAgent`.

Key implementation files:

- `acp_adapter/entry.py`
- `acp_adapter/gateway_server.py`
- `acp_adapter/gateway_reply.py`
- `acp_adapter/gateway_commands.py`
- `acp_adapter/gateway_session_meta.py`
- `acp_adapter/launch_env.py`
- `acp_adapter/catalog.py`
- `acp_adapter/history.py`
- `acp_adapter/permissions.py`
- `acp_adapter/tools.py`
- `acp_adapter/auth.py`

## Boot flow

```text
hermes acp / hermes-acp / python -m acp_adapter
  -> acp_adapter.entry.main()
  -> parse --version / --check / --setup before server startup
  -> load ~/.hermes/.env
  -> configure stderr logging
  -> construct GatewayACPAgent
  -> acp.run_agent(agent, use_unstable_protocol=True)
```

Stdout is reserved for ACP JSON-RPC transport. Human-readable logs go to stderr.

### ACP launch credentials

The ACP viewer can carry a reviewed producer's inherited launch environment to
the owner over the authenticated local control socket, using its one-use
connection ticket. The client name selects a policy in `acp_adapter/launch_env.py`;
the owner independently validates the producer and its environment names.
`buzz-acp` is the first producer: its policy requires `BUZZ_PRIVATE_KEY` and
`BUZZ_RELAY_URL`, permits every other `BUZZ_*` name, and excludes Desktop ownership
stamps and any value that is over 4,096 characters or not UTF-8. Over 16 KB in total,
nothing is handed over. A gateway that a registered client starts never inherits these
names, even then.
Unregistered clients cannot use the handoff to supply arbitrary variables.

The owner binds the values in memory to the ACP session and makes them available
to local terminal subprocesses of turns submitted by that viewer; a sandboxed or remote
terminal backend, a session another client created and a session run by a managed worker
get none. A background delegate or plugin session fork that such a turn starts keeps
them until it ends, also after the turn; the turn that delivers its result has none.
The durable
turn records only a binding identifier. A queued turn whose credentials were
lost in a gateway restart fails rather than using another identity and asks the user
to send the message again. The first admitted turn that carries credentials sets the
session's, and the session refuses new turns that arrive with different values: start a
new session for those.
A gateway from before this handoff runs the turn without the credentials until it
is restarted. The session's ACP toolset and approval behavior stay the same.

### Gateway terminal projection

`acp_adapter/gateway_server.py` waits for the completion of the exact submitted
admission. A cancelled admission returns `stopReason: cancelled`; a failed
admission raises an ACP request error rather than reporting `end_turn`. Ordinary
completion still returns `end_turn`. Cancellation while waiting for the model
suppresses the local `Operation interrupted: waiting for model response` status
message; actual partial assistant text remains visible. Terminal outcomes come
from the gateway's structured execution result, not from assistant prose or a
session-wide cancellation flag.

## Major components

### `GatewayACPAgent`

`acp_adapter/gateway_server.py` implements the ACP agent protocol as a gateway client.

Responsibilities:

- initialize / authenticate
- new/load/resume/fork/list/cancel/close session methods
- prompt submission, waiting for the submitted admission's result
- session model, mode and config option changes
- reconnecting to a restarted gateway and re-attaching the editor's sessions

### Session listing and replay

`acp_adapter/catalog.py` lists stored ACP sessions read-only. On `session/load` and `session/resume`,
`acp_adapter/history.py` turns the stored transcript into `session/update` notifications before the
request is answered.

### Event projection

`GatewayACPAgent` turns the gateway's session events into ACP `session/update` notifications;
`acp_adapter/gateway_reply.py` groups reply text by `messageId` and shows each part once.

Every ACP tool call reaches a terminal status: `tool.complete` closes the call with its own
result (`completed` / `failed`), and anything still open when the turn ends (a denied or blocked
call, an interrupted one) is marked `failed`. Calls are matched by their tool call id, so parallel
calls to the same tool can finish in any order.

### Permission bridge

`acp_adapter/permissions.py` builds the ACP permission request for a gateway approval prompt.

Mapping:

- `allow_once` -> Hermes `once`
- `allow_session` -> Hermes `session`
- `allow_always` -> Hermes `always`
- reject options -> Hermes `deny`

A dismissed card or a lost editor connection is not an answer: the prompt stays open in the gateway,
where another client can still answer it.

### Tool rendering helpers

`acp_adapter/tools.py` maps Hermes tools to ACP tool kinds and builds editor-facing content.

Examples:

- `patch` / `write_file` -> file diffs
- `terminal` -> shell command text
- `read_file` / `search_files` -> text previews
- large results -> truncated text blocks for UI safety

## Session lifecycle

```text
new_session(cwd)
  -> gateway creates the session (source acp, editor cwd, editor MCP servers)

prompt(..., session_id)
  -> slash command? answer it through its gateway verb
  -> otherwise convert the ACP content blocks and stage images
  -> submit the prompt to the gateway
  -> project the turn's events to the editor
  -> return the admission's terminal outcome as stopReason
```

A turn that ends in a terminal failure (provider refusal, non-retryable error, exhausted
retries, interrupt before any reply) is closed by the core loop with a Hermes-authored
assistant row ("Your request was not processed…" / "This turn did not complete…") so the
durable transcript never ends on an open `user` row. Without it the next prompt would be
merged into the failed request and replayed. Context-overflow failures are exempt: their
repair is session rotation, not another row.

### Cancelation

`cancel(session_id)` cancels the prompts this editor submitted, and their response returns
`stop_reason="cancelled"`. A turn another client started keeps running.

### Closing

`session/close` (advertised as `sessionCapabilities.close`) lets the editor close one thread while it
keeps running:

- cancels this editor's work in the thread, detaches its subscription, and cleans local state
- the gateway releases the editor's MCP servers and ends the session row once its queue is idle
  (`end_reason: acp_disconnect`)
- the transcript stays, and a later `session/load` attaches again

### Forking

`fork_session()` asks the gateway to branch the session: the fork keeps the history and gets its own session ID and cwd.

## Provider/auth behavior

ACP does not implement its own auth store.

Instead it reuses Hermes' runtime resolver:

- `acp_adapter/auth.py`
- `hermes_cli/runtime_provider.py`

So ACP advertises and uses the currently configured Hermes provider/credentials. It also always advertises a terminal setup auth method (`hermes-setup`, args `--setup`) so first-run ACP clients can open Hermes' interactive model/provider configuration before starting a normal ACP session.

## Working directory binding

ACP sessions carry an editor cwd.

The gateway keeps that cwd on the session, so file and terminal tools operate relative to the editor workspace.

## Current limitations

- ACP sessions live in the profile's `state.db`, survive restarts and appear in `session_search`
- editor-specific UX varies by ACP client implementation

## Related files

- `tests/acp_adapter/` — ACP test suite
- `tools/toolsets.py` — `hermes-acp` toolset definition
- `hermes_cli/main.py` — `hermes acp` CLI subcommand
- `pyproject.toml` — `[acp]` optional dependency + `hermes-acp` script
