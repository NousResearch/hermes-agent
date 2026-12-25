---
title: Public Subagent Lifecycle API
sidebar_label: Subagent lifecycle API
---

# Public Subagent Lifecycle API

Plugins can launch and supervise fresh Hermes child sessions without importing
`agent.subagents.spawn`, gateway internals, TUI state, or `AIAgent` fields.
The service resolves its parent from the current agent turn, so it works in
CLI, gateway, non-interactive, and kanban-worker sessions. Launching outside an
active agent turn fails closed with `No active Hermes parent session`.
The facade also works when a plugin runs under `plugins.isolation: host`.

Requests accept `goal`, `context`, `role`, `model`, `provider`, `allowed_toolsets`,
`blocked_tools`, `working_directory`, `parent_session_id`, `correlation_id`,
`metadata`, `timeout_seconds` and `exact_toolsets`, subject to the restrictions below. With
`exact_toolsets=True` (it needs a non-empty `allowed_toolsets`) the child gets exactly those toolsets,
narrowed to the parent's, as a leaf: no inherited set, no parent MCP toolsets, no `delegation`; a list the
parent cannot grant at all is refused. Use it when you showed that list to the user as the child's scope.

```python
from agent.subagent_lifecycle import SubagentLaunchRequest

def launch_review(ctx):
    # Call from a plugin tool or hook while an agent turn is active.
    service = ctx.subagent_lifecycle
    handle = service.launch(SubagentLaunchRequest(
        goal="Review this change for regressions.",
        context="Only inspect the supplied repository.",
        role="leaf",
        correlation_id="review-42",
        allowed_toolsets=("file",),
    ))
    # Persist handle.to_dict() if desired.
    if service.wait(handle, timeout_seconds=2).timed_out:
        return handle.to_dict()
    return service.result(handle)
```

`SubagentHandle` is serializable and carries a versioned, opaque capability.
Requests and handles may also arrive as mappings, including plugin-host wire records.
Pass a handle back to `status`, `wait`, `cancel`, `steer`, `result`, or `reconnect`; malformed
or forged handles return `UNKNOWN`/`UNKNOWN_HANDLE` and cannot access a child.

`steer(handle, text)` queues text for the child's next iteration boundary and
returns `True` while the child accepts steering. It returns `False` for empty
text, unknown or forged handles, handles owned by another parent session, or a
child that has finished or stopped accepting steering.

The stable states are `PENDING`, `STARTING`, `RUNNING`, `SUCCEEDED`, `FAILED`,
`INTERRUPTED`, `CANCEL_REQUESTED`, `CANCELLED`, and `UNKNOWN`.

`cancel(handle, reason=...)` is cooperative: it asks the child agent to
interrupt at its next safe boundary and returns `CANCEL_REQUESTED`; it never
claims completion until `wait` or `result` observes a terminal state. Terminal
results are immutable, idempotent, bounded to 32k characters, omit transcripts
and hidden reasoning, and include a stable result hash. `usage_metadata` carries the child's
`api_calls`, `cost_usd` and `cost_status` (`cost_usd` is `None` when the route reports no price), so a
caller can enforce its own spend ceiling between launches. It also names the `provider` and `model` the child
ended on (`None` when it timed out or crashed), with `fallback_activated: True` when a fallback provider took over
during its turn.

`interrupt_reason()` returns why the calling tool call was interrupted (`/stop`, or the tool deadline giving
up on it), else `None`. A tool that supervises children calls it on its handler thread while it waits, then
cancels and joins them, so no child keeps working after its caller was told the call failed.

`resume(handle, message, *, wait=True)` runs `message` as the next turn of a finished child's own
conversation. The turn is tracked on the same handle: while it runs `status` reports `RUNNING`, `wait`
blocks, `cancel` interrupts it and `steer` reaches it; afterwards `result` returns the new turn's result (a
result object you already hold is never modified). `wait=True` blocks and returns that result; `wait=False`
returns at once with a not-ready result. The child
keeps its id, saved transcript, toolsets, route and working directory; it is the same rebuild
`delegate_task` uses for `action='continue'`. When the child cannot be continued (still running, no longer
retained, its route now resolving to a different endpoint, a one-shot or managed-worker session, the spawn
pause or depth limit), nothing runs and that turn's result is `FAILED` with
`error_classification="RESUME_REFUSED"` and the reason in `error_message`.

This API is lifecycle-managed asynchronous execution. Child construction and
completion use the same host-owned path as `delegate_task`, including parent
tool-resolution restoration, memory notification, serialized `subagent_stop`
hooks, resource cleanup, and child-cost rollup. It does not change the
`delegate_task` tool, batch delegation, or its gateway/TUI display.
The initial implementation retains metadata and terminal results in-process for
one hour.
After a process restart, `reconnect` returns `RECONNECT_UNAVAILABLE` and never
starts a replacement child. Running Python threads also cannot survive process
exit; callers must treat those handles as interrupted by process exit.

Requests are fail-closed: goal/context/metadata sizes are capped, unknown or
parent-broadening toolsets are rejected (plugin-registered toolsets count as
known), and per-tool blocks, working-directory overrides, and per-launch
timeouts are explicitly rejected until Hermes can
support them without weakening isolation. Use `allowed_toolsets` to narrow a
child; Hermes's existing unsafe-tool block remains enforced.

## Routing

Children follow the `delegation` config (`provider`, `model`, `base_url`,
`api_key`, `api_mode`, `request_overrides`) exactly as `delegate_task` children do.
The request's `model` overrides the configured model. Its optional `provider`
names a configured provider for this launch, with precedence request >
delegation config > parent; the selected provider supplies its own credential
bundle. An unresolvable provider raises `SubagentLifecycleError` before launch.
Core does not expose `provider` to the model: the plugin chooses it, for example
from operator config.

The lifecycle API does not consult `delegation.backend`: the plugin that launches a child already chooses
its route. To change how `delegate_task` routes the model's subagents, write a
[delegation provider plugin](delegation-provider-plugin.md).
