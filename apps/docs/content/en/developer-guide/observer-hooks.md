---
title: "Observer Hooks"
description: "Read-only telemetry contract for plugins: event families, correlation IDs, payload safety"
---

# Hermes Observer Hooks

:::caution[Legacy native API]
`ctx.register_hook` is deprecated for Python plugins. Use `@plugin.on(...)` with the [hook targets](./plugins/sdk/hooks.md); start with the [Python SDK guide](./plugins/sdk-guide.md).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](./plugins/sdk-guide.md#migrate-a-native-plugin). `llm_http_response` has no SDK target yet; if your plugin needs it, [ask for a seam now](./plugins/sdk-guide.md#outside-the-current-sdk).
:::

Hermes observer hooks are the read-only telemetry contract for plugins that
need to reconstruct agent execution without changing runtime behavior. This
contract supports trace, metrics, audit, replay, and export integrations such
as Langfuse, OpenTelemetry-style collectors, and NeMo Relay.

Observer hooks are intentionally backend-neutral. They expose stable lifecycle
events, correlation IDs, sanitized payloads, timing, status, and error fields.
They do not replace Hermes' planner, model providers, memory, tool registry,
approval UX, CLI, gateway behavior, or execution semantics.

Behavior-changing request or execution wrappers are outside this observer
contract. Observer hooks should report what happened; they should not replace
provider requests, tool arguments, or execution callbacks.

Hermes also has a first-party NeMo Relay shared-metrics path. It uses these
lifecycle boundaries directly and does not require enabling an observability
plugin. See [Relay shared metrics](relay-shared-metrics.md).

## Contract

Plugins register observer callbacks from `register(ctx)`:

```python
def register(ctx):
    ctx.register_hook("pre_api_request", on_pre_api_request)
    ctx.register_hook("post_api_request", on_post_api_request)
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    ctx.register_hook("post_tool_call", on_post_tool_call)
```

Every hook callback receives keyword arguments. Plugins should accept
`**kwargs` so additive fields remain backward-compatible:

```python
def on_post_tool_call(**kwargs):
    tool_name = kwargs.get("tool_name")
    status = kwargs.get("status")
    result = kwargs.get("result")
```

The plugin manager injects this field into every hook payload:

```text
telemetry_schema_version = "hermes.observer.v1"
```

Hook callbacks are fail-open. Hermes catches callback exceptions, logs a
warning, and keeps the agent loop running.

Most observer hook return values are ignored. The exceptions are older
behavior-affecting hooks:

| Hook | Return behavior |
| --- | --- |
| `pre_llm_call` | May return a string or `{"context": "..."}` to inject ephemeral context into the current user message, or `{"action": "block", "message": "..."}` to end the turn before any inference request (the message becomes the reply and the prompt is stored as a withheld placeholder; see [Event Hooks](../user-guide/features/hooks.md)). A callback that raises or times out is skipped, so it never blocks. |
| `pre_tool_call` | May return `{"action": "block", "message": "..."}` to block a tool before execution, or `{"action": "modify", "args": {...}}` to transform the tool's input arguments. |
| `transform_tool_result` | May return a replacement tool result string after `post_tool_call`. |
| `transform_llm_output` | May return a replacement final assistant text string. |

Telemetry plugins should treat these behavior-affecting returns as optional
compatibility features, not as observability requirements.

## Correlation IDs

Observer payloads use stable IDs so plugins can join events without relying on
callback order alone.

| Field | Meaning |
| --- | --- |
| `session_id` | Conversation/session identity. |
| `task_id` | Task identity, especially useful for subagents and isolated execution. |
| `turn_id` | User-turn identity shared by API attempts and tool calls in a turn. |
| `api_request_id` | Opaque provider-attempt identity. Do not parse its string format. |
| `api_call_count` | Numeric API attempt count within the agent loop. |
| `tool_call_id` | Provider-supplied tool call ID when available. |
| `parent_session_id` / `child_session_id` | Session link for delegated subagents. |
| `parent_subagent_id` / `child_subagent_id` | Subagent link when available. |
| `parent_turn_id` | Parent turn that spawned delegated work. |

Consumers should prefer explicit fields over parsing compound IDs. In
particular, `api_request_id` is an opaque correlation value.

## Event Families

### Session Lifecycle

Session hooks describe conversation boundaries and resets:

| Hook | When it fires |
| --- | --- |
| `on_session_start` | A brand-new session starts after the system prompt is built. |
| `on_session_end` | A `run_conversation` call ends, including interrupted or incomplete turns. |
| `on_session_finalize` | CLI or gateway tears down an active session identity. |
| `on_session_reset` | CLI or gateway moves from an old session identity to a new one. |
| `on_session_delete` | A session delete or deliberate archive committed (`reason` says which). |

Common fields include `session_id`, `completed`, `interrupted`, `reason`,
`old_session_id`, and `new_session_id` where available.

`on_session_end` is turn/run scoped. It is not necessarily the final lifetime
boundary for a chat identity. Use `on_session_finalize` and `on_session_reset`
for lifecycle cleanup that must happen once per session identity.

Once `pre_llm_call` has been dispatched, `on_session_end` is delivered once even
if an early return (including the native Codex runtime) or an exception bypasses
normal finalization. These fallback notifications preserve the start event's
`session_id`, `task_id`, and `turn_id`. A turn that ends because the provider
kept failing (retries and fallbacks exhausted) reports `failed: true` with the
classified cause as `turn_exit_reason` (for example `server_error`,
`rate_limit`, `billing`). `turn_exit_reason` is `early_return`, `exception`, or
`interrupted` when no more specific result reason exists.

Every `on_session_end` also carries four failure fields, so a hook can act on
the final outcome without stitching together per-attempt `api_request_error`
events:

| Field | Value on a turn that failed on a provider error | Otherwise |
|---|---|---|
| `failure_class` | The error classifier's reason, a closed set (`rate_limit`, `billing`, `auth_permanent`, `server_error`, `overloaded`, `timeout`, `context_overflow`, ...) | `null` |
| `failure_retryable` | The classifier's own retry verdict (`true`/`false`) | `null` |
| `failure_resets_at` | Unix epoch seconds when the provider named a limit reset, else `null` | `null` |
| `failure_attempts` | Failed requests sent on the route that failed last this turn, including retries after a repair, a client rebuild or an auto-recovery wait; a fallback switch starts a new count. Reconnects inside one request (a dropped stream reopened, a non-streaming re-issue after a 5xx) count as that one request | `null` |

A turn that recovers after retries (two 429s, then an answer) has all four
`null`. A turn interrupted while waiting between retries reports
`interrupted: true` and no failure class. A turn that failed for a local reason
(process shutdown, persistence) also leaves them `null`; read
`turn_exit_reason` there. The four failure fields never carry provider response
text.

An exit before `pre_llm_call`, or a persistence-disabled internal fork, does not
produce a synthetic turn-end event. Process termination cannot guarantee delivery.

### Turn-Scoped LLM Hooks

These hooks frame the user turn, not individual provider API attempts:

| Hook | When it fires |
| --- | --- |
| `pre_llm_call` | Before the tool loop begins for a user turn. |
| `post_llm_call` | After the turn completes with final assistant output. |

Common `pre_llm_call` fields include `session_id`, `turn_id`,
`user_message`, `conversation_history`, `is_first_turn`, `model`, `platform`,
and `sender_id`. In a delegated child (`platform="subagent"`), `sender_id` is the
person who asked for it: the sender of the turn that spawned it, or whoever sent
`/review`. A child routed to another profile, and every child it starts, reports
`""`, so one profile's user ID never reaches another profile's plugins. In a chat
several people share, an automatic turn nobody is known to have asked for (a
`/goal` or `/loop` step, a Kanban wake, a `/review` result) also reports `""`.
In a Telegram group that observes unmentioned messages, `sender_id` is the person
who wrote the message. Once a second person steers or redirects a running turn, it
belongs to neither: children it starts after that report `""`, while its own
`pre_llm_call` names the person who opened it.

Common `post_llm_call` fields include `session_id`, `turn_id`,
`user_message`, `assistant_response`, `conversation_history`, `model`, and
`platform`.

Use request-scoped API hooks for LLM span telemetry. Use `pre_llm_call` and
`post_llm_call` for turn-level context, compatibility, and final turn summary.

### Request-Scoped API Hooks

API hooks describe provider attempts inside the agent loop:

| Hook | When it fires |
| --- | --- |
| `pre_api_request` | Immediately before a provider API request. |
| `post_api_request` | After a successful provider response. |
| `api_request_error` | After a failed provider request or retryable error path. |
| `pre_auxiliary_call` | Before each provider attempt of an auxiliary LLM call (titling, compression, MoA, vision, ...). Carries `aux_task`; the `*_api_request` hooks stay main-loop only. |
| `post_auxiliary_call` | After that attempt returns or raises (`error` set on failure). |

`pre_api_request` includes:

- identity: `session_id`, `task_id`, `turn_id`, `api_request_id`
- runtime: `platform`, `model`, `provider`, `base_url`, `api_mode`
- attempt metadata: `api_call_count`, `message_count`, `tool_count`,
  `approx_input_tokens`, `request_char_count`, `max_tokens`
- timing: `started_at`
- sanitized request payload: `request`

`post_api_request` includes the same identity/runtime fields plus:

- `api_duration`, `started_at`, `ended_at`
- `finish_reason`, `message_count`, `response_model`
- `usage`
- `assistant_content_chars`, `assistant_tool_call_count`
- sanitized response payload: `response`
- compatibility object: `assistant_message`

`api_request_error` includes the same identity/runtime fields plus:

- `api_duration`, `started_at`, `ended_at`
- `status_code`, `retry_count`, `max_retries`, `retryable`, `reason`
- structured `error = {"type": ..., "message": ...}`
- sanitized failed request payload: `request`

The sanitized `request`, `response`, and `error` fields are the canonical
observer inputs for new consumers.

### Resolved file write policy

`pre_file_write` is a policy gate, not an observer. A Python plugin registers it to
check `write_file` and both `patch` modes after the native guards, path resolution
and locking, immediately before the write. It receives detached copies of:

- `tool_name`, `args`: the tool and the content arguments it will use. For `patch`, `args.mode` is
  `replace` or `patch` whichever way the model wrote the call, and `args.patch` is the original V4A text;
- `targets`: records with `operation`, `raw_path` and the resolved `path`. Operations are
  `write`, `add`, `update`, `delete`, `move_source` and `move_destination`; every V4A header
  and both ends of a move are included. Write, add and update paths follow symlinks; delete
  and move name the directory entry itself, because that is what they change;
- `namespace="host"`, `task_id`, `session_id`, `turn_id`, `tool_call_id`, and a `write_id` unique to this
  file operation. The turn and tool-call IDs come from the dispatch context, never from the model's
  arguments, and are empty for a direct call outside it.

Return `None` or `{"action": "allow"}` to proceed, `{"action": "block", "message": "reason"}` to veto, or
`{"action": "approve", "message": "reason"}` to ask through the native approval gate, which names the
resolved targets. Any veto wins before anyone is asked. An `approve` may carry an `approval_policy`;
a policy this host does not advertise blocks and never becomes an ordinary approval.

The tool writes with the paths, content and backend it passed to the check, so changing the
callback arguments, the working directory or the selected backend redirects nothing. A malformed
directive, a callback error or timeout, an unresolved target, and a filesystem Hermes cannot name
host paths on (remote and container backends) all block. With no policy registered, nothing changes.

The hook covers these file tools, not shell or code execution, and does not stop another process from
changing the filesystem while a person decides. Its payload may contain private content. Shell hooks
cannot register it.

### Tool Lifecycle

Tool hooks describe individual tool calls:

| Hook | When it fires |
| --- | --- |
| `pre_tool_call` | Before guardrail-approved tool dispatch. |
| `post_tool_call` | After tool dispatch, cancellation, block, or error completion. |
| `transform_tool_result` | After `post_tool_call`, before the result is appended to model context. |

`pre_tool_call` includes `tool_name`, `args`, `task_id`, `session_id`,
`tool_call_id`, `turn_id`, and `api_request_id`.

`post_tool_call` includes the same identity fields plus `result`,
`duration_ms`, `status`, `error_type`, and `error_message`.

`status` is the observer-grade lifecycle outcome. Common values include:

| Status | Meaning |
| --- | --- |
| `ok` | Tool completed normally. |
| `error` | Tool ran and returned or raised an error outcome. |
| `blocked` | A `pre_tool_call` hook blocked execution. |
| `cancelled` | Execution was cancelled before normal completion. |

`post_tool_call` is emitted for blocked and cancelled paths so telemetry
plugins can close spans cleanly.

### Human Input Lifecycle

`on_human_input_request` / `on_human_input_resolved` fire around every point
where the agent blocks for a person: sudo password prompts (`kind="sudo"`),
`clarify` questions (`kind="clarify"`) and approval prompts
(`kind="approval"`) on CLI, TUI/Desktop, ACP and gateway platforms. Fields:
`kind`, `request_id` (shared by the pair), `session_id`, `session_key`,
`platform`, and a force-redacted `prompt`; the resolved hook adds `outcome`.
The typed password or answer is never included. Smart (aux-LLM) approvals do
not fire it. Source: `approval/human_input_hooks.py`.

### Session Prompt Lifecycle

`on_session_prompt` / `on_session_prompt_settled` fire in the gateway when the
session owner opens a prompt that a person answers for a session's viewers
(CLI, Ink TUI, Desktop or a phone app attached to that session), and again
when it stops being open. Unlike `on_human_input_request`, each call carries
the id that answers the prompt:

| `kind` | Opened when the owner | `prompt_id` answers it through |
| --- | --- | --- |
| `approval` | publishes an `approval.request` event | `approval.respond` |
| `clarify` | publishes a `clarify.request` event | `clarify.respond` |
| `sudo`, `secret`, `clarify`, `vault.unlock_prompt`, `vault.code`, `vault.save_login` | writes that server-to-client request frame (`clarify` here is the batch panel) | a response frame with that `srq-` id, or `clarify.lock` |

Window requests a client app answers on its own (`theme.*`, `tour`,
`preview.*`, `window.read`, `terminal.read`, `setup_beat`) and requests that
are never replayed to a reconnecting viewer do not fire, and neither does a
prompt nobody could be asked (no viewer attached).

Fields: `session_id`, `kind`, `prompt_id`, `execution_generation` (the turn's
generation for `approval` / `clarify`, `None` for request frames), and on the
opened hook `params`: a deep copy of what the viewers received, with every
string force-redacted the way `on_human_input_request` redacts `prompt` (even
with `security.redact_secrets: false`). The settled hook adds `reason`: the
`request.cancel` reason for a frame (`resolved`, `timeout`, `interrupted`) or
`settled` for an `approval.settled` / `clarify.settled` event. What the person
typed is never included. Each prompt id gets exactly one opened and one
settled call, in that order.

Calls are queued and run in order on one worker thread, never under the
session's locks, on the agent thread or on the event loop, and always in the
scope of the agent that owns the session, so on a multi-agent gateway only
that agent's plugins see them. A slow callback delays later calls of these
two hooks, nothing else.

Use these hooks when you need to answer or track a specific prompt of a
gateway session (a notification someone answers in place); use
`on_human_input_request` for a surface-neutral "Hermes is waiting on you"
signal, which also covers messaging platforms and the CLI's in-process
prompts but has no answerable id and fires once per `clarify` call. Source:
`gateway/session_prompt_hooks.py`.

### Approval Lifecycle

Approval hooks describe dangerous-command approval prompts:

| Hook | When it fires |
| --- | --- |
| `pre_approval_request` | Before the approval request is shown or sent. |
| `post_approval_response` | After the user responds or the request times out. |

Common fields include `command`, `description`, `pattern_key`,
`pattern_keys`, `session_key`, and `surface`.

`post_approval_response` also includes `choice`, with values such as `once`,
`session`, `always`, `deny`, `timeout`, and `cancelled` (nobody answered: the prompt
was withdrawn — turn interrupted or ended — or never reached the user on the CLI).

Approval hooks are observer-only. Plugins cannot pre-answer or veto approvals
from these hooks. To prevent a tool from reaching approval, use
`pre_tool_call` blocking.

### Subagent Lifecycle

Subagent hooks describe delegated child-agent work:

| Hook | When it fires |
| --- | --- |
| `subagent_start` | A delegated child agent is created. |
| `subagent_stop` | A delegated child agent returns or fails. |

`subagent_start` fields include `parent_session_id`, `parent_turn_id`,
`parent_subagent_id`, `child_session_id`, `child_subagent_id`, `child_role`,
`child_goal`, and `sender_id` (the messaging user who asked for the child, or
`""`). The hook fires in the launching profile, so it keeps the real sender even
when the child runs in another profile.

`subagent_stop` fields include parent/child session IDs, role/status fields,
`child_summary`, `duration_ms`, and a metadata-only `tool_call_history`. Each
history entry contains the tool name, argument names, bounded side-effect
targets, input/output byte counts, and outcome. URL query strings and fragments
are removed; raw arguments, prompts, commands, contents, headers, and results
are intentionally excluded.

Observers can use these hooks to model nested trajectories while keeping child
agent execution linked to the parent turn that spawned it.

## Payload Safety

Observer payloads are designed for telemetry consumers, not raw object access.
New consumers should use the sanitized API payloads:

- `pre_api_request.request`
- `post_api_request.response`
- `api_request_error.request`
- `api_request_error.error`

Sanitization converts provider objects to JSON-compatible structures, bounds
large payloads, redacts sensitive keys, and avoids exposing raw response
objects in sanitized fields.

Legacy compatibility fields such as `request_messages`, `conversation_history`,
and `assistant_message` may still be present for existing plugins. New
observability consumers should prefer the sanitized payloads.

## Performance

The default uninstrumented path should stay cheap. Expensive request/response
payload construction is gated behind `has_hook(...)`, so Hermes only builds
sanitized API telemetry payloads when at least one plugin registered the
relevant hook.

Plugin authors should preserve this property:

- Register only hooks the plugin actually consumes.
- Avoid deep-copying or re-sanitizing already sanitized payloads.
- Keep hook callbacks fast and fail-open.
- Offload network export or batch writes when practical.

## Writing An Observer Plugin

Minimal observer plugin:

```python
def register(ctx):
    ctx.register_hook("pre_api_request", on_pre_api_request)
    ctx.register_hook("post_api_request", on_post_api_request)
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    ctx.register_hook("post_tool_call", on_post_tool_call)


def on_pre_api_request(**kwargs):
    start_llm_span(
        request_id=kwargs.get("api_request_id"),
        turn_id=kwargs.get("turn_id"),
        request=kwargs.get("request"),
        model=kwargs.get("model"),
    )


def on_post_api_request(**kwargs):
    finish_llm_span(
        request_id=kwargs.get("api_request_id"),
        response=kwargs.get("response"),
        usage=kwargs.get("usage"),
        duration=kwargs.get("api_duration"),
    )


def on_pre_tool_call(**kwargs):
    start_tool_span(
        call_id=kwargs.get("tool_call_id"),
        name=kwargs.get("tool_name"),
        args=kwargs.get("args"),
    )


def on_post_tool_call(**kwargs):
    finish_tool_span(
        call_id=kwargs.get("tool_call_id"),
        result=kwargs.get("result"),
        status=kwargs.get("status"),
        duration_ms=kwargs.get("duration_ms"),
    )
```

Use `session_id`, `turn_id`, `api_request_id`, and `tool_call_id` for span
correlation. Use subagent and approval hooks when the export format supports
nested agent work or security lifecycle events.

## Existing Consumers

The official [Langfuse catalog plugin](https://github.com/NousResearch/hermes-official-plugins/tree/main/langfuse) demonstrates direct hook-based
observability for turns, provider requests, and tool calls.

The native NeMo Relay SDK integration maps Hermes session, turn, LLM, and tool
lifecycles to Relay. Relay's discovered user and system configuration, or an
explicit file selected with `HERMES_NEMO_RELAY_PLUGINS_TOML`, can add
[ATOF, ATIF, or OTEL](https://docs.nvidia.com/nemo/relay/configure-plugins/observability/about)
exporters and execution middleware; see
[Relay shared metrics](relay-shared-metrics.md).
