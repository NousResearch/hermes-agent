---
sidebar_position: 9
title: "Tools Runtime"
description: "Runtime behavior of the tool registry, toolsets, dispatch, and terminal environments"
---

# Tools Runtime

Hermes tools are self-registering functions grouped into toolsets and executed through a central registry/dispatch system.

Primary files:

- `tools/registry.py`
- `tools/schemas.py`
- `tools/calls.py`
- `tools/toolsets.py`
- `agent/tool_executor.py`
- `approval/gate.py`
- `tools/terminal_tool.py`
- `terminal_backends/*`

## Tool registration model

Each tool module calls `registry.register(...)` at import time.

`tools/schemas.py` is responsible for importing/discovering tool modules and building the schema list used by the model; `tools/calls.py` runs one tool call.

### How `registry.register()` works

A self-registering tool module typically calls `registry.register()` at module level. This example shows a subset of the arguments.

```python
registry.register(
    name="terminal",               # Unique tool name (used in API schemas)
    toolset="terminal",            # Toolset this tool belongs to
    schema={...},                  # Model-facing schema (description, parameters)
    handler=handle_terminal,       # The function that executes when the tool is called
    check_fn=check_terminal,       # Optional: returns True/False for availability
    requires_env=["SOME_VAR"],     # Optional: env vars needed (for UI display)
    is_async=False,                # Whether the handler is an async coroutine
    description="Run commands",    # Optional ToolEntry registry metadata
    emoji="💻",                    # Emoji for spinner/progress display
    max_result_size_chars=None,    # Optional per-tool result budget
    dynamic_schema_overrides=None, # Callable returning runtime schema fields
    override=False,                # Request an explicit override when needed
)
```

Successful registrations store a `ToolEntry` by name in the global registry or a scoped overlay. Within the same registry scope, re-registering a name in the same toolset replaces the entry, as on an MCP refresh.

A registration that would shadow an existing tool from a **different** toolset is rejected (with an error log) unless the caller passes `override=True`; plugin overrides of built-in tools additionally require the operator opt-in `plugins.entries.<plugin_id>.allow_tool_override: true` in `config.yaml`. The same opt-in applies to other cross-toolset plugin overrides. Rejected registrations preserve the existing entry, even when both toolsets are MCP toolsets.

Before comparing toolsets, the registry checks whether a scoped plugin would shadow a global name with no entry yet in that scope. Even for the same toolset, this requires both `override=True` and the operator opt-in. Without the flag, the registry logs an error and keeps the global entry. An unauthorized plugin override raises `PermissionError`.

`schema["description"]` is the authoritative model-facing description. The separate `description=` argument populates `ToolEntry.description`; when it is omitted, the registry metadata falls back to the schema description. `get_definitions()` builds the OpenAI function definition from `entry.schema` and does not copy `entry.description` into a schema that lacks `description`. Therefore, `description=` alone does not describe the tool to the model, and when both values differ the model sees the schema value. Prefer defining the description once in the schema unless a registry consumer intentionally needs different metadata.

### Discovery: `discover_builtin_tools()`

When `tools/schemas.py` is imported, it calls `discover_builtin_tools()` from `tools/registry.py`. This function imports every module named in `_TOOL_MODULES`, the list of built-in tool modules, in order:

```python
# tools/registry.py (simplified)
_TOOL_MODULES = ("tools.browser_cdp_tool", "tools.clarify_tool", ...)

def discover_builtin_tools():
    for name in _TOOL_MODULES:
        importlib.import_module(name)
```

Nothing is scanned at startup. `scripts/check_tool_discovery.py`, part of `just check`, parses every tracked file under `tools/` and fails when a module with a top-level `registry.register()` call is missing from the list, or a listed module registers nothing. Helper modules in `tools/` are not listed and not imported.

Each import triggers the module's `registry.register()` calls. The default discovery loop logs import failures and continues with the remaining modules.

MCP and plugin discovery run at different times.

1. **MCP tools** — application entry points call `tools.mcp.manager.discover_mcp_tools()` at startup to register tools from configured servers. Importing `tools/schemas.py` does not start MCP discovery.
2. **Plugin tools** — On import, `tools/schemas.py` calls `hermes_cli.plugins.discover_plugins()` to load user/project/pip plugins that may register additional tools.

## Tool availability checking (`check_fn`)

Each tool can optionally provide a `check_fn` — a callable that returns `True` when the tool is available and `False` otherwise. Typical checks include:

- **API key present** — e.g., `lambda: bool(os.environ.get("SERP_API_KEY"))` for web search
- **Service running** — e.g., checking if the Honcho server is configured
- **Dependency installed** — e.g., verifying `browser-harness` is importable for `browser_exec`

`registry.get_definitions()` includes tools without a check and reuses each distinct `check_fn` verdict within a pass.

- **Across calls**, `_check_fn_cached()` normally caches a verdict for 30 seconds per function and cache scope. `invalidate_check_fn_cache()` clears both verdicts and recent successes. Checks marked `no_cache_check_fn` or run with an unresolved profile scope skip the TTL and grace period.
- **After a successful probe**, a recheck that returns `False`, raises or times out less than 60 seconds after that success still yields `True`. This stores no new verdict and does not extend grace. The next direct check probes again. A derived schema list may reuse that answer for up to 5 seconds, capped at the end of grace. Without a recent success, a failed cacheable probe stores `False` and the tool is omitted.
- **Mixed toolsets** pass `is_toolset_available()` if at least one member can be exposed.

## Toolset resolution

Toolsets are named bundles of tools. Hermes resolves them through:

- explicit enabled/disabled toolset lists
- platform presets (`hermes-cli`, `hermes-telegram`, etc.)
- dynamic MCP toolsets
- curated special-purpose sets like `hermes-acp`

### How `get_tool_definitions()` filters tools

The main entry point is `tools.schemas.get_tool_definitions(enabled_toolsets, disabled_toolsets, quiet_mode)`:

1. **Explicit selection** — when `enabled_toolsets` is supplied, expand those names. An empty list starts empty. Dispatcher-owned Kanban workers can also receive `kanban`.

2. **Default selection** — when `enabled_toolsets` is `None`, expand the names from `get_all_toolsets()` except the session-platform-specific sets in `TOOLSET_SESSION_PLATFORMS`.

3. **Exclusions** — subtract `disabled_toolsets` last in either case. Disabling a `hermes-` bundle or a posture removes only its non-core tools.

4. **Registry filtering** — the resolved tool name set is passed to `registry.get_definitions()`, which applies `check_fn` filtering and returns OpenAI-format schemas.

5. **Dynamic schemas** — the registry applies each available entry's `dynamic_schema_overrides` while building its definition. Then `tools.schemas._apply_dynamic_schemas()` adjusts schemas such as `execute_code`, `browser_cdp` and `delegate_task` using the filtered tools and runtime capabilities.

### Legacy toolset names

Old toolset names with `_tools` suffixes (e.g., `web_tools`, `terminal_tools`) are mapped to their modern tool names via `_LEGACY_TOOLSET_MAP` for backward compatibility.

## Dispatch

The agent loop (`agent/conversation_loop.py`, via `run_agent.py`'s `AIAgent` facade) delegates tool execution to `agent/tool_executor.py`.

### Dispatch flow: model tool_call → handler execution

On the agent path, request middleware prepares the arguments. Native execution middleware wraps `_dispatch_authorized_once()`, which checks scope, runs `pre_tool_call` and applies policy and guardrails before invoking the selected handler. SDK execution wrappers run after those checks.

For normal sequential completions, the order depends on who runs the call. Hooks are optional. Calling `registry.dispatch()` alone bypasses the `tools.calls` middleware and hooks.

| Path | Execution | Result hooks in order |
| --- | --- | --- |
| Agent, registry tool | The executor suppresses the inner post-hook around `tools.calls.handle_function_call()`. The call skips request middleware, `pre_tool_call` and inner execution middleware (`skip_tool_execution_middleware=True`) before `registry.dispatch()`. | `transform_tool_result` inside `handle_function_call()`, then one terminal `post_tool_call` from the executor. The executor skips a second transform. |
| Agent, inline or provider tool | The agent calls the selected executor directly. | The executor emits `post_tool_call`, then applies `transform_tool_result`. |
| Direct `handle_function_call()` with defaults | Request middleware and pre-dispatch checks (including `pre_tool_call`) run before execution middleware wraps registry dispatch. | `handle_function_call()` emits `post_tool_call`, then applies `transform_tool_result`. |

### Error wrapping

`registry.dispatch()` accepts strings (including plain text) and multimodal dictionaries with `_multimodal=True` and a `content` list. Other return types produce a `tool_result_contract` error. The registry sanitizes handler exceptions and returns JSON errors. `handle_function_call()` also wraps orchestration exceptions as JSON errors.

### Agent-loop tools

Several tools use live agent state or callbacks through `agent/inline_tool_executors.py`.

- `todo_list` — planning/task tracking
- `memory` — persistent memory writes
- `session_search` — cross-session recall
- `delegate_task` — spawns subagent sessions

`tool_route()` checks inline tools (including `clarify` and `read_terminal`), then context-engine tools, then tools claimed by the memory provider, and finally falls back to the registry.

### Async bridging

When a tool handler is async, `run_async()` bridges it to the sync dispatch path:

- **CLI path (no running loop)** — uses a persistent event loop to keep cached async clients alive
- **Gateway path (running loop)** — runs the coroutine on a fresh event loop in a worker thread
- **Worker threads (parallel tools)** — uses per-thread persistent loops stored in thread-local storage

## The DANGEROUS_PATTERNS approval flow

The terminal tool integrates a dangerous-command approval system defined in `approval/gate.py`:

1. **Pattern detection** — `DANGEROUS_PATTERNS` in `approval/detection/patterns.py` is a list of `(regex, description)` tuples covering destructive operations:
   - Recursive deletes (`rm -rf`)
   - Filesystem formatting (`mkfs`, `dd`)
   - SQL destructive operations (`DROP TABLE`, `DELETE FROM` without `WHERE`)
   - System config overwrites (`> /etc/`)
   - Service manipulation (`systemctl stop`)
   - Remote code execution (`curl | sh`)
   - Fork bombs, process kills, etc.

2. **Command guards** — `check_all_command_guards()` enforces hardline blocks and user deny rules before approval shortcuts. Isolated backends enforce only user deny rules at this gate. Docker with host bind mounts uses the full checks.

3. **Findings** — on the interactive path, `_command_findings()` combines the first `detect_dangerous_command()` match with every additional built-in content rule from `detect_content_rule_keys()` (such as credential uploads or invisible Unicode). An incomplete scan requires one-time human review. The gate groups outstanding findings into one decision.
   - **CLI mode** — a prompt offers one-time approval or denial and, when permitted, session or permanent approval
   - **Gateway mode** — the gateway can route a request to the messaging platform
   - **Smart approval** — an auxiliary model can assess eligible requests

4. **Remembered decisions** — session and permanent grants cover individual finding keys. Approving a pipe to a shell does not also approve a credential upload in the same command unless the grant covers both keys.

## Terminal/runtime environments

The terminal system supports multiple backends:

- local
- docker
- ssh
- modal
- daytona
- vercel_sandbox
- plugin backends (e.g. `singularity`), declared with `plugin.provider(...)` and [`TerminalEnvironmentProvider`](./plugins/sdk/terminal.md#terminal-environment-provider); start with the [Python SDK guide](./plugins/sdk-guide.md)

It also supports:

- per-task cwd overrides
- background process management
- PTY mode
- approval callbacks for dangerous commands

`terminal_backends/process_registry_checkpoint.py` owns running-process checkpoints and
PID-safe adoption. Completed output is separate: `terminal_backends/process_registry_results.py`
writes one atomic, redacted receipt per process under the agent's
`logs/process-results/`. Producers cannot overwrite another parent's results by
rewriting the shared PID checkpoint. The registry persists the receipt before
releasing its completion event; one-shot linger waits on that event. The existing
process query methods load retained snapshots without adopting PIDs or enqueuing
notifications. Reads require the commissioning durable session or its compression
continuation; knowing a handle alone does not authorize a retained result read.
The registry captures that owner before starting any output reader, including on
CLI and non-notifying processes, and preserves the producer's agent context in
reader threads. Receipt redaction is forced independently of live-output opt-out;
retention is bounded by age and count.

## Concurrency

Tool calls may execute sequentially or concurrently depending on the tool mix and interaction requirements.

`agent/tool_dispatch_helpers.py::_plan_tool_batch_segments` splits a batch into parallel and
sequential runs. Pass `trace=[]` to get one entry per call that was serialized or split a run:
its index, a reason code (`overlapping_writer` with the `waits_for` index, `interactive_barrier`,
`unknown_scope`, `server_opt_out`, `extended_deadline`, `unparseable_args`,
`not_parallel_safe`, or `singleton_run` for a parallel-safe call that ran alone because no
neighbour could share its run, such as both reads in `[read_file, terminal, read_file]`). Entries
come in call order, hold call positions only, never arguments or paths, and passing a
trace never changes the plan. The live dispatcher logs a non-empty trace at debug level.

Malformed arguments are judged per call id (`agent/turn_tool_validation.py::validate_tool_calls`),
never by tool name, since two calls may share a name. When a fully received answer (not a length
cutoff) has broken JSON only in calls whose well-formed siblings are all no-effect reads, the
batch runs as emitted: the reads run once and each broken call gets its own "not executed" result.
If any sibling may have a side effect, the whole answer is retried, so nothing runs from it; after
the retries run out, only the broken call ids get the invalid-JSON error and the rest are skipped.
On the streaming route, `agent/chat_completion_helpers.py::_StreamingCall._assemble_tool_calls`
treats a call as cut off only when the stream ended without a finish reason or its arguments do
not end in `}` or `]`; a call that arrived whole with a syntax error reaches this same per-id
check instead of the output-length path.

## Related docs

- [Toolsets Reference](../reference/toolsets-reference.md)
- [Built-in Tools Reference](../reference/tools-reference.md)
- [Agent Loop Internals](./agent-loop.md)
- [ACP Internals](./acp-internals.md)
