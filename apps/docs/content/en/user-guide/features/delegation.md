---
sidebar_position: 7
title: "Subagent Delegation"
description: "Spawn isolated child agents for parallel workstreams with delegate_task"
---

# Subagent Delegation

The `delegate_task` tool spawns child AIAgent instances with isolated context, inherited tool access, and their own terminal sessions. Each child gets a fresh conversation and works independently — only its final summary enters the parent's context.

Top-level model calls run in the background wherever the session can receive a later message. Hermes returns a handle immediately so the conversation can continue, then posts the result back as a new message. One-shot runs, cron jobs, Kanban workers, stateless API requests and [inline gateway chats](#messaging-chats-without-interim-messages) wait for their children inside the call, as does a call made while the background pool is full. An orchestrator subagent waits for its own workers so it can synthesize their results before returning.

## Completion delivery

Messaging gateways acknowledge background completions only after their adapter actually
schedules the event or inserts it into the session's queue. Missing handlers, mismatched
session routes, and full queues leave the completion pending for retry; these admission
refusals do not consume the durable delivery-attempt budget. A successful admission suppresses
repeat delivery within the running gateway, but is not proof that a model turn or outbound
reply completed. Crash/restart delivery remains at least once, subject to the existing replay
age limit; actual transport failures retain their bounded retry policy.

An unavailable API-server route stays pending without repeated missing-route warnings.
Malformed messaging routes still produce diagnostics. On the API server, an async delegation
completion adds a durable timeline delivery row only: the client owns the next model turn.
Setting background process notifications to `off` still drains pattern-watch events silently.

## Background process lifetime

Background terminal processes belong to the agent that starts them. Closing a child during delegation teardown terminates its remaining processes, including work started in earlier turns, without stopping processes owned by the parent or sibling agents. A process the child started with `persist_on_release=true` is left running. Sharing a terminal environment does not transfer process ownership.

A child should wait for its builds, tests, and other bounded background commands before returning its final summary. Start a CI watcher or server in the parent session if it must continue after the child finishes; returning a process ID does not transfer ownership to the parent.

## Approvals from background children

A background child that needs approval for a command after the parent's turn has ended still asks in the chat the parent was started from. On messaging platforms the approval card (or the plain-text `/approve` prompt) appears there, and `/approve`, `/deny` or a tap on the card answers that child's command. A card the child raised while the parent was still replying stays answerable after the parent finishes. Stopping the child (`/stop`), resetting the session (`/new`) or the child finishing withdraws its open prompts.

Where no chat can show the prompt once the parent's turn is over (API-server runs, webhooks, local viewers), the child's command is refused with an explicit "no approval channel" result. It is never reported as pending.

## Single Task

```python
delegate_task(
    goal="Debug why tests fail",
    context="Error: assertion in test_foo.py line 42"
)
```

## Parallel Batch

Up to 10 concurrent subagents by default (configurable, no hard ceiling):

```python
delegate_task(tasks=[
    {"goal": "Research topic A", "context": "Focus on recent primary sources"},
    {"goal": "Research topic B", "context": "Compare the leading explanations"},
    {"goal": "Fix the build", "context": "Project root: /home/user/project"}
])
```

## Structured Output (`output_schema`)

Each task can carry an optional `output_schema`, a JSON Schema object the child's final answer must validate against. The child sees the schema up front as an output contract ("Your FINAL response must be ONLY the JSON value that validates against this JSON Schema"); when the answer comes back the parent validates it, and on failure sends the child exactly one bounded correction turn carrying the validation errors verbatim, with the output contract and its schema appended again. The task's result then gains `schema_valid` (true/false) and, on failure, `schema_errors`.

A contract miss after the retry does **not** discard the child's work: the result keeps `status: completed` with the child's raw final text in `summary`, `schema_valid: false`, the `schema_errors`, and a `schema_note` saying the text is unvalidated. The parent extracts what it needs from the raw text instead of re-running a task that may have taken an hour. Prose or a code fence around otherwise-valid JSON (object or array) is tolerated by the validator.

```python
delegate_task(
    tasks=[{
        "goal": "Check which of these three endpoints return 200",
        "context": "https://a.example, https://b.example, https://c.example",
        "output_schema": {
            "type": "object",
            "properties": {
                "healthy": {"type": "array", "items": {"type": "string"}},
                "failing": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["healthy", "failing"]
        }
    }]
)
```

Keep schemas forgiving: require only the fields you will actually read. Tasks without an `output_schema` are unaffected.

## How Subagent Context Works

:::warning[Critical: Subagents Know Nothing]
Subagents start with a **completely fresh conversation**. They have zero knowledge of the parent's conversation history, prior tool calls, or anything discussed before delegation. The subagent's only context comes from the `goal` and `context` fields the parent agent populates when it calls `delegate_task`.
:::

One exception: when the parent has a resolved workspace directory, every subagent's system prompt embeds that workspace's **project context files** (`.hermes.md` > AGENTS.md chain > CLAUDE.md > `.cursorrules` — the same discovery and priority as the main agent's system prompt, each file capped at `context_file_max_chars` or 20,000 characters when that is unset; SOUL.md is excluded). Subagents working in a repo operate under the repo's own conventions without having to rediscover them.

The `context` and `goal` arrive as the subagent's first user message, context first. Its system prompt carries nothing task-specific, so the subagents of one parent send an identical prompt prefix and can read each other's prompt cache, including a context they share. That first message is kept verbatim through context compression.

This means the parent agent must pass **everything** the subagent needs in the call:

```python
# BAD - subagent has no idea what "the error" is
delegate_task(goal="Fix the error")

# GOOD - subagent has all context it needs
delegate_task(
    goal="Fix the TypeError in api/handlers.py",
    context="""The file api/handlers.py has a TypeError on line 47:
    'NoneType' object has no attribute 'get'.
    The function process_request() receives a dict from parse_body(),
    but parse_body() returns None when Content-Type is missing.
    The project is at /home/user/myproject and uses Python 3.11."""
)
```

The subagent's first message is your context followed by the goal. Its system prompt instructs it to complete the task and provide a structured summary of what it did, what it found, any files modified, and any issues encountered.

### Check receipts: what the subagent actually ran

A subagent's summary is its own account. Alongside it, the result carries a `checks` record that Hermes builds from the subagent's tool results, so the parent does not have to choose between believing "all tests pass" and running the suite again:

- **`runs`** (at most 6): each test, lint, type-check or build command the subagent ran in the foreground, with its `exit_code`, the verdict line from its output (for example `371 passed in 50.43s`), `passed`, `current`, and `cwd` when the command named a directory.
- **`passed`** is `true` for one command shape only: checks, optionally after `cd` steps, joined by nothing but `&&` (`cd repo && pytest tests/a && ruff check .`, with `2>&1` allowed), exiting 0. Any other shell syntax can put a different command's status in the exit code, so a pipe (`pytest | tail`), `|| true`, `;`, a multi-line script, a comment, a redirect or a trailing `&& echo ok` is reported as unverified (`passed: null`) even when the output looks green. A non-zero exit is a failure in every shape, and a verdict line that reports failures makes the run failed whatever the exit code. A flag that tells the runner to ignore failures or rewrite files (`--exit-zero`, `make -i`, `--if-present`, `--fix`) or an `*OPTS=` environment prefix also makes the run unverified. A command that only mentions a runner or only lists (`pip install pytest`, `pytest --version`, `pytest --collect-only`, `ruff format` without `--check`) is not recorded. Beyond that the runner's own exit code is trusted: `go test -run NoSuchTest` passes.
- **`current`** is true when the command ran after the subagent's last `patch` or `write_file` that changed a file, and after its last `execute_code` or nested `delegate_task` call (what those wrote is not visible), so it judged the files as returned. When two or more subagents that report together worked in the same workspace, no check among them stays current, because none of them judged the files as all of them left them (this holds even when the others only read: the record cannot prove that); subagents with their own worktree (`delegation.worktree_isolation`) are exempt. A run from before a later edit is reported as stale; only the newest stale run is kept, and only when nothing ran after it.
- **`files_changed`** (at most 12, with `files_changed_total` beyond that): paths the subagent wrote with `patch` or `write_file`, relative to `root` when they share one.

Background completion notices show the same record as a `Checks it ran` block. The parent is told to rely on a check marked passed and current, and to run a check itself only when it is missing, failed, unverified or stale, or after it changes files.

After `action="continue"`, checks from the earlier run are reported as stale: the parent or another subagent may have changed files in between.

What the record cannot see: background commands and commands still running have no exit code and are left out; a check wrapped in a subshell, `bash -c`, a loop, or a runner Hermes does not recognise is not recorded; edits made through shell commands (`sed -i`, `git stash`) do not mark an earlier run stale; edits by the parent itself, or by subagents that report separately (a different group, a separate call, `delegation.independent_completions`, a continued subagent), are not known to the record, so the note tells the parent to run the check itself after it or another subagent changes files; a check run in a different directory than the files changed is shown with its directory but still counts as current. A tool result that was compacted away before the subagent returned counts against trust: an unreadable edit makes earlier runs stale, and an unreadable check is reported as unverified.

### Forwarding Images to a Subagent

Text context is not enough when the task is inherently visual — a screenshot the user sent, a design mock, a rendered chart. Each task accepts an optional `images` list (up to 8 entries; local file paths, `http(s)` URLs or `data:image/...` URLs):

```python
delegate_task(tasks=[{
    "goal": "Compare the rendered dashboard against the design mock and list layout deviations",
    "context": "The app runs at http://localhost:3000; the repo is at /home/user/dash.",
    "images": ["/home/user/mocks/dashboard-v2.png",
               "https://cdn.example.com/current-render.png"],
}])
```

Delivery follows the same routing as user-attached images (`agent.image_input_mode`):

- **Vision-capable child model** — the images arrive as native multimodal content on the child's first turn: local files are embedded as data URLs (subject to the same read guard as every other file read), remote and `data:` URLs pass through verbatim. The child sees the actual pixels.
- **Non-vision child model** — the goal gains `[Image attached at: <path>]` hint lines and the child is told to inspect them with `vision_analyze`.

Forwarding is best-effort: unreadable paths are skipped with a log line, and any failure in the image plumbing falls back to the plain text goal — it can never break a spawn. Images are for things the child must *see*; put text file paths in `context` as usual.

## Practical Examples

### Parallel Research

Research multiple topics simultaneously and collect summaries:

```python
delegate_task(tasks=[
    {
        "goal": "Research the current state of WebAssembly in 2025",
        "context": "Focus on: browser support, non-browser runtimes, language support"
    },
    {
        "goal": "Research the current state of RISC-V adoption in 2025",
        "context": "Focus on: server chips, embedded systems, software ecosystem"
    },
    {
        "goal": "Research quantum computing progress in 2025",
        "context": "Focus on: error correction breakthroughs, practical applications, key players"
    }
])
```

### Code Review + Fix

Delegate a review-and-fix workflow to a fresh context:

```python
delegate_task(
    goal="Review the authentication module for security issues and fix any found",
    context="""Project at /home/user/webapp.
    Auth module files: src/auth/login.py, src/auth/jwt.py, src/auth/middleware.py.
    The project uses Flask, PyJWT, and bcrypt.
    Focus on: SQL injection, JWT validation, password handling, session management.
    Fix any issues found and run the test suite (pytest tests/auth/)."""
)
```

### Multi-File Refactoring

Delegate a large refactoring task that would flood the parent's context:

```python
delegate_task(
    goal="Refactor all Python files in src/ to replace print() with proper logging",
    context="""Project at /home/user/myproject.
    Use the 'logging' module with logger = logging.getLogger(__name__).
    Replace print() calls with appropriate log levels:
    - print(f"Error: ...") -> logger.error(...)
    - print(f"Warning: ...") -> logger.warning(...)
    - print(f"Debug: ...") -> logger.debug(...)
    - Other prints -> logger.info(...)
    Don't change print() in test files or CLI output.
    Run pytest after to verify nothing broke."""
)
```

## Batch Mode Details

When a top-level agent provides a `tasks` array in a session that can receive a later message, Hermes returns one background handle and runs the subagents in parallel. By default the call returns **one** consolidated message once every task has finished. Results are delivered only between the parent's turns: the parent should finish anything that does not depend on the children, then end its turn rather than polling transcripts, artifacts, or CI while it waits.

### Independent completions (opt-in)

Set `delegation.independent_completions: true` to have results land **per completion unit** as each finishes instead. The model-facing `group` field and grouping guidance are only advertised when this option is enabled. Start a new session after changing it so the tool schema can reflect the setting without changing an existing conversation's cached prefix. Old calls containing `group` remain accepted; with the option off, the whole call still returns together.

When independent completions are enabled:

- The schema marks `group` as required on every task, so the model states the delivery choice in each call instead of falling into per-task delivery by leaving a field out.
- The same `group` string on every task is the choice when the parent will respond only once all of them are done: comparison, synthesis, or one coordinated decision. The group returns **one** consolidated message after all its tasks finish. Even independently executable tasks belong in one group when their results inform the same decision.
- A task gets its own `group` only when the parent will act on that result as soon as it lands. Each such result re-enters alone and costs the parent a turn.
- Different groups report independently and can share one call. A task that arrives without a `group` (an older transcript, a model that ignores `required`) is still accepted and reports alone, as before.

This is off by default because every unit is a new turn for the orchestrator: a 10-task call becomes up to 10 wake-ups, which fragmented long campaigns. Grouping controls **result delivery, not execution order**: all tasks still run in parallel. If task B needs task A's output to do its work, dispatch A first, then dispatch B with that output after A returns.

```json
{"tasks": [
  {"goal": "Review PR #101 ..."},
  {"goal": "Review PR #102 ..."},
  {"goal": "Benchmark approach A ...", "group": "bench"},
  {"goal": "Benchmark approach B ...", "group": "bench"}
]}
```

The dispatch handle lists each unit (`units[].delegation_id`, `group`, `task_indexes`); unit ids are the call's id suffixed `-1`, `-2`, …, and every unit of one call shares a single slot of `delegation.max_concurrent_children`, so grouping never changes capacity accounting (the worker pool grows to the number of live units so no unit waits behind a full pool). An orchestrator subagent waits for its whole batch in the current turn so it can synthesize the results.

- **Maximum concurrency:** 10 tasks by default (configurable via `delegation.max_concurrent_children`; floor of 1, no hard ceiling). By default a `tasks` list longer than the limit returns a tool error rather than being silently truncated; see [Large fan-outs](#large-fan-outs) to queue the rest instead.
- **Thread pool:** Uses `ThreadPoolExecutor` with the configured concurrency limit as max workers
- **Progress display:** In CLI mode, a tree-view shows tool calls from each subagent in real-time with per-task completion lines. In gateway mode, progress is batched and relayed to the parent's progress callback. CLI and TUI completion notices use task-first titles such as `Subagent Task Completed: Review changes`; multi-task groups use the group name and task count. Unsuccessful or incomplete work gets a corresponding status label. These compact notices do not replace the full results delivered to the parent agent.
- **Result ordering:** Within a unit, results are sorted by task index to match input order regardless of completion order; `TASK i/N` labels index the whole call. Start order is not guaranteed (see [Launch order and result order](#launch-order-and-result-order))
- **Cancellation:** Follow-up messages and stopping the current turn (Ctrl+C, Esc, the Desktop/TUI Stop button, an ACP cancel) do not cancel a top-level background batch. The `/stop` command (gateway or CLI) or closing/resetting the owning session ends its background children and every synchronous descendant beneath them, and `delegate_task(action="stop", subagent_id=...)` stops one child. Whether a stopped child's result reaches the parent depends on the stop (see [Lifetime and Durability](#lifetime-and-durability))

Synchronous single-task delegation from an orchestrator runs directly without thread pool overhead.

### Large fan-outs

Set `delegation.max_tasks_per_call` above `max_concurrent_children` to let one call list more tasks than may run at once, for example one subagent per file in a 40-file migration:

```yaml
delegation:
  max_concurrent_children: 4
  max_tasks_per_call: 40      # 0 (default) = same as max_concurrent_children: longer lists are refused
  max_cost_usd_per_call: 5    # optional: stop starting queued tasks once finished ones spent $5 (0 = no ceiling)
```

- **Rolling window:** at most `max_concurrent_children` of the call's subagents run at once, counted across every completion unit the call was split into. As slots free up, waiting tasks take their place, but not necessarily in list order (see below). Results keep their `task_index` and come back in list order within each group. A list longer than `max_tasks_per_call` is a tool error.
- **Keys:** each task may carry a `key` (a file path, a ticket id); its result entry carries the same `key`. Two tasks with the same key refuse the whole call before anything starts.
- **Spend ceiling:** once the call's finished subagents have spent `max_cost_usd_per_call` (their estimated cost), queued tasks are not started; running ones finish. Each skipped task still gets a result entry: `status: "cancelled"`, `not_started: true` and an `error` naming the ceiling.
- **Fail-fast:** collecting every result is the default. A call with `fail_fast: true` is for work where every task is required: the first failed task cancels the not-yet-started tasks that would return in the same result message, then asks that message's running tasks to stop (their entries carry `cancel_requested_by: <task_index>`). Finished results are kept, the result names the trigger under `fail_fast` (`trigger_task_index`, `trigger_key`, `trigger_status`, `trigger_goal`), and tasks returning in other messages (other `group`s under `independent_completions`) keep running.

#### Launch order and result order

Three orders are different things:

- **Launch order** (when each subagent gets a slot) is not guaranteed. A free slot goes to the lowest-numbered task already waiting for one, but each completion unit starts its own workers, one unit after another. With `independent_completions` on and groups interleaved, e.g. tasks `0,2,4` in group `a` and `1,3,5` in group `b` with 2 slots, group `a`'s second task can start before group `b`'s first: launch order `0, 2, 1, ...`, and later slots go to whichever tasks are waiting when they free. Within one unit, start order is usually but not strictly list order.
- **Completion order** is whatever order the subagents finish in; a short task listed late can finish first.
- **Result order** is guaranteed: each result message (the whole call, or one group with `independent_completions`) lists its tasks by `task_index`, and every entry keeps its `task_index` and `key`, regardless of launch or completion order. Different groups' messages arrive in the order the groups finish.

If one task must start or finish before another, do not rely on list position: dispatch them in separate calls.

With `max_tasks_per_call` at its default the `delegate_task` schema is unchanged; once it is raised, the schema states the window and offers `key` and `fail_fast`. The handler accepts both either way.

### Durable background completions

When a background delegation finishes, Hermes stores its completion event in
the active agent's `state.db` before publishing it to the normal fresh-turn
queue. If Hermes restarts after completion but before delivery, the pending
event is restored and routed through the same ownership checks. Competing
consumers use a durable claim, so only the consumer that successfully accepts
the synthetic turn acknowledges delivery; failed attempts release the claim for
retry.

This does not resume child execution after a crash; resuming a child is `delegation.auto_resume`, off by default. A delegation whose owner
process disappears while it is still running is recorded as `unknown`, because
Hermes cannot prove whether its external side effects happened. Pending and
delivered records are bounded and agent-local.

### Child background-process notifications

Background processes a subagent starts (e.g. `npm ci` with
`notify_on_complete`) technically route their completion and watch-pattern
notifications to the **parent** conversation, because anything that outlives
the child needs a durable consumer. By default those notifications are
**suppressed** in the parent chat — the child's consolidated delegation result
is the deliverable, and mid-conversation "process finished" walls from a
child's internal builds are noise. Suppressed events are logged at debug level
with the process session ID and subagent task ID, so they remain diagnosable.

The delegation result itself is never suppressed. To restore delivery of the
child process notifications (each carries a "Started by subagent …"
attribution line):

```yaml
delegation:
  surface_child_process_notifications: true   # default: false
```

### Handing a process to the parent

A subagent's background processes are also **killed when the subagent finishes** (unless the child started them with `persist_on_release=true`), so a CI watcher or build a child starts with `notify=true` never reports to anyone. The child's `terminal` result says so (`notify_on_complete: false` plus a `subagent_note`), and the child has three honest options before it finishes:

- **wait** — `process_manage(action="wait", session_id=...)` and report the result itself;
- **kill** — `process_manage(action="kill", ...)`;
- **hand off** — `process_manage(action="handoff", session_id=..., data="<one sentence: what it is for>")`. The runtime transfers ownership to the parent under the registry lock (up to 3 per child; only a running process the child owns is accepted, anything else is a tool error). The parent's completion notice then arrives in the parent chat with `Handed off to you by a subagent… Purpose: …`, and the parent can poll/log/kill it like its own.

A process that finishes while the child is still running needs no handoff: the child reads it (`poll`/`wait`/`log`) and reports it. If the child never reads it, the exit code and output tail are attached to its result as `unread_completions` and shown to the parent. Whatever is still running and was neither killed nor handed off is named on its result (`orphaned_processes`) and in the parent's delegation notice as terminated, so the parent hears from the runtime, never from the child's prose, that "the watcher is running" is no longer true. For CI watchers the better pattern is still: the child returns the fact (PR number, SHA) and the parent launches its own watcher.

## Model Override

You can configure a different model for subagents via `config.yaml` — useful for delegating simple tasks to cheaper/faster models:

```yaml
# In ~/.hermes/config.yaml
delegation:
  model: "google/gemini-flash-2.0"    # Cheaper model for subagents
  provider: "openrouter"              # Optional: route subagents to a different provider
  reasoning_effort: "low"             # Optional: default for subagents; "light" is an alias for "low"
```

If omitted, subagents use the same model as the parent.

`delegation.reasoning_effort` sets the default child reasoning level independently of `agent.reasoning_effort`. Leave it unset to inherit the parent's level. An explicit per-task value takes precedence when policy allows it. Hermes rejects unknown levels and levels the selected route is known not to support, rather than silently changing an explicit request.

If an existing `delegation.reasoning_effort` has a typo, correct it or unset it: `delegate_task` now refuses affected children rather than falling back to the parent's effort.

In Desktop, set the same keys under **Settings → Model → Subagents** (see [Desktop](../desktop.md#subagent-models-and-limits)). The page edits the agent chosen under **Applies to**, affects subagents launched after you click **Apply**, and never changes the main model or a child that is already running.

### Cost strategy: frontier planner, inexpensive workers

Decomposing a problem into well-specified subtasks takes frontier-level judgment; executing a subtask that already comes with a clear goal, full context, and an output contract usually doesn't. Meanwhile the children are where the tokens go — a parallel batch of subagents typically burns the large majority of a run's total tokens, so the worker model is where the cost actually lives. Pinning `delegation.model` to an inexpensive model while your main session stays on a frontier model keeps the planning quality where it matters and cuts spend where the volume is:

```yaml
# ~/.hermes/config.yaml
model:
  default: "your-frontier-model"     # parent (planner) stays on the frontier model
delegation:
  model: "your-inexpensive-model"    # all delegate_task children run on this
  provider: "openrouter"             # optional: route children to a different provider
```

Resolution order: `delegation.base_url` (direct endpoint) takes precedence unless `delegation.provider` is a native-SDK provider (`bedrock`, `vertex`, `google`, `google-genai`), then `delegation.provider` (full credential bundle resolved via the runtime provider system), and when neither is set children inherit the parent's provider and credentials; `delegation.model` applies in all cases, and when it is empty children inherit the parent's model, except that a `delegation.provider` with its own default model supplies that one. Setting `delegation.provider` alongside `delegation.base_url` keeps the explicit endpoint but carries that provider's request overrides into the child. An explicit `delegation.request_overrides` dict is honored on every branch and merges over those runtime-derived values (see [Configuration](#configuration) below).

The `delegation.*` pin is the starting route for every child on the default backend. Whether a task can override it depends on the policy below.

### Per-task model routing

Set `delegation.task_model_override` in `config.yaml` to control who can change a task's model, provider or reasoning level:

| Mode | Behavior |
|---|---|
| `on_request` (default) | Prefer the configured route. The agent is instructed to override it only when you or an active workflow asks for a different route or asks the agent to choose one. |
| `agent` | Still prefer the configured route, but let the agent pick a different model, provider or reasoning level when the task benefits from it, even without a specific routing request. |
| `locked` | Hide the override fields and reject tasks that submit overrides, even when requested by the user or workflow. Tasks without overrides still use their normal route. |

Existing `true` and `false` values still work as `on_request` and `locked` respectively. An unrecognized mode locks overrides. Start a new session after changing the mode so the model gets the matching tool description. `on_request` is model guidance, not a runtime authorization check: the tool receives the chosen fields, not proof of who requested them. Use `locked` when you need enforcement.

To pin new `delegate_task` children to a single configured route, use the `default` backend with `locked`, set `delegation.model`, `delegation.provider` and (optionally) `delegation.reasoning_effort`, and omit the fallback chain or set `delegation.fallback_providers: []`. This policy does not disable named routes from a strategy plugin or change the route of a child already running.

Tell the agent which model, provider or reasoning level a subagent should use and it sets them on that task:

> "Use Haiku 5.5 with light reasoning for the subagents."
> "Run the review subagent on gpt-6-luna via openai-codex, minimal reasoning."

When overrides are allowed, `delegate_task` takes three optional fields. Omitted fields fall back to the task's existing route:

| Field | Accepts |
|---|---|
| `model` | Anything `/model` accepts: an exact id (`claude-haiku-5-5`), `vendor/model`, a family alias, or a loose name like `haiku 5.5` when exactly one catalog model matches it |
| `provider` | A configured provider (`anthropic`, `openrouter`, `nous`, `openai-codex`, a `providers:` entry, ...). Omit it to stay on the current provider, or to let `/model` find a signed-in provider that serves the model |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`. `light` means `low`, `extra high` means `xhigh`, `off` means `none` |

Resolution uses the `/model` engine against the task's route (the `delegation.*` pin, else the parent's), with that provider's own credentials. For a task-supplied model, a speculative `/model` match is not enough: the resolved model must be recognized by the provider's model data or declared in the provider configuration. When the route publishes reasoning capabilities, Hermes checks the requested level against them before constructing the child. Neither a catalog listing nor a local capability check guarantees that an account can run the request: authentication, account entitlement, limits, and availability can still cause a provider error. A refusal affects that task only. For routes that run as another Hermes profile, that profile's configuration decides the model.

What each subagent runs on is shown wherever subagents are listed: the live dock above the composer (`claude-haiku-5-5 · low`), the Ctrl+T monitor and `/agents` (`claude-haiku-5-5 · anthropic · low`), the TUI agents overlay, and the completion block the agent receives (`model=…` per task). Each result entry carries `route` with the requested values and the actual `provider`, `model` and `reasoning_effort`.

For a fixed menu of models the agent picks from on its own, use a delegation strategy plugin (below). The [kanban board](kanban.md#per-task-model-override) also has a per-task model override.

### Delegation strategies (`delegation.backend`)

`delegation.backend` selects how each task becomes a subagent. `default` (the default) is everything above. Strategy plugins can let the model choose per task, from options you define:

- an **agent per subagent** (`profile_routes`): each child runs as one of your Hermes agents, with that agent's model, credentials, skills and persona;
- a **named model map** (`model_map`): you list titled options (`fast`, `deep`, ...) with a description and a provider/model each, and the model picks one per task.

Both come from the official `advanced-delegation` plugin, which also adds `hermes delegation config` (create, edit and delete model routes, pick agents) and the `/delegation` slash command. While `model_map` or `profile_routes` is active, `delegation.model` / `delegation.provider` are inactive: the routes decide.

Each strategy's settings live under `delegation.backends.<backend name>`:

```yaml
delegation:
  backend: model_map
  backends:
    model_map:
      options:
        - name: fast
          description: Cheap and quick; lookups, summaries, simple edits.
          provider: openrouter
          model: google/gemini-3-flash-preview
        - name: deep
          description: Slow and careful; hard debugging and design work.
          provider: anthropic
          model: claude-opus-5
          reasoning_effort: high
          service_tier: fast            # optional; refused at spawn if this route has no fast tier
        - name: scout
          description: Read-only reconnaissance; give it one question about the repo.
          provider: openrouter
          model: google/gemini-3-flash-preview
          instructions: |               # optional: standing instructions for every task on this route
            Never create, edit or delete files. Answer with path:line anchors, not whole files.
          toolsets: [file, web]         # optional: narrows the child's tools (never adds one)
      default: fast                     # optional: option for tasks that set none
    profile_routes:                     # read when backend: profile_routes
      profiles:
        - name: coder
          description: Writes and refactors code; runs tests.
```

A route's `instructions` go into the system prompt of every subagent on that route, so you write a specialist once (a scout, a test writer, a reviewer) instead of repeating its brief in every task. Its `toolsets` cap is intersected with the parent's tools: a route can take tools away, never add them, and a cap that leaves the subagent no tool refuses the task.

The model only ever sees the names and descriptions you configured, never raw provider, model or key fields. Each result of a backend-routed task carries `route`: the backend, the option or agent name, and the provider, model, reasoning effort and speed tier the child actually ran on (`fallback_activated: true` when a fallback provider took over). Writing your own: [Delegation Provider Plugins](../../developer-guide/delegation-provider-plugin.md).

**Failures are explicit, never a silent switch.** If the selected backend is missing (plugin not installed or disabled) or reports it cannot run, `delegate_task` returns a tool error naming the backend and the fix, and no subagent starts; it never quietly runs the children on the default route. Within a batch, a task its backend cannot route (an unknown option, a parameter the selected backend does not take, an agent that does not exist, a `service_tier` the route does not offer, an unknown `reasoning_effort`, missing credentials) is refused alone: its result entry has `status: "error"`, the reason, and `route.refused: true`, while the other tasks run. A model route without its own `fallback_providers` uses `delegation.fallback_providers`; `fallback_providers: []` on the route disables fallback for it. An agent route uses that agent's own fallback chain.

If a named provider has no usable sign-in when a child starts, Hermes tries the route's configured backups in order, using the backup's model and endpoint. With no usable backup, the task reports the error. Having an OpenRouter key in the environment does not make it a backup for a named subscription. Leave the child route unset to follow the parent's active provider.

**Switching back.** `/delegation default` (from the `advanced-delegation` plugin) saves `delegation.backend` to `config.yaml` and applies from the next session (`/new`): a running chat keeps routing on the backend it started with, because the per-task choices the model sees (option or agent names) are part of the cached tool list and the two switch together. A hand edit of `delegation.backend` behaves the same. `/delegation <backend> --now` also rebuilds the current chat's tools at its next turn, so it routes on and offers the new backend from there, at the cost of one prompt-cache miss (context compression, which rebuilds the tools anyway, picks up the saved backend too). A task that sends a parameter its chat's backend does not take is refused with a message naming the backend, the parameter and the fix (`/delegation <backend> --now`, or `/new`); it never runs on the backend's default route. Without the plugin, `hermes config set delegation.backend default` restores the default.

:::note[Agent routes share credentials]
Listing an agent in `delegation.backends.profile_routes` lets this agent's subagents use that agent's credentials, credential pool, `SOUL.md` and terminal policy. Only list agents whose keys and terminal access you are happy for this agent to use.
:::

## The `/review` Command

`/review` spawns an independent, full-privilege background subagent whose only job is to review the work your conversation just produced — a PR, a diff, code, documentation, a design. It works on every surface: CLI, TUI, the Desktop app, and every gateway messaging platform.

```
/review                       # review whatever the last 10 messages presented
/review focus on security     # add extra instructions for the reviewer
```

What happens:

1. The last 10 user/assistant messages are snapshotted as the reviewer's starting evidence (tool output and system messages are excluded). On the gateway they come from the session's stored transcript when its agent has been released (after `agent.agent_cache.idle_ttl_secs` of idling, one hour by default), so `/review` works on a session you left alone without sending a message first.
2. A reviewer subagent is dispatched on the same background delegation rail as `delegate_task` — it gets the full normal subagent toolset (terminal, web, files, browser...), so it actually opens the PR, reads the diff, and runs code rather than judging from the excerpt.
3. The reviewer inherits the primary agent's working context: up to eight skills the primary agent had loaded (launch-preloaded or via `skill_view` during the session) are named in its briefing with an instruction to load them and judge the work against their conventions. Like every subagent, its system prompt also embeds the workspace's project context files (AGENTS.md / CLAUDE.md / .cursorrules) as binding conventions.
4. When it finishes, its full review re-enters the same session as a normal background-subagent completion — your primary agent sees it and can act on it (fix the findings, push follow-ups, reply to you).

The canonical flow: your main agent opens a PR, you type `/review`, and a second pair of eyes investigates it while you keep working; the review lands back in the chat addressed to the agent that created the PR.

Dispatch prints only “Review started. Results will return here.” A session that cannot receive a later message runs the review inside the command and prints its result instead. The live subagent viewer identifies the worker as **Review: your focus** (or **Review recent work** for bare `/review`), with a shortened single-line label; the reviewer still receives your full instructions. In the classic CLI, the dock above the composer shows elapsed time and latest activity; **Ctrl+T** (or **F6**) opens the roster with its transcript, steering, and stop controls. The same review label appears in the TUI and Desktop subagent viewers.

### Review model

By default the reviewer is routed like any other subagent: on `delegation.model` / `delegation.provider` when those are set, otherwise on your main model. To pin a dedicated review model, set `auxiliary.review` in `config.yaml`:

```yaml
auxiliary:
  review:
    provider: openrouter               # or nous, anthropic, a direct base_url, ...
    model: anthropic/claude-opus-4.6   # a strong reviewer model
```

Credentials resolve exactly like a `delegation.provider` pin (full runtime-provider bundle: base_url, api key, api_mode). `provider: auto` with an empty `model` means "inherit the main agent's model" — the default.

`/review` is deliberately separate from `/refine`: `/refine` reviews the conversation to update memory and skills, `/review` reviews the *work product* the conversation created.

## Inherited Tool Access

`delegate_task` does not accept a model-facing `toolsets` parameter. Each subagent inherits the parent's enabled toolsets so the model cannot grant a child capabilities that the parent does not have. Configure the parent's tools before starting the conversation if delegated work needs additional capabilities.

Certain tools are blocked for subagents even when the parent has them:
- `delegate_task` — blocked for leaf subagents (the default). A child above the leaf depth keeps it when `max_spawn_depth` is 2 or more — see [Depth Limit and Nested Orchestration](#depth-limit-and-nested-orchestration) below.
- `clarify` — subagents cannot interact with the user
- `memory` — no writes to shared persistent memory
- `send_message` — no cross-platform side effects
- `cronjob_manage` — no scheduling more work in the parent's name
- `desktop_project` — no changing the parent session's working directory

Both roles retain `execute_code` (programmatic tool calling) so children can batch mechanical work.

### What a worker can inherit and return

- When an integration narrows a child's toolsets, `delegation.inherit_mcp_toolsets` defaults to `true`: the parent's MCP toolsets stay available. Set it to `false` to respect the narrower list without adding MCP back.
- `delegation.subagent_auto_approve` defaults to `false`. The noninteractive worker approval callback normally denies commands needing approval. Enabling it grants those requests without asking. It is not a way to forward requests to chat; leave it off for untrusted tasks.
- `delegation.max_summary_chars` caps the summary returned to the parent at 24,000 characters by default. A smaller context budget can shorten it further. Zero removes only the static cap. Save large results to a file and return its path.

## Max Iterations

Subagents have **no iteration limit by default**, exactly like the main agent's `agent.max_turns`: a child runs until its task is done. A finite default (250, 50 before that) cut long delegated work off mid-task. A child that stops making progress is still caught by the [inactivity guards](#child-timeout) (the heartbeat staleness monitor, and `child_timeout_seconds` when you opt in), so an unlimited budget never means a child can hang forever.

To cap every child, set `delegation.max_iterations` in `config.yaml`. It takes the same values as `agent.max_turns`: a positive integer is the cap, and `null`, `"unlimited"`, `"none"`, `"inf"`, `0` or `-1` mean no limit. It is not a per-call parameter of `delegate_task`:

```yaml
# In ~/.hermes/config.yaml
delegation:
  max_iterations: 60   # optional cap, e.g. for cost control on fleets of simple tasks
```

A capped child that exhausts its budget returns with `exit_reason: max_iterations` and `truncated: true`, so the parent can tell a budget stop from a completed task.

## Child Timeout

By default there is **no wall-clock timeout** on subagents, and no iteration cap either. Children fail only from what they're actually doing — API errors, tool errors, or an iteration cap you configured — never from a delegation-level stopwatch. Earlier releases shipped a hard cap (300s, later 600s), which kept killing legitimately busy children mid-task: deep code reviews, large research fan-outs, and slow reasoning models routinely need more than 10 minutes while making steady progress the whole time.

Genuinely stuck children are still detected on every runtime, with or without a configured cap: the heartbeat staleness monitor watches each child's progress signals (API calls, tool starts, activity-timestamp ticks). A child whose progress is completely frozen past the stale threshold — 450s idle between turns, 1200s while inside a tool — is interrupted and its wait is **abandoned**: the parent gets a `status: "timeout"` entry whose error reads `Subagent stopped making progress after N API call(s) — no activity for 450s (heartbeat stale threshold); the pending worker was abandoned.` The wait ends even in one-shot runs (`hermes chat -Q`, Bot Chat one-shot, cron) that have no gateway inactivity watchdog behind them, so a wedged child can no longer hold the turn or its session lease forever. An in-flight model wait still counts as progress — subagents refresh the activity clock while waiting on the provider, so a slow local / long-prefill completion is not treated as stalled.

If you want a cap anyway (e.g. cost control on unattended cron-driven delegation), opt in per-install:

```yaml
delegation:
  child_timeout_seconds: 0     # default: 0 = no timeout
  # child_timeout_seconds: 1800  # opt-in inactivity cap (floor 30s)
```

A positive value bounds **inactivity, not total runtime**: it is the longest a child may go with *no* progress (no completed API call, no tool change, no activity-clock tick) before it is abandoned. Every sign of progress restarts the window, so a child waiting on a multi-minute completion — the case that used to lose finished work — is never killed for taking long, while a child that has genuinely stopped moving is still caught (and an in-flight request is bounded independently by the per-call stale watchdog). `0` or a negative value disables the cap; the heartbeat staleness monitor below stays active either way.

At ~80% of an idle window the child receives a one-line `[delegation budget warning]` through its steer channel (delivered at its next iteration boundary) telling it how long it has been idle and to return its summary now, so a slow-but-recoverable child can wrap up instead of losing its context. The warning fires once per idle window and re-arms when progress resumes.

When a configured cap or the stale threshold fires, the child's result carries
structured timeout metadata alongside the error message so parents and hooks
can distinguish a stopwatch kill from other failures without parsing text:
`timeout_seconds` (whichever limit actually ended the wait — the stale
threshold when it pre-empts a longer configured cap, otherwise the cap),
`timed_out_after_seconds` (actual wall clock), `last_event_age` (how long
the child had been silent when the wait ended — the fast way to tell a slow
provider from a runaway), and `timeout_phase`
(`before_first_llm_call` when the child never reached its first request,
`after_llm_calls` otherwise). All four are `null` on non-timeout errors.

## Failure Visibility

A subagent that fails — non-retryable provider error (404/400), timeout, crash, or no usable output — is never silent:

- **CLI**: the delegation tree prints a one-line reason: `⚠️ Subagent failed — "your goal" after 12s: <reason>. Details: /agents, or ask me to retry with a smaller task.` A timeout prints `⚠️ Subagent timed out — "your goal" after 12s without finishing.` with the same kind of next step. Batch runs append the reason to the per-task `✗` completion line.
- **Gateway platforms** (Telegram, Discord, Slack, ...): the same clean line is delivered as a standalone chat notice, **even when `tool_progress` is off** for that platform.
- **Parent agent**: the tool result entry carries `status` `"failed"`, `"error"` (a crash) or `"timeout"` plus the full `error` text, so the model can react (retry, re-route, report).

Error text is reduced to the single most informative line (the exception message, not a traceback wall) and capped in length.

:::tip[Diagnostic dump on zero-call timeout]
If a subagent times out having made **zero** API calls (usually: provider unreachable, auth failure, or tool-schema rejection), `delegate_task` writes a structured diagnostic to `~/.hermes/logs/subagent-timeout-<subagent_id>-<timestamp>.log` containing the subagent's config snapshot, toolsets, prompt and schema sizes, activity summary, and stack traces for the worker and other live threads (not just the child's own) — a child parked waiting on a nested helper thread is indistinguishable from a slow provider without the full picture.
:::

## Stall Detection for Background Subagents

Background delegations are watched by a
**progress-based stall monitor** — on by default, zero config. Unlike a
wall-clock timeout, it never touches a child that is making progress, no
matter how long it runs.

The monitor samples each detached child's progress signals — API-call count,
current tool, and last-activity timestamp (which ticks on **every streamed
token**, tool transition, and API-call boundary, so a child mid-stream on a
long response always counts as alive):

1. **Progressing children are never touched.** Any advancing signal resets
   the clock.
2. A child whose progress is completely frozen past the stale threshold
   (450s idle, 1200s while inside a tool — legitimately slow terminal
   commands and web fetches get the higher ceiling) is **interrupted** and
   given a 120s grace window. A child that unwinds in time delivers its
   partial results through the normal completion path.
3. A child that never returns is force-finalized with a terminal `stalled`
   completion event, so the owning session hears an outcome instead of
   going silent, and the async slot frees for new work.

The `stalled` event carries structured metadata mirroring the sync-path
timeout fields: `stalled_after_quiet_seconds`, `stall_threshold_seconds`,
`stall_phase` (`idle` / `in_tool`), and `stall_grace_seconds`.

This closed a long-standing failure mode where a wedged background child
left its session looking dead until a process restart. The underlying wedge
(children hanging at their first API call after multi-day gateway uptime)
was also fixed at the root: delegated children now run their OpenAI-wire
API requests inline on their own conversation thread instead of a nested
worker thread — the layer where the wedge lived. The stall monitor remains
as the safety net for anything else.


## Monitoring Running Subagents (`/agents`)

The TUI ships a `/agents` overlay (alias `/tasks`) that turns recursive `delegate_task` fan-out into a first-class audit surface:

- Live tree view of running and recently-finished subagents, grouped by parent
- Per-branch cost, token, and file-touched rollups
- Kill and pause controls — cancel a specific subagent mid-flight without interrupting its siblings
- Post-hoc review: step through each subagent's turn-by-turn history even after they've returned to the parent

### Live activity above the composer

The classic CLI, TUI, and Desktop automatically show live subagents above the composer (Desktop's Simple interface mode hides the section). You can keep writing while watching the live count, task names, elapsed time, and latest activity. The terminal dock limits visible rows according to screen height and shows how many additional workers are hidden; Desktop lists every live worker in a scrolling section.

| Surface | Expand and inspect | Control a selected worker |
|---|---|---|
| Classic CLI | **Ctrl+T** (or **F6**) opens the full-screen live roster; arrows select, **Enter** opens the transcript tail, **PgUp/PgDn** scroll | **s** opens a separate steering input; **x**, then **y** requests stop |
| TUI | **Ctrl+T** or `/agents` opens the full-height tree; **Enter/t** opens the live transcript tail; **d** opens rich detail (archived/replay Enter still opens detail) | **e** opens steering; **x** stops the selected worker; **X** stops its subtree |
| Desktop | Expand **Subagents** above the composer, then select a worker to inspect its activity and details | **Steer** queues guidance; **Stop** requests interruption for that worker |

Closing the terminal monitor returns to your existing composer draft. Steering uses its own input and acknowledges **queued**, not delivery: the child consumes guidance at a checkpoint. Stop does not interrupt unrelated siblings.

**Background processes share the dock.** Anything the agent starts with `terminal(background=true)` (a build, a test run, a dev server, a CI poller) appears in a **Processes** block under the subagent rows the moment it spawns — `⚙ <command> · 42s · last: <latest output line>` — and flips in place to `✔ exit 0` / `✘ exit 1` / `✘ killed` when it ends, then leaves the dock about 60 seconds later (the completion notification in the conversation is the durable record). In the Classic CLI monitor, process rows sit under the agents: **Enter** shows the process log tail and **x** stops that one process; processes cannot be steered. The TUI `/agents` overlay lists the same block under the spawn tree (`/stop` ends every background process). Desktop shows the same processes as tiles above the composer.

Press **Ctrl+R** in the Classic CLI or TUI composer to toggle the dock between its multi-row preview and a single shaded summary line. **F7** remains an optional alias when the terminal forwards function keys. The summary retains the live count and expand/restore hints, adding activity when space permits. Typing and sending remain available; opening and closing the monitor preserves your draft and insertion point. This is a local presentation choice, not a saved config change.

The live transcript tail is a bounded recent excerpt, not an unlimited conversation browser. A child leaving the live registry leaves the dock; completion messages and the TUI/Desktop history views remain the place to review finished work. Latest activity is an observation, not a percentage-complete estimate.

The classic CLI's `/agents` and `/tasks` commands still print a text summary; **Ctrl+T** (or **F6**) is the immediate interactive monitor, including while the parent is busy. See [TUI — Slash commands](../tui.mdx#slash-commands).

On every gateway platform (Telegram, Discord, Slack, ...),
`/agents` also lists **background delegations with live per-child activity**,
sampled directly from each running child:

```
**Background delegations:** 1
- `deleg_ab12cd34` · running · research the delegation stall monitor
  - child 1: 4 api calls · `web_search` · active 12s ago
  - child 2: 7 api calls · between turns · active 3s ago
```

The classic CLI prints its own form of these rows when it runs the agent in
its own process, and only the count (`Background delegations: 1 running`) when it is
attached to a gateway session.

A delegation the stall monitor has flagged shows as
`stalling · no progress 450s`, and long-quiet-but-healthy
children show their quiet time so you can tell "slow" from "stuck" at a
glance.

## Steering a Running Subagent

Interrupting a child throws away its in-flight work; often you just want to redirect it.

### From the parent agent (model-facing)

The parent agent orchestrates its own running children with the same `delegate_task` tool it spawned them with — no separate control tool:

```json
{"action": "list"}
{"action": "steer", "subagent_id": "sa-0-1a2b3c4d", "message": "focus on pricing instead"}
{"action": "stop",  "subagent_id": "sa-0-1a2b3c4d"}
```

- **`list`** returns the conversation's live children: `subagent_id`, goal, status, `running_seconds`, `accepting_steer`, and the live transcript path. Ids also come back in the spawn dispatch response as `subagent_ids`.
- **`steer`** queues a course correction into a running child without stopping it (delivery semantics below).
- **`stop`** ends a child early at its next iteration boundary; the partial result still re-enters the conversation as a normal completion message.

Control actions run synchronously in-turn (never backgrounded), are scoped to the caller's own spawn tree — a conversation can never see or control another session's children — and never consume the per-turn subagent spawn cap, so `stop` keeps working even after the cap is hit.

**Continue a finished child.** `{"action": "continue", "subagent_id": "sa-0-1a2b3c4d", "message": "now add tests for it"}` gives a child that already returned its result a follow-up. The child is rebuilt on the same route (model, provider, agent) and toolsets, its history is loaded from its saved transcript, and `message` becomes its next turn; it keeps its `subagent_id` and session (the transcript appends, like `--resume`) and runs as a new background delegation with its own `delegation_id`, so the result arrives as a normal completion. A still-running child is refused with a pointer to `steer`, and so is a child whose inherited route now resolves to a different provider or endpoint because the parent switched since it ran. Only the owning conversation (or an ancestor in its spawn tree) can continue a child; background processes it started are gone, so it gets a fresh terminal, which starts in the directory and worktree the child stopped in. A continue is an ordinary dispatch: a closed chat, `max_concurrent_children`, `max_spawn_depth` and the spawn pause all refuse it the same way they refuse a spawn. A `stop` recorded on the pending claim prevents the child from starting; the continue reports `interrupted`. Once the child registers, Stop requests a cooperative interrupt. If the store is busy and Stop cannot be recorded or delivered, the child may still run. If the child's run record cannot be written (a busy or failing `state.db`), a stop could not be checked, so the continue does not run either: it reports `error`, and you can continue the child again. It is not offered in one-shot sessions or managed worker sessions.

**Resumable after a restart or crash.** Every child also keeps a durable record in the agent's `state.db`, so `continue` works after a gateway restart, a hard kill or a PC crash, not only while the process still remembers it. After a restart the child's route is re-resolved from its own routing request and must land on the same provider and endpoint. A child that did not complete and was not stopped by you or its parent (gateway shutdown, a crash, a usage limit, a provider refusal) is *resumable*: its completion entry carries `resume_mode`, and a limit failure also carries `failure_resets_at` (and `usage_limit` on a plan window) so you know when continuing can succeed. `resume_mode` is one of:

| `resume_mode` | Typical cause | What continuing needs |
|---|---|---|
| `AUTO_AT` | usage/rate limit with a reset time, transient provider errors | wait until `failure_resets_at` |
| `AUTO_ON_BOOT` | gateway shutdown, crash or hard kill | nothing; check git state and the last tool before re-running side effects |
| `ON_FIX` | credits, auth, model access, account policy, request-shape errors | you fix the cause first |
| `REPAIR_THEN_CONTINUE` | the conversation no longer fits, or an image/reasoning part is rejected | the transcript needs repairing first |
| `HANDOFF` | a provider safety refusal of this conversation | another model, or the parent takes the work over |

A resumable child's worktree (where its terminal was when it stopped, plus any worktree it created) is kept from the startup worktree sweep while its record lives: `delegation.resumable_ttl_hours` (default 48), at most `delegation.max_resumable` (default 32) per agent; beyond the cap the oldest loses its pin first. When the pin ends the normal sweep archives the tree to `refs/hermes/archive/` before removing it. Completed children and children you stopped are not pinned. Nothing resumes on its own unless you opt in with `delegation.auto_resume: true` (default `false`, see below).

### Automatic resume (`delegation.auto_resume`, opt-in)

With `delegation.auto_resume: true` the gateway continues stopped background children on its own, through the same claim and `continue` path as `action='continue'`, on the child's own conversation and worktree, with a message naming the real cause ("Your run was stopped by a provider limit (rate_limit); continue where you left off."). A gateway checks every agent it serves every 15 seconds, each under that agent's own configuration, credentials and `state.db`.

- **What resumes:** `AUTO_AT` children once their limit's reset time has passed, and `AUTO_ON_BOOT` children (gateway shutdown, crash, hard kill) once the gateway is back up.
- **What never resumes:** `ON_FIX`, `REPAIR_THEN_CONTINUE` and `HANDOFF` children (credits, auth, model not found, refusals, deterministic request errors), children you or the parent stopped, children whose stop did not promise a resume (stopped while `auto_resume` was off, or under a parent no gateway serves, such as a classic local CLI: those get the manual `continue` hint), expired records, records whose worktree pin was dropped by `max_resumable`, and nested children (an orchestrator subagent's own workers; that orchestrator resumes instead).
- **Silent while it waits.** A stop that is promised an automatic resume sends the parent no completion. `delegate_task(action='list')` shows the child as `waiting_to_resume` with a note such as "waiting to resume at 14:05 (attempt 1 of 2); gives up at 19:40". In a batch where only some children wait, the completion lists the waiting ones with that same status, and the failed-delegations view does not count them as failed.
- **One report at the end.** The parent hears once per child: the resumed run's own result, or ONE terminal failure when the scheduler gives up. It gives up when 2 automatic attempts are used, when `delegation.auto_resume_deadline_minutes` (default 360) has passed since the child's first stop, when the limit's reset is known to land after that deadline (it gives up at once), or when a permanent reason appears (for example its worktree pin was dropped). A child already promised a resume still gets its one failure when `auto_resume` is turned off while it waits, or when its record reaches `delegation.resumable_ttl_hours` first; `/stop`, a session end and `action='stop'` still cancel it while `auto_resume` is off. The failure carries the reason, the child's last summary, the tail of its transcript, and how to continue it by hand (`delegate_task(action='continue', subagent_id=..., message=...)`) or re-dispatch it. A crash during the last attempt reports that same give-up, not a generic "outcome unknown".
- **Explicit cancel only.** Only these cancel a waiting resume (the record becomes `superseded`, or `stopped` for `stop`; it can still be continued by hand until its TTL):
  - `delegate_task(action='stop', subagent_id=...)` on the waiting child: it never resumes and its worktree pin is released (the transcript stays);
  - the parent continued the child itself;
  - the parent conversation was stopped (`/stop`), reset (`/new`), closed, deleted, or no longer exists to receive the result.
  Other work the parent starts, including new subagents in the same repository, does not cancel it. These decisions also win while a resume is starting: the scheduler claims the record and re-checks them in one `state.db` transaction, and checks again right before the child runs, so a stop, `/stop` or `/new` that lands meanwhile cancels it (the attempt is not counted). A child that is already running is stopped like any other, with `delegate_task(action='stop')`.
- **No duplicate of a waiting child.** A spawn whose goal is exactly (ignoring surrounding whitespace) the goal of one of the parent's children that is waiting to resume is refused with a tool error naming that `subagent_id`, when it resumes, and the two ways forward: wait for it, or `delegate_task(action='stop', subagent_id=...)` first and then re-dispatch. In a batch only that task is refused; its siblings run. The guard is off when `auto_resume` is off, and it stops refusing once that child is past its deadline or out of attempts, even before the scheduler has delivered its give-up.
- **Unconfirmed side effects.** The resume message tells the child: if its last tool call has no recorded result and it cannot establish whether that call ran, it must not repeat it and must finish with a result that starts with `BLOCKED:` naming that call. Repeating such a call identically is refused. If the resumed child tried one, its result entry reports `status: "blocked"`, `exit_reason: "blocked_by_effect_fence"` and `effect_fence.refused_tools` (tool names only, never arguments), even when the child's own summary reads as a success.
  A parent stopped by the same limit is simply woken by the resumed children's results (the usual unattended-wake limit applies).
- **Lost spawn replies.** Re-sending a `delegate_task` call under the same tool call id returns the original receipt (`replayed: true`) and starts nothing new. If Hermes crashed while that call was being admitted, the delegation ledger decides. A run the ledger recorded is replayed. A call whose process died before any child could start runs again. Anything else is refused as unconfirmed. Internal callers that pass no tool call id, such as `/review`, are not covered. Receipts are retained for 7 days.
- **Bounded:** at most 2 automatic attempts per child, counted before each attempt runs, so a child whose resume crashes the gateway every time stops after two boots; the record says why. A resume that hits the limit again goes back to waiting with its attempt counted. Resumes stay within the agent's own `delegation.max_concurrent_children` (counting that agent's running background units only), wait while delegation spawning is paused, run on the parent conversation's own model route (its `/model` choice, channel override or launch policy), and children waiting on the same reset are started one per provider endpoint per pass (15 s apart) rather than all at once.
- **Cost:** a resumed child spends tokens with nobody watching, and so does the parent turn its result starts. Leave it off where unattended spend is not wanted.

### From the TUI / gateway (session-facing)

`steer_subagent(subagent_id, text)` in `agent/subagents/registry.py` is the redirection-side mirror of `interrupt_subagent()`: it queues text into a live child through the same mechanism as [`/steer`](../../reference/slash-commands.md) — the text is delivered as a user message after the child's current tool batch, the in-flight tool call is never cut, and the child sees it as an out-of-band user message. Programmatic hosts reach it through the session-scoped `subagent.steer` gateway RPC, which sits beside `subagent.interrupt`:

```json
{"method": "subagent.steer", "params": {"session_id": "owning-ui-session", "subagent_id": "sa-0-1a2b3c4d", "text": "focus on pricing instead"}}
```

Subagent ids come from `delegation.status` (or `list_active_subagents()`) — the same place `subagent.interrupt` gets them. The gateway accepts steering only from the exact live UI/gateway session that spawned the child. A missing, foreign, ambiguous, or stale/recycled session identity is rejected; knowing a global subagent id is not authority. Direct in-process callers retain the unscoped helper contract deliberately.

**Queued is not delivered, but it is never synthetic success.** A `"queued"` response means the text was accepted before the child's completion boundary, not necessarily that the child has seen it. Acceptance and completion are synchronized: either the child can still consume the text, or its exact text is drained into the result as `pending_steer`. Calls after closure return `"rejected"`. If a child accepted the steer but had already produced its final answer, the completion entry the parent receives retains it as `missed_steer`, with a note appended to the summary:

```
[steer did not land — the subagent finished before it could be delivered: focus on pricing instead]
```

So the parent (or the operator driving it) can tell a steered child from one that finished on the old instructions, and re-issue the guidance as a follow-up instead of trusting that it landed.

## Live Transcripts

Every `delegate_task` dispatch also creates one **append-only, human-readable log per task** so you (or the parent agent) can watch a subagent work in real time instead of waiting for the consolidated summary:

```
<hermes_home>/cache/delegation/live/<delegation_id>/task-<n>.log
```

The dispatch response includes the paths as `live_transcripts`, and the files are pre-created at dispatch time, so this works immediately:

```bash
tail -f ~/.hermes/cache/delegation/live/deleg_ab12cd34/task-0.log
```

Each line is timestamped and shows the child's assistant text, thinking snippets, tool calls (`-> tool_name({args})`), tool results, and a final status marker. A `manifest.json` in the same directory describes the batch (goals, task count, per-task status). The logs persist after completion — they are a compact operational record alongside the summary (long lines are truncated and credentials redacted; the child's stored session holds the full text) — and directories older than 7 days are pruned automatically on new dispatches. Because they live under `cache/delegation`, they are also readable from remote terminal backends (Docker/Modal/SSH).

## Depth Limit and Nested Orchestration

By default, delegation is **flat**: a parent (depth 0) spawns children (depth 1), and those children cannot delegate further. This prevents runaway recursive delegation.

For multi-stage workflows (research → synthesis, or parallel orchestration over sub-problems), raise `delegation.max_spawn_depth` so children become **orchestrators** that *can* delegate their own workers:

```yaml
delegation:
  max_spawn_depth: 2   # children (depth 1) may spawn leaf grandchildren (depth 2)
```

- The runtime decides from depth: a child keeps the `delegation` toolset while its depth is below `max_spawn_depth`. `delegate_task` has no `role` parameter; a call that still passes one is accepted and the value is ignored.
- `max_spawn_depth: 1` (default): flat, every child is a leaf. `2` lets children spawn leaf grandchildren; 3+ allows deeper trees. There is no upper ceiling — cost is the practical limit.
- `delegation.orchestrator_enabled: false`: global kill switch that makes every child a leaf regardless of `max_spawn_depth`.

**Cost warning:** With `max_spawn_depth: 3` and `max_concurrent_children: 3`, the tree can reach 3×3×3 = 27 concurrent leaf agents. Each extra level multiplies spend — raise `max_spawn_depth` intentionally.

**One-shot runs are capped separately.** `hermes chat -q` / `--oneshot` sessions may spawn at most `delegation.oneshot_max_children` subagents in total (default `2`, `0` = unlimited). A one-shot run has no later turn to receive results, and in benchmark trajectories most of its spawns were "independently review my own work" rather than parallel work — each such child re-pays a cold system prompt and re-reads the repo. Interactive and gateway sessions are unaffected. Because a one-shot joins its children inside the `delegate_task` call, its schema leaves out the live-control parameters (`action` list/steer/stop, `subagent_id`, `message`).

## Finite chat runs

When chat answers and exits (`-Q`, `chat --oneshot`, or a query with non-TTY
stdio), `delegate_task` waits for its children and returns their results to the
parent in the same turn. Batch children still run in parallel, subject to
`delegation.max_concurrent_children`. The parent can use those results in its
final response before the CLI exits.

- **Automatic joining:** no opt-in or background-mode override is needed.
  Interactive TTY chat keeps background delegation; messaging sessions follow
  `delegation.gateway_mode` (see below).
- **Per-input policy:** the CLI records finite consumption with the admitted prompt,
  including when resuming an interactive session. It does not change that session's
  creation policy, sibling viewers, or the daemon environment.
- **Existing safeguards:** delegation limits, timeouts, cancellation, and
  `approvals.single_query_mode` (`-q` turns; `hermes -z` turns are unattended) still apply.
  Joining does not auto-approve commands or guarantee successful child outcomes.
  Inspect results and verify artifacts. Managed/safe workers still reject child
  delegation until their child-registration contract is available.
- **Separate limits:** `--run-budget` remains unsupported by gateway chat; it is not
  required for joining. `terminal.oneshot_completion_wait_seconds` is not a
  delegation timeout. Canonical terminal notifications remain gateway-owned.

Closing the CLI detaches rather than terminating its gateway-owned turn. Child
execution is still process-local to that owner: use a durable scheduler for work
that must survive an owner restart.

## Messaging chats without interim messages

On a messaging platform, a background delegation tells the parent to send a one-line
status and end its turn. When `display.interim_assistant_messages` is off for that
platform, that status is the turn's final answer, so the chat would receive a "working
on it" message and then the real answer as a second message. `delegation.gateway_mode`
controls this:

```yaml
delegation:
  gateway_mode: auto   # auto (default) | inline | background
```

- **`auto`:** a messaging chat whose resolved `display.interim_assistant_messages` is off
  (global value, `display.platforms.<platform>` override or the platform's default) joins
  its children inside the turn. The parent waits in the `delegate_task` call, gets the
  results there, and sends one completed answer. Chats with interim messages on, the API
  server, local sessions and webhooks keep background delegation.
- **`inline`:** every gateway session joins its children inside the turn.
- **`background`** (alias `async`): every gateway session keeps background delegation.

An inline session's `delegate_task` says results return in the call and leaves out the
live-control parameters (`action` list/steer/stop, `subagent_id`, `message`), the same
schema as a one-shot run. While it waits, the typing indicator stays on and the turn
behaves like any long tool call. `/stop` stops the children, and so does a follow-up
message under the default `busy_input_mode: interrupt` (each child returns an interrupted
result with its partial output); under `queue` the follow-up waits for the turn.
Nested delegation is unchanged.

Inline turns that run past `agent.gateway_notify_interval` (180 seconds by default) still
get the periodic "still working" notice, which `display.long_running_notifications`
controls separately and which is on by default for Telegram, Discord and WhatsApp, and off for Slack.
For a single message per turn, also set it to `off` for that platform (`generic` only
changes the notice's wording):

```yaml
display:
  interim_assistant_messages: false
  platforms:
    telegram:
      long_running_notifications: false
```

The mode is part of a session's tool schema, which is pinned with the conversation. A
change to `gateway_mode` or to `interim_assistant_messages` applies from the next session
(`/new`). A running chat keeps the mode it started with across gateway restarts, agent
cache evictions, context compaction and `/reload mcp`. A scheduled heartbeat turn mutes
interim messages only for itself and does not change the chat's mode. One exception: the
first turn after a Hermes update rebuilds the session's tool definitions from the new
code, so the chat adopts the current setting at that turn.

Listing `delegate_task` in `tools.tool_search.defer` turns inline off for that session:
the model loads the regular (background) `delegate_task` schema through `tool_describe`,
and delegation follows the schema the model sees.

## Lifetime and Durability

:::warning[Background completion durability is not durable execution]
Top-level model-facing `delegate_task` calls run in the background automatically where the session supports later delivery. Hermes returns a handle immediately, and the result re-enters the conversation after the child or batch finishes. Orchestrator subagents wait for their workers in the current turn because they must synthesize those results before returning. Stateless request/response endpoints fall back to synchronous execution when they cannot deliver a detached result later.

- Normal follow-up messages do not cancel background children, and neither does stopping the current turn: Ctrl+C, Esc, the Desktop/TUI Stop button and an ACP cancel end only the turn. The `/stop` command (gateway `/stop` — also when the session is idle after the dispatching turn ended — or CLI `/stop`) ends the session's running background delegations, and closing or resetting the owning session does the same.
- Explicit session close/reset interrupts that session's background children. When the CLI or TUI connects to a gateway, the gateway owns the session. When the last viewer exits or runs `/new` (a TUI resume switch counts too), the gateway interrupts that session's background children at once and blocks new ones while the session is closing. A plain detach cancels nothing: closing Desktop, a dropped connection, or exiting while another viewer is still attached leaves the work running. Background processes (`terminal(background=true)`) end when their session ends, unless they were started with `persist_on_release=true`.
- **Stop one child** with `delegate_task(action="stop", subagent_id=...)`. Its synchronous workers are interrupted first. An interrupted child returns `status="interrupted"` and `exit_reason="interrupted"`. If the child produced text, `summary` keeps its last message and the interrupt placeholder goes in `error`. The unit reports under the normal delivery rules once its other children finish.
- **Stop the session.** When the gateway records an explicit stop (`/stop`, including from a connected CLI or TUI, `/new`, `/reset`, or the last viewer closing the session), it suppresses delivery for each still-running completion unit with at least one child registered in durable storage. Hermes saves the **whole unit's** late result without queuing a turn or note, even after a restart. A standalone CLI `/stop` interrupts children without suppressing delivery.
- **Normal delivery.** A background completion or a `notify_on_complete` process exit can start a parent turn in a CLI, TUI, Desktop or web session even when no viewer is attached. If the chat has closed, results still eligible for delivery (for example, a completion queued before the close) become notes for the next turn to read after `hermes chat --resume`. A watch-pattern notice, the early per-task failure notice and a manual cron run's result (`cronjob_manage(action='run')`) are also notes while no viewer is attached. Messaging chats have no viewers: eligible completions start a turn.
- A result with a failed child (an error, a timeout, a provider refusal, a stuck child a stall watchdog had to stop, or an unknown outcome after a restart) wakes the parent at most three times in a row while nobody is watching: a further failure is written as a note until you attach or send a message, so a parent that keeps re-dispatching into the same failure cannot loop. Successful results and `notify_on_complete` process exits (whatever their exit code) have no such limit. When a child failed for a reason that repeats on the same model (a safety-filter refusal `content_policy_blocked`, billing, authentication, an unknown model), the result tells the parent not to re-dispatch it unchanged: use a different model, or report it.
- A Hermes process restart does **not** resume a running child unless `delegation.auto_resume` is on. Its attempt becomes `unknown` because Hermes cannot prove which side effects happened. The child stays continuable with `action="continue"` for `delegation.resumable_ttl_hours`.
- A child that completed before restart and whose result is still pending delivery is restored and routed back through the owning session's normal checks.

For **durable execution** that must survive session closure or process restart, use:

- `cronjob_manage` (action=`create`) — schedules a separate agent run; immune to parent-turn interrupts.
- `terminal(background=true, persist_on_release=true)` — a shell command that outlives its session (session end, `/new`, compression). A gateway or host shutdown still ends it.
:::

## Key Properties

- Each subagent gets its **own terminal session** (separate from the parent)
- Subagents inherit the parent's enabled toolsets; the model cannot select or widen them per call
- **Nested delegation is opt-in** — children can delegate further only when `max_spawn_depth` is raised from its default of 1 (flat); the runtime decides from depth. Disable globally with `orchestrator_enabled: false`.
- Leaf subagents **cannot** call: `delegate_task`, `clarify`, `memory`, `send_message`, `cronjob_manage`, `desktop_project`. Orchestrator subagents retain `delegate_task` but keep the other blocks. Both roles retain `execute_code` (programmatic tool calling) so children can batch mechanical work instead of burning reasoning iterations.
- **Cancellation follows ownership** — `/stop` or closing/resetting the owning session ends its background children and the synchronous descendants beneath them; see [Lifetime and Durability](#lifetime-and-durability) for what reaches the parent
- Only the final summary enters the parent's context, keeping token usage efficient
- Subagents inherit the parent's **API key, provider configuration, and credential pool** (enabling key rotation on rate limits)

## Worktree Isolation

By default, subagents share the parent's working directory — fine for research
and read-heavy work, but parallel children editing the same repo can collide.
Set `delegation.worktree_isolation: true` to give each child its own git
worktree, branched from the repo's current `HEAD` (inspired by Muse Code's
`--subagent-worktree-isolation`):

```yaml
delegation:
  worktree_isolation: true   # default: false
```

With isolation on:

- Each child starts its terminal in `<repo>/.worktrees/subagent-<id>` on its
  own branch `hermes-subagent/subagent-<id>`, and its goal message tells it to
  work and commit there.
- The parent's checkout stays untouched; children can't clobber each other's
  edits.
- When a child finishes, its result entry gains a `worktree` field reporting
  `path`, `branch`, `commits` (ahead of the base), and `dirty`. The parent
  reviews or merges each branch (`git log <branch>`, `git merge <branch>`).
- A worktree left with **no commits and a clean tree is pruned automatically**
  (`pruned: true`). A worktree holding commits or uncommitted edits is
  archived to a `refs/hermes/archive/…` ref and removed, with its branch kept;
  the entry's `note` gives the `hermes worktree restore` command. With
  `worktrees.archive_dirty: false` such a worktree stays on disk.
- Pruning requires proof. If a git inspection probe fails — or finalization
  itself errors — the worktree and branch are kept and the entry carries
  `inspection_failed: true` plus a `note` — `commits`/`dirty` are then
  defaults, not measurements, so inspect the worktree rather than assuming
  the child produced nothing.

Scope: opt-in, git-only, and local-terminal-backend-only. In a non-git
directory, on docker/ssh/modal backends, or if worktree creation fails, the
setting degrades silently to today's shared-workspace behavior — never an
error.

## Delegation vs execute_code

| Factor | delegate_task | execute_code |
|--------|--------------|-------------|
| **Reasoning** | Full LLM reasoning loop | Just Python code execution |
| **Context** | Fresh isolated conversation | No conversation, just script |
| **Tool access** | All non-blocked tools with reasoning | 7 tools via RPC, no reasoning |
| **Parallelism** | 10 concurrent subagents by default (configurable) | Single script |
| **Best for** | Complex tasks needing judgment | Mechanical multi-step pipelines |
| **Token cost** | Higher (full LLM loop) | Lower (only stdout returned) |
| **User interaction** | None (subagents can't clarify) | None |

**Rule of thumb:** Use `delegate_task` when the subtask requires reasoning, judgment, or multi-step problem solving. Use `execute_code` when you need mechanical data processing or scripted workflows.

## Configuration

```yaml
# In ~/.hermes/config.yaml
delegation:
  # max_iterations: null                    # Max turns per child (default: null = unlimited; a positive int caps)
  # max_concurrent_children: 10             # Parallel children per batch (default: 10)
  # independent_completions: false          # true = each task/group returns as it finishes (default: one message per call)
  # gateway_mode: auto                      # auto | inline | background (see Messaging chats without interim messages)
  # worktree_isolation: false               # Give each child its own git worktree (see Worktree Isolation above)
  # max_spawn_depth: 1                      # Tree depth (floor 1, no ceiling, default 1 = flat). Raise to 2 to allow orchestrator children to spawn leaves; 3+ for deeper trees.
  # orchestrator_enabled: true              # Disable to force all children to leaf role.
  # resumable_ttl_hours: 48                 # How long a stopped child stays continuable after a restart, worktree kept
  # max_resumable: 32                       # Resumable children per profile whose worktree is kept (oldest unpinned first)
  # auto_resume: false                      # Opt-in: the gateway resumes limit/restart-stopped children itself (spends tokens unattended)
  # auto_resume_deadline_minutes: 360       # Give up (one failure to the parent) this long after a child's first stop
  model: "google/gemini-3-flash-preview"             # Optional provider/model override
  provider: "openrouter"                             # Optional built-in provider

# Or use a direct custom endpoint instead of provider:
delegation:
  model: "qwen2.5-coder"
  base_url: "http://localhost:1234/v1"
  api_key: "local-key"
  # api_mode: "anthropic_messages"  # Optional. Wire protocol override for base_url ("chat_completions", "codex_responses", or "anthropic_messages"). Empty = auto-detect from URL (e.g. /anthropic suffix). Set explicitly for endpoints the heuristic can't classify (Azure AI Foundry, MiniMax, Zhipu GLM, LiteLLM proxies, …).

# Send per-child request settings on every subagent API call — e.g. OpenRouter
# routing hints when delegating straight to openrouter.ai via base_url:
delegation:
  model: "deepseek/deepseek-v4-flash-0731"
  base_url: "https://openrouter.ai/api/v1"
  api_key: "sk-or-..."
  request_overrides:
    extra_body:
      provider:
        sort: throughput   # children route to the fastest OpenRouter provider
```

When `base_url` points at an Anthropic-compatible endpoint — for example a path ending in `/anthropic`, an Azure Foundry Claude route, or a MiniMax `/anthropic` proxy — `api_mode` is auto-detected as `anthropic_messages` so the subagent uses the right wire format without you setting anything. Set `api_mode` explicitly when the auto-detection guess is wrong (rare).

Subagents compact where their parent does: at `compression.threshold` × window (0.50 by default), or the global `compression.threshold_tokens` cap when one is set and lower. `delegation.compression_threshold_tokens` (default `0`, off) adds an optional absolute cap on a child's compaction *trigger*, applied as the lower of it and the ratio threshold; it never touches the request payload or the parent. A token count of at least 16000 enables it; `true` or `"200k"` are config errors that are warned and ignored. It stays off by default because a replay of a 1,393-agent run put 200K–400K caps within 5% of each other in cost once cache prefixes are intact, and every compaction is a chance to lose detail.

`delegation.request_overrides` works on **all three** resolution branches — direct `base_url`, named `provider`, and pure inherit — so it always takes effect. Top-level keys are API kwargs (e.g. `service_tier`); an `extra_body` sub-dict is merged into the request's `extra_body`. Explicit values merge **over** runtime- or parent-derived overrides: explicit top-level keys win, and `extra_body` is deep-merged one level, so a provider's own request personality (e.g. `thinking: {type: disabled}`) survives unless your key redefines it. See [Configuration → Delegation](../configuration.mdx#delegation) for details.

:::tip
The agent handles delegation automatically based on the task complexity. You don't need to explicitly ask it to delegate — it will do so when it makes sense.
:::
