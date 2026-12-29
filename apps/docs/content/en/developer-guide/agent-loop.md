---
sidebar_position: 3
title: "Agent Loop Internals"
description: "Detailed walkthrough of AIAgent execution, API modes, tools, callbacks, and fallback behavior"
---

# Agent Loop Internals

The core orchestration engine is the `AIAgent` class. `run_agent.py` is now a thin facade: the loop itself lives in `agent/conversation_loop.py`, each turn phase in `agent/turn_*.py` (iteration prep, API call, API error, overflow, truncation, recovery), constructor wiring in `agent/agent_init.py`, and everything from prompt assembly to tool dispatch to provider failover in focused `agent/*.py` modules mixed into `AIAgent`.

## Core Responsibilities

`AIAgent` is responsible for:

- Assembling the effective system prompt and tool schemas via `prompt_builder.py`
- Selecting the correct provider/API mode (chat_completions, codex_responses, anthropic_messages)
- Making interruptible model calls with cancellation support
- Executing tool calls (sequentially or concurrently via thread pool)
- Maintaining conversation history in OpenAI message format
- Handling compression, retries, and fallback model switching
- Tracking iteration budgets across parent and child agents
- Flushing persistent memory before context is lost

## Two Entry Points

```python
# Simple interface — returns final response string
response = agent.chat("Fix the bug in main.py")

# Full interface — returns dict with messages, metadata, usage stats
result = agent.run_conversation(
    user_message="Fix the bug in main.py",
    system_message=None,           # auto-built if omitted
    conversation_history=None,      # auto-loaded from session if omitted
    task_id="task_abc123"
)
```

`chat()` is a thin wrapper around `run_conversation()` that extracts the `final_response` field from the result dict.

## API Modes

Hermes supports five API execution modes, resolved from provider selection, explicit args, and base URL heuristics:

| API mode | Used for | Client type |
|----------|----------|-------------|
| `chat_completions` | OpenAI-compatible endpoints (OpenRouter, custom, most providers) | `openai.OpenAI` |
| `codex_responses` | OpenAI Codex / Responses API | `openai.OpenAI` with Responses format |
| `anthropic_messages` | Native Anthropic Messages API | `anthropic.Anthropic` via adapter |
| `bedrock_converse` | AWS Bedrock Converse API | `boto3` Bedrock runtime client via `agent/bedrock_adapter.py` |
| `codex_app_server` | Codex app-server (JSON-RPC over stdio) | `agent/transports/codex_app_server.py` |

The mode determines how messages are formatted, how tool calls are structured, how responses are parsed, and how caching/streaming works. All modes converge on the same internal message format (OpenAI-style `role`/`content`/`tool_calls` dicts) before and after API calls.

**Mode resolution order:**
1. Explicit `api_mode` constructor arg (highest priority)
2. Provider-specific detection (e.g., `anthropic` provider → `anthropic_messages`)
3. Base URL heuristics (e.g., `api.anthropic.com` → `anthropic_messages`)
4. Default: `chat_completions`

## Turn Lifecycle

Each iteration of the agent loop follows this sequence:

```text
run_conversation()
  1. Generate task_id if not provided
  2. Append user message to conversation history
  3. Build or reuse cached system prompt (system_prompt.py + prompt_builder.py)
  4. Check if preflight compression is needed (>50% context)
  5. Build API messages from conversation history
     - chat_completions: OpenAI format as-is
     - codex_responses: convert to Responses API input items
     - anthropic_messages: convert via anthropic_adapter.py
  6. Inject ephemeral prompt layers (budget warnings, context pressure)
  7. Apply prompt caching markers if on Anthropic
  8. Make interruptible API call (_interruptible_api_call)
  9. Parse response:
     - If tool_calls: execute them, append results, loop back to step 5
     - If text response: persist session, flush memory if needed, return
```

### Message Format

All messages use OpenAI-compatible format internally:

```python
{"role": "system", "content": "..."}
{"role": "user", "content": "..."}
{"role": "assistant", "content": "...", "tool_calls": [...]}
{"role": "tool", "tool_call_id": "...", "content": "..."}
```

Reasoning content (from models that support extended thinking) is stored in `assistant_msg["reasoning"]` and optionally displayed via the `reasoning_callback`.

### Message Alternation Rules

The agent loop enforces strict message role alternation:

- After the system message: `User → Assistant → User → Assistant → ...`
- During tool calling: `Assistant (with tool_calls) → Tool → Tool → ... → Assistant`
- **Never** two assistant messages in a row
- **Never** two user messages in a row
- **Only** `tool` role can have consecutive entries (parallel tool results)

Providers validate these sequences and will reject malformed histories.

## Interruptible API Calls

API requests are wrapped in `_interruptible_api_call()` which runs the actual HTTP call in a background thread while monitoring an interrupt event:

```text
┌────────────────────────────────────────────────────┐
│  Main thread                  API thread           │
│                                                    │
│   wait on:                     HTTP POST           │
│    - response ready     ───▶   to provider         │
│    - interrupt event                               │
│    - timeout                                       │
└────────────────────────────────────────────────────┘
```

When interrupted (user sends new message, `/stop` command, or signal):
- The API thread is abandoned (response discarded)
- The agent can process the new input or shut down cleanly
- No partial response is injected into conversation history

## Tool Execution

### Sequential vs Concurrent

When the model returns tool calls:

- **Single tool call** → executed directly in the main thread
- **Multiple tool calls** → executed concurrently via `ThreadPoolExecutor`
  - Exception: tools marked as interactive (e.g., `clarify`) force sequential execution
  - Results are reinserted in the original tool call order regardless of completion order
  - Each result is written to the session DB as soon as it finishes, so a crash mid-batch keeps
    every finished result; stored rows are in finish order and replay puts them back in call order
    (`session_rules/tool_result_order.py`). Completion events carry the call's `tool_call_id` and
    arrive in completion order
  - The tool-loop guardrail observes results in call order: a result that finished ahead of an
    earlier call is observed once that call is, and no result is observed until every call in the
    batch has passed its guardrail check, so a fast result never decides whether a queued sibling
    runs. A note or reference stub that adds rebuilds the row
    the way an in-order result is built and rewrites its stored row in place; if the store refuses
    the rewrite, the live row stays as stored, without that output

### Execution Flow

```text
for each tool_call in response.tool_calls:
    1. Resolve handler from tools/registry.py
    2. Fire pre_tool_call plugin hook
    3. Check if dangerous command (approval/gate.py)
       - If dangerous: invoke approval_callback, wait for user
    4. Execute handler with args + task_id
    5. Fire post_tool_call plugin hook
    6. Append {"role": "tool", "content": result} to history
```

### Agent-Level Tools

Some tools are intercepted by `agent/tool_executor.py` (called from `agent/conversation_loop.py`) *before* reaching `handle_function_call()`:

| Tool | Why intercepted |
|------|--------------------|
| `todo` | Reads/writes agent-local task state |
| `memory` | Writes to persistent memory files with character limits |
| `session_search` | Queries session history via the agent's session DB |
| `delegate_task` | Spawns subagent(s) with isolated context |

These tools modify agent state directly and return synthetic tool results without going through the registry.

## Callback Surfaces

`AIAgent` supports platform-specific callbacks that enable real-time progress in the CLI, gateway, and ACP integrations:

| Callback | When fired | Used by |
|----------|-----------|---------|
| `tool_progress_callback` | Before/after each tool execution | CLI spinner, gateway progress messages |
| `thinking_callback` | When model starts/stops thinking | CLI "thinking..." indicator |
| `reasoning_callback` | When model returns reasoning content | CLI reasoning display, gateway reasoning blocks |
| `clarify_callback` | When `clarify` tool is called | CLI input prompt, gateway interactive message |
| `step_callback` | After each complete agent turn | Gateway step tracking, ACP progress |
| `stream_delta_callback` | Each streaming token (when enabled) | CLI streaming display |
| `tool_gen_callback` | When tool call is parsed from stream | CLI tool preview in spinner |
| `status_callback` | State changes (thinking, executing, etc.) | ACP status updates |

## Budget and Fallback Behavior

### Iteration Budget

The agent tracks iterations via `IterationBudget`:

- Default: unlimited (`agent.max_turns: null`); a positive integer caps the turn
- Each agent gets its own budget. Subagents get independent budgets from `delegation.max_iterations`, parsed by the same `resolve_turn_limit` as `agent.max_turns` (default unlimited; a positive integer caps) — total iterations across parent + subagents can exceed the parent's cap
- At 100%, the agent stops and returns a summary of work done

### Fallback Model

When the primary model fails (429 rate limit, 5xx server error, 401/403 auth error):

1. Check `fallback_providers` list in config
2. Try each fallback in order
3. On success, continue the conversation with the new provider
4. On 401/403, attempt credential refresh before failing over
5. A Codex Responses turn that stalls on reasoning-only output (three consecutive continuations with no visible text or tool call) also fails over to the next fallback with reason `incomplete_response`; if the stall consumed the iteration budget, the fallback gets exactly one bounded grace call

The fallback system also covers auxiliary tasks independently — vision, compression, and title generation each have their own fallback chain configurable via the `auxiliary.*` config section.

### Retry Receipts

Each recovery episode in a turn gets one receipt, even when the internal retry counters reset between rounds. Three causes are tracked: invalid tool-call arguments, unknown tool names, and provider retry waits. When the episode ends, the CLI and the `status_callback` print one line, for example `↻ Retry repaired: invalid tool arguments (2 attempts, 40 chars discarded, 0 already shown)`. The turn result lists every receipt under `retry_receipts`:

| Field | Meaning |
|-------|---------|
| `cause` | `invalid_tool_args`, `invalid_tool_name` or `provider_delay` |
| `attempts` | Number of retries in this episode |
| `discarded_chars` / `delivered_chars` | Visible text in thrown-away responses that never reached the user, and text that was already streamed to them. Receipts hold counts only, never the text. |
| `waited_s` | Seconds spent in provider backoff |
| `resolution` | `repaired` (a later attempt went through), `exhausted` (the budget ran out and the turn failed) or `stopped` (an interrupt ended the wait or turn) |

A model that keeps sending tool arguments that are not a JSON object gets two recovery rounds, which is nine responses. After that the turn ends with `failure_reason: malformed_tool_call` and the receipt reads `exhausted`.

### Reasoning repetition cut

On a supported local Inkling 2 Chat Completions route, a live repetition-guard cut in the
reasoning channel can get one lower-effort, answer-only request on the same route. Hermes
verifies the lower effort with the server's stateless `/apply-template` endpoint using a
synthetic prompt. It reuses the original request and committed read-only tool results, but
does not dispatch tools from the recovery response. It does not resend partial reasoning or
change the session's reasoning settings.

Recovery is skipped if the checkpoint or effort cannot be verified, a tool might have
changed state, or the cut attempt already started an answer. Stop, drain, lease, and turn
budget still apply. A second loop ends the turn without another attempt or provider fallback.
Ordinary truncation and provider errors keep their existing recovery paths.

Retry deltas stay buffered until response intake decides the outcome. The terminal stream
observer event is then published once, with the validated answer (after output transforms)
or the rejection error — never discarded partial text. The guard cut and any received but
rejected retry response are each booked once to the session usage ledger without entering the
context; an unsent retry is not charged. A fresh per-attempt `traceparent` span from Managed
Relay is the only request metadata excluded from the checkpoint equality check; every other
header, the route, credential digest, and request body still have to match exactly.

## Compression and Persistence

### When Compression Triggers

- **Preflight** (before API call): If conversation exceeds 50% of model's context window
- **Gateway auto-compression**: If conversation exceeds 85% (more aggressive, runs between turns)

### What Happens During Compression

1. Memory is flushed to disk first (preventing data loss)
2. Middle conversation turns are summarized into a compact summary
3. The last N messages are preserved intact (`compression.protect_last_n`, default: 20)
4. Tool call/result message pairs are kept together (never split)
5. A new session lineage ID is generated (compression creates a "child" session)

### Session Persistence

After each turn:
- Messages are saved to the session store (SQLite through the storage interface in `persistence/`)
- Memory changes are flushed to `MEMORY.md` / `USER.md`
- The session can be resumed later via `/resume` or `hermes chat --resume`

## Key Source Files

| File | Purpose |
|------|---------|
| `run_agent.py` | `AIAgent` facade — public entry points; loop and turn phases live in `agent/` |
| `agent/conversation_loop.py` | The agent loop (`run_conversation()` body) |
| `agent/turn_*.py` | Turn phases: iteration_prep, api_call, api_error, overflow, truncation, recovery |
| `agent/tool_executor.py` | Tool-call execution and agent-level tool interception |
| `agent/prompt_builder.py` | System prompt assembly from memory, skills, context files, personality |
| `agent/context_engine.py` | ContextEngine ABC — pluggable context management |
| `agent/compaction/context_compressor.py` | Default engine — lossy summarization algorithm |
| `agent/prompt_caching.py` | Anthropic prompt caching markers and cache metrics |
| `agent/auxiliary_client.py` | Auxiliary LLM client for side tasks (vision, summarization) |
| `tools/schemas.py`, `tools/calls.py` | Tool schema collection, `handle_function_call()` dispatch |

## Related Docs

- [Provider Runtime Resolution](./provider-runtime.md)
- [Prompt Assembly](./prompt-assembly.md)
- [Context Compression & Prompt Caching](./context-compression-and-caching.md)
- [Tools Runtime](./tools-runtime.md)
- [Architecture Overview](./architecture.md)
