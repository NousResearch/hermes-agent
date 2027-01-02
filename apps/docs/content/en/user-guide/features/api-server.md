---
sidebar_position: 14
title: "API Server"
description: "Expose hermes-agent as an OpenAI-compatible API for any frontend"
---

# API Server

The API server exposes hermes-agent as an OpenAI-compatible HTTP endpoint. Any frontend that speaks the OpenAI format — Open WebUI, LobeChat, LibreChat, NextChat, ChatBox, and hundreds more — can connect to hermes-agent and use it as a backend.

Your agent handles requests with its full toolset (terminal, file operations, web search, memory, skills) and returns the final response. When streaming, tool progress indicators appear inline so frontends can show what the agent is doing.

:::tip[One backend covers models + tools]
Hermes itself needs a configured provider and tool backends for the API server to be useful. A [Nous Portal](./tool-gateway.mdx) subscription handles both — 300+ models plus web/image/TTS/browser via the Tool Gateway. Run `hermes setup --portal` once before starting the API server and frontends like Open WebUI or LobeChat get a fully tool-equipped backend.
:::

## Quick Start

### 1. Enable the API server

Add to `~/.hermes/.env`:

```bash
API_SERVER_ENABLED=true
API_SERVER_KEY=change-me-local-dev
# Optional: only if a browser must call Hermes directly
# API_SERVER_CORS_ORIGINS=http://localhost:3000
```

### 2. Start the gateway

```bash
hermes gateway
```

You'll see:

```
[API Server] API server listening on http://127.0.0.1:8642
```

### 3. Connect a frontend

Point any OpenAI-compatible client at `http://localhost:8642/v1`:

```bash
# Test with curl
curl http://localhost:8642/v1/chat/completions \
  -H "Authorization: Bearer change-me-local-dev" \
  -H "Content-Type: application/json" \
  -d '{"model": "hermes-agent", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Or connect Open WebUI, LobeChat, or any other frontend — see the [Open WebUI integration guide](../messaging/open-webui.md) for step-by-step instructions.

## Conversation and terminal-result semantics

API requests use the gateway's durable admission queue. Structured image content stays
structured through execution; it is not interpreted as a gateway slash command.

- `/v1/runs` and `/v1/responses` retain the conversation declared by
  `X-Hermes-Session-Key`. An explicit session or response chain takes precedence and
  does not transfer its conversation identity to a different header.
- A nonempty `/v1/runs` `conversation_history` is authoritative, even with an explicit
  `session_id`. Otherwise session continuation loads history when the turn executes,
  after earlier queued work finishes.
- Runs polling and SSE agree on `cancelled` or `failed`. Responses uses the same
  terminal status and `response.cancelled` / `response.failed` events, including when
  diagnostic text is present. Chat Completions reports `finish_reason: "cancelled"`
  for interrupted turns and `"error"` for failures, not a successful `"stop"`.
- A turn that runs out of its iteration budget (`agent.max_turns`) still answers with the
  agent's wrap-up of what it found. Chat Completions delivers that text with
  `finish_reason: "length"` and `hermes.error_code: "iteration_budget_exhausted"`;
  Responses reports `status: "incomplete"`. Treat the content as a usable answer to a task
  that stopped short, not as a cancellation.
- Session-chat replies include `status`; their streams report matching terminal run
  events. An assistant finalization frame is not itself proof of successful execution.

## Idempotency keys [#idempotency-keys]

`POST /v1/chat/completions` and `POST /v1/responses` accept an `Idempotency-Key` header.
What a key guarantees depends on the execution mode:

- **Canonical mode** (the gateway runs a session authority): a key is a durable admission
  identity. The first request with it is admitted and runs once, and the key belongs to
  that admission from then on. Keys are scoped to the authenticated agent and
  credential, so another agent or a rotated `API_SERVER_KEY` reusing the same client
  key is a new request. The rest of this section describes this mode.
- **Legacy mode** (no session authority): non-streaming requests are deduplicated by a
  5-minute in-memory cache. Streaming requests are not deduplicated.

`/v1/runs` keys have their own ledger and 24-hour retention (see the Runs API below).

**Exact retries and conflicts.** A retry is exact when it repeats the key with the same
identity fields and the same declared target. Changing an identity field, or sending the
key to another session, is a conflict: it is refused with `admission_conflict` and
nothing runs. How the refusal arrives depends on the request:

- **Responses** (JSON or streaming) and **non-streaming Chat Completions:** HTTP 409
  with error code `admission_conflict`.
- **Streaming Chat Completions:** the stream has already opened with HTTP 200, so the
  refusal is its last chunk, with `finish_reason: "error"` and `error.message`
  `"admission_conflict"`, followed by `data: [DONE]`. Check that chunk, not the status.

The identity fields differ by endpoint:

- **Responses:** `input`, `instructions`, `previous_response_id`, `conversation`,
  `conversation_history`, `model`, `provider`, `model_options` and `tools`, plus
  `truncation` when sent.
- **Chat Completions:** the last user message, the earlier messages (unless
  `X-Hermes-Session-Id` is sent, in which case history comes from the session), the
  system prompt, and the turn settings such as the requested model, provider and
  `model_options`. `tools` and `tool_choice` are not part of it: a retry that changes
  only those replays the original answer instead of a conflict.

Delivery mode is not part of the identity on either endpoint: a retry may switch
between JSON and `stream: true` and gets the same answer in the requested form.

**Replay and duplicate prevention are separate.** An exact retry replays the original
answer only while the server still holds the key's request identity together with its
replay record or a terminal admission the answer can be rebuilt from. Once replay is no
longer possible, the key still does not run again while its admission evidence remains:
the retry is refused as a conflict and nothing executes. A Responses retry can instead
get HTTP 409 `unknown_execution`: the store holds the key's claim (for example one
recorded by an older release) but no answer, so whether the first attempt ran is
unknown. It is not permission to resend the work under a new key; the first attempt may
already have run.

After a session is deleted (`DELETE /api/sessions/{id}`), its admissions are kept as
tombstones. Seven days after the delete they become eligible for pruning; they are
removed only when a prune pass runs, and until then the key behaves as below.

- **Chat Completions:** an exact retry replays the original answer without recreating
  the session, and the key sent to any other session is refused as a conflict.
  Once the tombstones are pruned, the key can name new work on a valid new target.
- **Responses:** replay also needs the response store to keep the key's identity, so
  it can end before the seven days: settled identities are retained in a bounded
  number, and `DELETE /v1/responses/{id}` removes one at once. A key whose identity is
  gone answers 409 `admission_conflict`, even on a live session. Once its identity is
  gone and its tombstones are pruned, the key can name new work.

:::note
By default the response store retains the 1,000 most recently settled identities per
agent (10 per stored-response slot). Pending or running identities are not counted
and are never dropped, and deleting a response removes its identity sooner. This is a
current default, not a replay guarantee.
:::

An explicit `X-Hermes-Session-Id` is never remapped. The deleted session's id stays
retired even after pruning. An exact keyed retry whose identity is still retained there
replays, and a changed one is refused as a conflict. A request with no retained
identity there, such as a fresh request or a retry whose identity was pruned, is refused
with `not_found`.

A Chat Completions request without `X-Hermes-Session-Id` derives its session from the
system prompt and first user message, plus `X-Hermes-Session-Key` when it is sent: two
users with different keys get separate sessions even when their chats open the same way.
Without either header, chats that open the same way share one session.
A deleted session's id is never reused, so a new
conversation that opens like a deleted one gets a new session, and its later turns land
on that same session, including after a restart. An exact keyed retry of a turn from the
deleted conversation is not moved; it replays as described above.

## Endpoints

### POST /v1/chat/completions

Standard OpenAI Chat Completions format. Stateless — the full conversation is included in each request via the `messages` array.

**Request:**
```json
{
  "model": "hermes-agent",
  "messages": [
    {"role": "system", "content": "You are a Python expert."},
    {"role": "user", "content": "Write a fibonacci function"}
  ],
  "stream": false
}
```

**Response:**
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "hermes-agent",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Here's a fibonacci function..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 50, "completion_tokens": 200, "total_tokens": 250}
}
```

**Inline image input:** user messages may send `content` as an array of `text` and `image_url` parts. Both remote `http(s)` URLs and `data:image/...` URLs are supported:

```json
{
  "model": "hermes-agent",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png", "detail": "high"}}
      ]
    }
  ]
}
```

Uploaded files (`file` / `input_file` / `file_id`) and non-image `data:` URLs return `400 unsupported_content_type`.

**Streaming** (`"stream": true`): Returns Server-Sent Events (SSE) with token-by-token response chunks. For **Chat Completions**, the stream uses standard `chat.completion.chunk` events plus Hermes' custom `hermes.tool.progress` event for tool-start UX. For **Responses**, the stream uses OpenAI Responses event types such as `response.created`, `response.output_text.delta`, `response.output_item.added`, `response.output_item.done`, and `response.completed`.

All SSE streams (Chat Completions, Responses, `/api/sessions/{id}/chat/stream`, `/v1/runs/{id}/events`) emit a `: keepalive` comment line whenever no event has been sent for 10 seconds, so long tool calls do not trip client idle timeouts. Standard SSE clients ignore comment lines; custom parsers must skip lines that start with `:`.

**Tool progress in streams**:
- **Chat Completions**: Hermes emits `event: hermes.tool.progress` for tool-start visibility without polluting persisted assistant text. Strict OpenAI clients that choke on named SSE events can turn these frames off with `gateway.platforms.api_server.tool_progress_events: false` (default `true`); content chunks are unaffected. The opt-out applies only to Chat Completions — `/v1/runs/{id}/events` always emits tool events, which is what the `tool_progress_events` feature in `/v1/capabilities` describes.
- **Responses**: Hermes emits spec-native `function_call` and `function_call_output` output items during the SSE stream, so clients can render structured tool UI in real time.

**Model reasoning** (emitted only when the model actually produces reasoning and the resolved `reasoning` config allows it; the input-side opt-out is `model_options.reasoning.enabled: false`):
- **Chat Completions**: reasoning deltas arrive as `choices[0].delta.reasoning_content` chunks (the DeepSeek-style field Open WebUI, opencode and the Vercel AI SDK render as a thinking block); answer text stays in `delta.content`.
- **Responses**: each thinking burst is a spec-native `reasoning` output item — `response.output_item.added` (`item.type: "reasoning"`), `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` … `response.reasoning_summary_text.done`, `response.reasoning_summary_part.done`, `response.output_item.done` — closed before the next message or `function_call` item opens, and echoed in the `response.completed` output as `{"id": "rs_…", "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": "…"}]}`. `sequence_number` stays monotonic across reasoning, text and tool events.
- **Non-streaming**: `/v1/chat/completions` returns the turn's reasoning on `choices[0].message.reasoning_content`; `/v1/responses` returns the same `reasoning` output item(s) ahead of the message (and of that step's `function_call` items), also on `GET /v1/responses/{id}` replay.
- Echoing a prior response's `output` list back as the next `input` (what Responses SDK clients do) is fine: `reasoning` items are ignored on input rather than parsed as empty user turns.
- Support is advertised as `features.reasoning_streaming: true` on `GET /v1/capabilities`.

### POST /v1/responses

OpenAI Responses API format. Supports server-side conversation state via `previous_response_id` — the server stores full conversation history (including tool calls and results) so multi-turn context is preserved without the client managing it.

**Request:**
```json
{
  "model": "hermes-agent",
  "input": "What files are in my project?",
  "instructions": "You are a helpful coding assistant.",
  "store": true
}
```

**Response:**
```json
{
  "id": "resp_abc123",
  "object": "response",
  "status": "completed",
  "model": "hermes-agent",
  "output": [
    {"type": "function_call", "status": "completed", "name": "terminal", "arguments": "{\"command\": \"ls\"}", "call_id": "call_1"},
    {"type": "function_call_output", "status": "completed", "call_id": "call_1", "output": "README.md src/ tests/"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Your project has..."}]}
  ],
  "usage": {"input_tokens": 50, "output_tokens": 200, "total_tokens": 250}
}
```

Tool calls in the `output` array were already executed server-side by the Hermes agent — they are replayed with `"status": "completed"` for structured tool UI, never as pending calls for the client to execute.

With `"stream": true`, mid-turn assistant commentary (the `openai-codex` backend's `phase="commentary"` progress preambles, or text a model writes alongside its tool calls) arrives as its own completed `message` output item carrying `"phase": "commentary"` (`response.output_item.added` + `response.output_item.done`, also listed in `response.completed`). It is never merged into the final answer item, so clients can render it as live progress and skip it when assembling the reply. Private reasoning never reaches this item. `display.interim_assistant_messages: false` (or the `display.platforms.api_server` override) suppresses it on every API-server surface.

**Inline image input:** `input[].content` can contain `input_text` and `input_image` parts. Both remote URLs and `data:image/...` URLs are supported:

```json
{
  "model": "hermes-agent",
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe this screenshot."},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K..."}
      ]
    }
  ]
}
```

Uploaded files (`input_file` / `file_id`) and non-image `data:` URLs return `400 unsupported_content_type`.

#### Multi-turn with previous_response_id

Chain responses to maintain full context (including tool calls) across turns:

```json
{
  "input": "Now show me the README",
  "previous_response_id": "resp_abc123"
}
```

The server reconstructs the full conversation from the stored response chain — all previous tool calls and results are preserved. Chained requests also share the same session, so multi-turn conversations appear as a single entry in the dashboard and session history.

Each response's `output` lists only that turn's items (its `function_call` / `function_call_output` entries and final `message`), never earlier turns' tool calls — including when Hermes repaired the supplied history before the call (merged consecutive `assistant` or `user` items, dropped orphan tool results) or compacted it mid-chain. The stored chain is that repaired transcript, so the history does not grow by a second copy on every turn.

#### Named conversations

Use the `conversation` parameter instead of tracking response IDs:

```json
{"input": "Hello", "conversation": "my-project"}
{"input": "What's in src/?", "conversation": "my-project"}
{"input": "Run the tests", "conversation": "my-project"}
```

The server automatically chains to the latest response in that conversation. Like the `/title` command for gateway sessions.

### GET /v1/responses/\{id\}

Retrieve a previously stored response by ID.

### DELETE /v1/responses/\{id\}

Delete a stored response.

### GET /v1/models

Lists the agent as an available model. The advertised model name defaults to the [agent](../profiles.md) name (or `hermes-agent` for the default agent). Required by most frontends for model discovery.

`/v1/models` is intentionally the cheap OpenAI-compat surface. It does **not**
enumerate every authenticated provider/model combination Hermes can route to,
and it does not do pricing or capability enrichment.

### GET /api/model/options

Hermes-aware clients can request the same curated provider/model inventory used
by the dashboard and TUI. This route uses the API server's normal bearer
authentication and returns provider rows, model capability hints, and pricing
metadata that do not belong in the OpenAI-compatible `/v1/models` response:

```bash
curl \
  -H "Authorization: Bearer $API_SERVER_KEY" \
  "http://127.0.0.1:8642/api/model/options"
```

That payload is the same substrate the dashboard Models page and the TUI
`model.options` RPC use. It returns authenticated providers, curated model
lists, per-model pricing, and model capability hints.

Normal opens are intentionally conservative for custom providers: Hermes probes
only the **currently selected** custom endpoint so a stale or offline saved
endpoint does not block the picker. An explicit refresh flips to full probing
and busts the provider model cache:

```bash
curl \
  -H "Authorization: Bearer $API_SERVER_KEY" \
  "http://127.0.0.1:8642/api/model/options?refresh=1"
```

Use `/v1/models` when an OpenAI-compatible client only needs a model name to
send back in chat/responses requests. Use `/api/model/options` when an
authenticated UI needs the richer Hermes-specific picker metadata.

### GET /v1/capabilities

Returns a machine-readable description of the API server's stable surface for external UIs, orchestrators, and plugin bridges.

```json
{
  "object": "hermes.api_server.capabilities",
  "platform": "hermes-agent",
  "model": "hermes-agent",
  "auth": {"type": "bearer", "required": true},
  "features": {
    "chat_completions": true,
    "responses_api": true,
    "run_submission": true,
    "run_status": true,
    "run_events_sse": true,
    "run_stop": true,
    "reasoning_streaming": true
  }
}
```

Use this endpoint when integrating dashboards, browser UIs, or control planes so they can discover whether the running Hermes version supports runs, streaming, cancellation, and session continuity without depending on private Python internals.

## Browser-extension control (removed)

The browser-extension controller protocol (`POST /v1/browser-control/register`,
`GET /v1/browser-control/ws`, the `/v1/artifacts/*` routes, the dashboard
`browser.controller.*` RPCs and the `browser.extension_control` config key) has
been removed. It routed the old `browser_navigate`/`browser_click`/… tools,
which no longer exist: browser automation is now `browser_exec` over CDP. To let
Hermes drive a browser you already run, point it at that browser's DevTools
endpoint with `browser.cdp_url` in `config.yaml` or `/browser connect` — see
[Your own browser via CDP](./browser#your-own-browser-via-cdp-browser-connect).
Upgrading drops a leftover `browser.extension_control` block from `config.yaml`.

## Per-request model selection

Authenticated clients can override Hermes' default model selection per request
by sending:

- `model` — the target model id for this turn
- `provider` — the Hermes provider slug to resolve credentials/runtime for this turn
- `model_options` — request-scoped reasoning / service-tier controls

The same request fields are accepted on:

- `POST /v1/chat/completions`
- `POST /v1/responses`
- `POST /v1/runs`
- `POST /api/sessions/{session_id}/chat`
- `POST /api/sessions/{session_id}/chat/stream`

Precedence is deterministic:

1. Session `/model` override, if that session already has one
2. A static `gateway.platforms.api_server.model_routes` mapping selected when
   the request's `model` is a configured route alias
3. Direct request `model` / `provider` when no route alias matches
4. Global gateway config / environment defaults

`model_options` stays request-scoped regardless of which model/provider wins.
If a request sends a `provider` that conflicts with a configured `model_routes`
alias, Hermes rejects the request with `400` instead of silently remixing route
credentials with another provider.

**Bare `model` values on the OpenAI-compatible endpoints are opt-in.** Generic
OpenAI clients routinely hardcode model names (`gpt-4o`, ...), and existing
deployments rely on those falling back to the gateway default. On
`POST /v1/chat/completions` and `POST /v1/responses`, a `model` value sent
WITHOUT a `provider` is therefore ignored unless you enable:

```yaml
gateway:
  platforms:
    api_server:
      direct_model_requests: true
```

Requests that include an explicit `provider` — and the Hermes-native
`/v1/runs` and session-chat endpoints — always honor the requested model
regardless of this flag.

The response's `model` field names the model that actually served the turn,
never an echo of a value Hermes did not run: a `model_routes` alias reports
its target model, a bare `model` ignored because `direct_model_requests` is
off reports the gateway default, and a provider fallback reports the fallback
model. A request for the advertised agent name (`hermes-agent` or your
profile name) gets that name back. The first frame of a stream is sent before
the turn runs, so when the served model is not known yet it carries the
advertised agent name; the final frame always carries the served model.

When the provider rejects a model the request asked for, Hermes answers with
OpenAI's `404` `model_not_found` error (`param: "model"`) instead of a `200`
whose content is the failure. A stream that has already started ends with
that error on its final frame. The selection is per request: the next request
without a `model` runs on the gateway default again, and config.yaml is never
changed.

Example:

```json
{
  "model": "MiniMax-M3",
  "provider": "minimax",
  "model_options": {
    "reasoning_effort": "high",
    "service_tier": "priority"
  },
  "messages": [
    {"role": "user", "content": "Summarize the repo status."}
  ]
}
```

### GET /health

Health check. Returns `{"status": "ok"}`. Also available at **GET /v1/health** for OpenAI-compatible clients that expect the `/v1/` prefix.

### GET /health/detailed

Authenticated readiness check for monitoring and control planes. It reports
bounded status for the active agent's config, state database, configured
model, disk space, gateway/platform state, active API runs, pending process
completions, and active delegations. The response exposes status and counts,
not config values, credentials, paths, commands, queue payloads, or raw errors.

The public `/health` route remains a cheap liveness probe and does not run
readiness checks. A degraded readiness result still uses HTTP 200; inspect the
top-level `status` and `readiness.checks` fields.

## Runs API (streaming-friendly alternative)

In addition to `/v1/chat/completions` and `/v1/responses`, the server exposes a **runs** API for long-form sessions where the client wants to subscribe to progress events instead of managing streaming themselves.

### GET /v1/runs/meta

Authenticated metadata for the adapter's approval-receipt lifetime:
`server_generation` is an opaque UUID, `idempotency` is `"v1"`, and
`idempotency_ttl_seconds` is 3600 (the completed approval receipt retention).

Clients may send `X-Hermes-Expected-Generation` on run creation and approval
requests. An empty, malformed, or over-64-character UUID returns HTTP 400;
a different generation returns HTTP 409 `server_generation_mismatch` before
admission or approval resolution. Authentication and current room permissions are
checked first; a stale generation is then rejected even if the approval run has
been forgotten or is unknown. Omitting the header preserves normal behavior.
After a restart, fetch metadata again and reconcile run status before deciding
whether to send a new approval. This generation protects volatile approval
receipts; durable run creation keys retain their existing restart recovery.

### POST /v1/runs

Create a new agent run. Returns a `run_id` that can be used to subscribe to progress events.

```json
{
  "run_id": "run_abc123",
  "status": "started"
}
```

Runs accept a simple `input` string and optional `session_id`, `instructions`, `conversation_history`, or `previous_response_id`. When `session_id` is provided, Hermes surfaces it in the run status so external UIs can correlate runs with their own conversation IDs.

For safely retryable creation, send an `Idempotency-Key` header (1–255 visible ASCII characters). Hermes durably reserves the key before starting work. An identical retry returns the original `run_id` with HTTP 202 and `Idempotency-Replayed: true`, including after a gateway restart and after the run has completed, failed, or been cancelled. Reusing the same key with a different JSON payload returns HTTP 409 with code `idempotency_key_conflict`. Keys are isolated by authenticated API agent/credential and retained for 24 hours after their last status update; clients should use unique, unguessable keys and must not reuse them for unrelated operations. Requests without the header retain the legacy behavior and always create a new run.

A run the gateway could not admit keeps no reservation, so an exact retry is safe. While the agent is
draining or retiring, or when the state database stays locked past the write timeout, `POST /v1/runs`
and the run controls answer HTTP 503 (`runtime_draining` or `storage_unavailable`) with `Retry-After`;
a malformed control body answers 400 `invalid_params`; ownership, generation and identity refusals
stay 409.

When `session_id` identifies an existing Hermes session and no explicit
`conversation_history` or `previous_response_id` is supplied, the run loads
that session's active transcript. Session turn leases serialize concurrent
writers and refresh the transcript after a contended wait.

**API sessions are their own sessions.** `session_id` (here) and the
`X-Hermes-Session-Id` header (on `/v1/chat/completions` and `/v1/responses`) may
name a session the API server created or one it may create; they cannot bind a
session that another surface owns — a CLI, TUI, Desktop, ACP or messaging
conversation. Such a request is refused with HTTP 409 and error code
`permission_denied` before any admission: no run is created, no
`Idempotency-Key` reservation is kept, and an exact retry answers 409 again. This
replaces the previous behavior where the API server ran its own agent on the
foreign transcript in parallel with its live owner. To work on a chat from
another surface, attach through the gateway WebSocket (a `prompt.submit` on the
shared session) instead of the OpenAI-compatible routes.

#### Busy sessions: `if_busy`

A run aimed at a `session_id` whose turn is still running waits in that session's queue and starts
when the turn ends. Send `if_busy` to choose, for that one request, what happens instead:

| `if_busy` | Session busy with your own run | `delivery` in the 202 |
| --- | --- | --- |
| absent | the run waits its turn (unchanged; no `delivery` field) | — |
| `queue` | the run waits its turn | `queued` |
| `steer` | the text joins the running turn at its next tool boundary, like `POST /v1/runs/{run_id}/steer`; this run settles `completed` with that turn | `steered` |
| `interrupt` | the running turn is stopped (its run settles `cancelled`) and this run keeps its FIFO queue position (any runs queued ahead of it still run first) | `interrupted` |

An idle session answers `delivery: "started"`. `steer` and `interrupt` only act on a running turn
started with the same API credential and profile (the scope `/stop` and `/steer` already require);
behind anyone else's turn, behind a non-API turn, or for image input they fall back to `queued`,
and a steer the running turn cannot take yet (it is still building its agent) stays `queued`.
A steer hands the running turn the text only, so a run that carries something that turn lacks
(its own `instructions`, `model`, `conversation_history`, author or options) also stays `queued`
and runs as its own turn with them.

`delivery` always says where the run actually is: if the running turn ends before the steer or
stop lands, the run reports `started` once the queue has already picked it up, and a storage
failure while acting still answers `202` (the run is already admitted and will run; it never
answers an error that would invite a second submission). The decision is stored with the run:
`GET /v1/runs/{run_id}` and an exact `Idempotency-Key` retry return the same `delivery` (and
`delivery` survives status-cache eviction and restarts for keyed runs).

An accepted `steer` that the running turn consumes settles with that turn: `completed` when it
completes, or `cancelled` with `"steer_evidence"` (`"consumed"`, `"needs_confirmation"`, or
`"unknown"`) if that turn is interrupted after the text reached it (check what changed before
sending it again). If the running turn ends before consuming the buffered correction, the
correction returns losslessly to its FIFO place and runs once as its own turn.

`if_busy` is part of the `Idempotency-Key` fingerprint: a retry with a different value is
`409 idempotency_key_conflict`. Any other value is `400 invalid_if_busy`. The gateway-wide
`display.busy_input_mode` setting governs chat surfaces only; it never changes `/v1/runs`.
Feature-detect `features.run_if_busy` in `GET /v1/capabilities`.

### POST /v1/runs/\{run_id\}/cancel

Withdraw a run that is still `queued` behind its session's running turn. Answers `200` with the
run status (`"status": "cancelled"`, `"reason": "withdrawn"`); the run never executes. A run that
already started, settled or was steered answers `409 run_not_cancellable` (use
`POST /v1/runs/{run_id}/stop` to interrupt a running one). Advertised as `features.run_cancel`.

### GET /v1/runs/\{run_id\}

Poll the current run state. This is useful for dashboards that need status without holding an SSE connection open, or for UIs that reconnect after navigation.

```json
{
  "object": "hermes.run",
  "run_id": "run_abc123",
  "status": "completed",
  "session_id": "space-session",
  "model": "hermes-agent",
  "output": "Done.",
  "usage": {"input_tokens": 50, "output_tokens": 200, "total_tokens": 250, "cache_read_tokens": 40, "cache_write_tokens": 0},
  "runtime": {"provider": "openai", "model": "gpt-5", "route_source": "global"}
}
```

`model` echoes what the request asked for. On a completed run, `runtime` is the provider/model pair that actually served the turn — after a [fallback provider](fallback-providers.md) switch it names the fallback pair, so a cost-attribution poller books the run to the right provider. `usage.cache_read_tokens` / `usage.cache_write_tokens` are the session's prompt-cache reads and writes, so cached input is not priced as full-price input. `runtime` has the same shape as on `/v1/chat/completions` and `/v1/responses`: `route_source` says how the runtime was chosen (`global`, `raw_request`, `model_routes`), and a request that named a `model`/`provider` also gets `requested: {provider, model}` so the asked-for and served pairs can be compared. The `run.completed` event on the events stream carries the same `usage` and `runtime` fields.

Statuses are retained briefly after terminal states (`completed`, `failed`, `cancelled`, or `interrupted`) for polling and UI reconciliation. When the gateway shuts down while a run is active, the run is persisted as `interrupted` (error `Gateway shutdown interrupted the run.`, terminal event `run.interrupted`) before the agent is asked to stop, so a durable run never survives a restart as `running`; a late result from the interrupted turn cannot overwrite it. A canonical run whose owner restarted mid-turn reports `unknown` instead, which is not terminal: later turns in that session wait until it is acknowledged with `POST /v1/runs/{run_id}/resolve-unknown` (below).

While the gateway is still draining (a `hermes gateway stop`/`restart` or SIGTERM with a turn in flight), every non-terminal run additionally carries `shutdown_requested_at` (Unix seconds) from the moment new turns are refused. `status` stays `running` because the turn is still being served; a poller that sees the field knows the process is on its way out and the run will end `interrupted` at the latest when the drain budget expires. Terminal runs never gain the field.

### GET /v1/runs/\{run_id\}/events

Server-Sent Events stream of the run's tool-call progress, token deltas, and lifecycle events. Designed for dashboards and thick clients that want to attach/detach without losing state.

Mid-turn assistant commentary — the `openai-codex` backend's `phase="commentary"` progress
preambles, or text a model writes alongside its tool calls — arrives as `message.interim`
(`text`, `already_streamed`), the same contract the TUI gateway uses. `already_streamed: true`
means the text also went out as `message.delta`, so clients that render deltas can skip it.
The final answer still arrives only in `run.completed`; private reasoning never becomes
`message.interim`. Gate: `display.interim_assistant_messages` (default `true`).

Tool lifecycle events carry `tool.started` (`tool`, `preview` of the arguments) and
`tool.completed` (`tool`, `duration` in seconds, `error`, and a `preview` of the result). Both
carry the call's `tool_call_id` when the runtime supplies one: pair a completion with its start by
that id, not by tool name, since parallel calls of one tool share the name. The
`error` flag reflects the tool's own outcome — a non-zero terminal `exit_code`, a structured
`{"error": ...}` result, a denied approval — whether the result arrives as a JSON string or an
already-parsed object. The completion `preview` is the result text (structured results are
JSON-encoded), passed through forced secret redaction and then truncated to 500 characters, so a
client can tell an approval refusal (`BLOCKED: ...`) from an ordinary failure without receiving
the unbounded tool payload.

When the agent delegates work to background subagents, the stream also carries
`subagent.start` and `subagent.complete` lifecycle events, so clients can
observe delegation outcomes — including timeouts and failures — instead of the
run going silent while a child works. The `subagent.complete` payload carries
the child's status, summary, duration, token/cost figures, a
`child_session_id` for correlation, and the `delegation_id` of the batch it
belongs to (so concurrent or nested fan-outs stay distinguishable); free-text fields pass forced secret
redaction before leaving the process. Per-tool child events
(`subagent.tool`, progress ticks) are intentionally **not** forwarded — they
are high-volume UI noise; use the per-child live transcript files for
play-by-play. These events are available while the parent stream is open; a
late detached completion does not reopen a finished run's SSE stream or change
its terminal status.

#### Detached results and session history

Background delegation requires a continuation that reads server-side session
history: an explicit `X-Hermes-Session-Id` on Chat Completions, a native
`/api/sessions/{id}/chat` request, or a Runs request using session history.
Header-less Chat Completions, Responses chains, and Runs requests with
`previous_response_id` or caller-supplied history instead execute delegation
synchronously, returning the result in the original turn. Merely deriving a
session ID from request content does not enable detached delivery.

For resumable requests, the completion is persisted once per delegation unit.
It is available through `GET /api/sessions/{id}/messages` and in the next real
client turn's session history. Retries do not insert the same result again;
interim task-failure notices have separate identities. Delivery waits while a
client turn owns the session lease and follows compression continuations.
Chat Completions echoes the explicit session ID you supplied in both JSON and
streaming responses; keep sending that ID even after compression.

A completion **never starts an unsolicited model turn** or bypasses a pending
human confirmation. The client owns the next turn. Clients that continue using
their own history snapshots should use synchronous delegation rather than
expecting a server-side delivery row to be merged into those snapshots.

Unconsumed event buffers expire after five minutes so a detached client cannot
grow memory indefinitely. This expires transport state only: a run that is
still executing remains visible to status polling, approval, stop control, and
concurrency accounting until its executor work actually exits. A connected SSE
subscriber continues draining normally.

### POST /v1/runs/\{run_id\}/resolve-unknown

After an authority-owner restart, a turn that was already claimed has an
unknown execution outcome, and `GET /v1/runs/{run_id}` reports it as
`"status": "unknown"` (not terminal). Hermes pauses later work in that session
rather than risk replaying the lost head. Read the exact `admission_id` and
`execution_generation` from that body, then acknowledge that the
lost execution will not finish:

```json
{
  "admission_id": "adm_abc123",
  "execution_generation": 7
}
```

The request is authenticated and run-owner scoped like the other run controls;
hosted-room callers need the existing `stop` grant. A successful response is the
canonical terminal receipt (`outcome: "interrupted"`) plus `run_id`. It releases
the FIFO once and schedules the queued follower without replaying the unknown
head. An exact repeat of a resolution that already committed returns the same
receipt (200), so a retry after a lost response is safe. A stale or non-integer
generation, or a run that is not currently unknown, returns `409 stale_generation`;
an admission ID that does not belong to the path run returns `409 not_found`. The
body must contain exactly those two fields, or the server returns `400 invalid_params`.

Hosted-room homes resolve a member's `unknown` run this way on their next poll and
settle the room task as interrupted ("member gateway restarted"). A room home on an
older release does not know the `unknown` status and reports a mismatched run status
until it is upgraded.

This recovery control is advertised as `features.run_unknown_resolution` and as
the `run_unknown_resolution` endpoint only when the canonical session authority
is active. Legacy API execution mode does not advertise it. Ordinary
`POST /v1/runs/{run_id}/stop` deliberately remains separate and returns
`409 unknown_execution` for an unknown admission.

For admissions created by this version, the opaque run-owner scope is stored
atomically with the canonical admission and retained for that admission's
control/status lifetime, including terminal state. It is private server state,
not a bearer credential, model input, or API response field. Non-keyed requests
remain non-idempotent, so matching request bodies still create separate runs.
Older non-keyed admissions have no persisted owner scope and continue to fail
closed after an adapter restart; they cannot be safely backfilled. Older keyed
runs continue to use the existing idempotency ledger. Explicit session
retirement removes the canonical admission payload and its recoverable owner.
The replay ledger and canonical admission are separate database transactions;
this recovery control does not promise global exactly-once execution.

### POST /v1/runs/\{run_id\}/stop

Interrupt a running agent turn. The endpoint returns immediately with `{"status": "stopping"}` while Hermes asks the active agent to stop at the next safe interruption point.
The run stays tracked as `stopping` until the executor-backed work exits, then
settles as `cancelled`; requesting stop never hides a worker that is still
running. A Stop that arrives after the turn already finished does not answer
`stopping`: it answers the run's current state (`running` while its answer is
being saved, then `completed`).

### POST /v1/runs/\{run_id\}/approval

Resolve a pending approval for a run that is waiting on a human decision (for example, a tool call gated behind an approval policy). The body carries the approval decision; the run resumes once the decision is recorded. This endpoint is advertised in `/v1/capabilities` as the `run_approval` feature so external UIs can detect support before surfacing an approval prompt.

With the canonical gateway owner, `GET /v1/runs/{run_id}` exposes
`pending_controls`, using the same `prompt_id` and `execution_generation` as
attached WebSocket viewers. Respond with the exact current identity:

```json
{"request_id": "<prompt_id>", "execution_generation": 3, "choice": "once"}
```

Canonical controls do not accept identityless or bulk responses. Stale generations,
foreign prompt IDs, and settled runs return HTTP 409. Existing run authentication
and hosted-room approval restrictions still apply.

For retryable approvals, send `Idempotency-Key` (1–255 visible ASCII characters).
An identical retry returns the original response with `Idempotency-Replayed: true`
without answering another pending prompt. The key is scoped by the same
API profile/credential or room identity as run creation. A different run URL or
any changed JSON input (including `request_id`, `execution_generation`, and bulk
flags) under that key returns 409 `idempotency_key_conflict`. Authentication,
current room permissions, and run ownership are checked before replay.

Each adapter holds up to 1024 approval receipts. Each authenticated scope can
hold up to 256 receipts, including up to 64 pending or ambiguous receipts.
Successful receipts remain available for replay until they expire after
3600 seconds, even when a limit has been reached.
An error or cancellation before the approval is dispatched releases the key for
retry. A legacy resolver that confirms it answered no prompt also releases the
key. If dispatch started and its outcome is uncertain, the key stays reserved
until the adapter is replaced. A retry during a pending or ambiguous operation
returns 409 `approval_resolution_pending`. Capacity exhaustion returns
503 `approval_receipts_full`. Use the generation
header to detect receipt loss across restart. This does not change the durable
run ledger or execution-generation fencing. Without a key, approvals retain
existing behavior, including legacy once/session/always/deny choices.

### POST /v1/runs/\{run_id\}/clarify

Answer a canonical clarification with `request_id`, `execution_generation`, and
`answer` (a string). This authenticated endpoint and WebSocket `clarify.respond`
resolve the same waiting tool; answering does not submit another inference turn.
MCP trust-gate consent — a write-capable tool on a server configured `trust: untrusted` — surfaces the same way: the run emits an `approval.request` event and parks in `waiting_for_approval` until this endpoint resolves it (`once` runs the tool, `deny` blocks it).

## Jobs API (background scheduled work)

The server exposes a lightweight jobs CRUD surface for managing scheduled / background agent runs from a remote client. All endpoints are gated behind the same bearer auth.

### GET /api/jobs

List all scheduled jobs.

### POST /api/jobs

Create a new scheduled job. Body accepts the same shape as `hermes cron` — prompt, schedule, skills, provider override, delivery target.

### GET /api/jobs/\{job_id\}

Fetch a single job's definition and last-run state.

### PATCH /api/jobs/\{job_id\}

Update fields on an existing job (prompt, schedule, etc.). Partial updates are merged.

### DELETE /api/jobs/\{job_id\}

Remove a job. Also cancels any in-flight run.

### POST /api/jobs/\{job_id\}/pause

Pause a job without deleting it. Next-scheduled-run timestamps are suspended until resumed.

### POST /api/jobs/\{job_id\}/resume

Resume a previously paused job.

### POST /api/jobs/\{job_id\}/run

Trigger the job to run immediately, out of schedule.

## Sessions API (session control over REST)

External UIs can manage Hermes sessions over REST without standing up the dashboard. All endpoints are gated by `API_SERVER_KEY` and live under `/api/sessions/*`.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/sessions` | List sessions (paginated — `limit`, `offset`, `source`, `include_children`). Leaves out `oneshot`, `kanban` and `tool` sessions unless `source` or `title` is given or `include_internal=1` asks for every source. A one-shot run you pinned, titled or continued stays listed. Each row carries the shared read state: `unread` and the `last_read_at` watermark (`null` = never tracked, read; `0` = marked unread), the watermark the Dashboard and Desktop read |
| `POST` | `/api/sessions` | Create an empty session |
| `GET` | `/api/sessions/{id}` | Read session metadata |
| `PATCH` | `/api/sessions/{id}` | Update title, `end_reason`, `pinned`, `archived`, `hidden`, or `unread` (`false` stamps `last_read_at` now, `true` marks it unread) |
| `DELETE` | `/api/sessions/{id}` | Delete a session |
| `GET` | `/api/sessions/{id}/messages` | Message history for a session. `include_compacted=true` also returns the turns a context compaction archived (default: live transcript only). `inline_images=false` renders image attachments as `[image]` placeholders instead of inline data URIs — the transcript travels in kilobytes, for clients reading over a network |
| `POST` | `/api/sessions/{id}/fork` | Branch the session via the session store's lineage (matches CLI `/branch` semantics) |
| `POST` | `/api/sessions/{id}/chat` | Run one synchronous agent turn |
| `POST` | `/api/sessions/{id}/chat/stream` | SSE wrapper over a single turn — emits `assistant.delta`, `assistant.commentary` (mid-turn commentary: `message_id`, `text`, `already_streamed`; never folded into `assistant.completed`), `tool.started`, `tool.completed`, `tool.failed` (a tool that finished with an error; the three tool events carry `tool_call_id` when the runtime supplies one, so pair a completion with its start by that id: parallel calls of one tool finish in any order), then a terminal `run.completed` / `run.failed` / `run.cancelled` event that matches how the turn ended (see [Terminal run status](../../developer-guide/programmatic-integration.md#terminal-run-status)) |

`/v1/capabilities` advertises the full surface via `session_*` feature flags and `endpoints.session_*` entries so external UIs can detect support and fall back safely. Inline images are supported in `chat` and `chat/stream` payloads (multimodal-aware path).

```bash
# fork a session and run one turn
curl -X POST http://localhost:8642/api/sessions/$ID/fork \
  -H "Authorization: Bearer $API_SERVER_KEY" \
  -d '{"title": "explore alt path"}'

# stream a turn over SSE
curl -N -X POST http://localhost:8642/api/sessions/$ID/chat/stream \
  -H "Authorization: Bearer $API_SERVER_KEY" \
  -d '{"input": "what files changed in the last hour?"}'
```

## Skills and toolsets discovery

`GET /v1/skills` and `GET /v1/toolsets` let external clients enumerate the agent's capabilities deterministically over REST instead of asking the model. Both are read-only and gated by `API_SERVER_KEY`.

```bash
curl http://localhost:8642/v1/skills \
  -H "Authorization: Bearer $API_SERVER_KEY"
# → [{"name": "github", "description": "...", "category": "..."}, ...]

curl http://localhost:8642/v1/toolsets \
  -H "Authorization: Bearer $API_SERVER_KEY"
# → [{"name": "core", "label": "...", "description": "...", "enabled": true,
#     "configured": true, "tools": ["read_file", "write_file", ...]}, ...]
```

`/v1/skills` returns the same metadata the skills hub uses internally. `/v1/toolsets` returns toolsets resolved for the `api_server` platform with the concrete `tools` list each one expands to. Both are advertised under `endpoints.*` in `/v1/capabilities`.

## Long-term memory scoping (`X-Hermes-Session-Key`)

Multi-user frontends like Open WebUI need a stable per-channel identifier for long-term memory (Honcho, etc.) that is **independent** of the transcript-scoped `X-Hermes-Session-Id` (which rotates on `/new`). Pass `X-Hermes-Session-Key` on `/v1/chat/completions`, `/v1/responses`, or `/v1/runs` and Hermes threads it through to `AIAgent(gateway_session_key=...)`, where the Honcho memory provider uses it to derive a stable scope.

```http
POST /v1/chat/completions HTTP/1.1
Authorization: Bearer ***
X-Hermes-Session-Id: transcript-alpha
X-Hermes-Session-Key: agent:main:webui:dm:user-42
```

Rules: the header is honoured only on requests authenticated with `API_SERVER_KEY` (a RoomLink room grant on `/v1/runs` that sends it gets `403`), max 256 chars, control characters (`\r`, `\n`, `\x00`) are rejected, and the value is echoed back on responses (JSON + SSE). `/v1/capabilities` advertises support via `"session_key_header": "X-Hermes-Session-Key"`. Without the key, Honcho's `per-session` strategy produces a different scope per `session_id` — exactly the behavior Hermes had before.

Automatic recall follows the **transcript**: the memory provider is initialised once per session and kept across requests, so a continued session (`X-Hermes-Session-Id`, `previous_response_id`, or a declared `X-Hermes-Session-Key` conversation) receives the recall the provider prepared after the previous turn, exactly like a Telegram or Discord chat does. A request without any continuation starts a fresh session and, like the first turn of any new CLI session, has nothing queued yet. Idle sessions release their provider after the same idle TTL as the gateway agent cache (`agent.agent_cache.idle_ttl_secs`, default one hour).

## System Prompt Handling

When a frontend sends a `system` message (Chat Completions) or `instructions` field (Responses API), hermes-agent **layers it on top** of its core system prompt. Your agent keeps all its tools, memory, and skills — the frontend's system prompt adds extra instructions.

This means you can customize behavior per-frontend without losing capabilities:
- Open WebUI system prompt: "You are a Python expert. Always include type hints."
- The agent still has terminal, file tools, web search, memory, etc.

## Authentication

Bearer token auth via the `Authorization` header:

```
Authorization: Bearer ***
```

Configure the key via `API_SERVER_KEY` env var. If you need a browser to call Hermes directly, also set `API_SERVER_CORS_ORIGINS` to an explicit allowlist.

### Multi-agent routing (`/p/<profile>/…`) [#multi-profile-routing-p]

When [multi-agent gateway routing](../multi-profile-gateways.md) is
enabled (`gateway.multiplex_profiles`), the shared listener serves every
agent through a `/p/<profile>/` URL prefix — and **authentication is bound
to the routed agent**:

- Requests to `/p/<profile>/v1/...` must present that agent's own
  `API_SERVER_KEY` (from `~/.hermes/profiles/<profile>/.env`). The default
  listener's key is rejected on named-agent prefixes.
- Unprefixed routes and `/p/default/...` keep using the default agent's key.
- A named agent with no `API_SERVER_KEY` of its own fails closed — its
  prefix is unreachable until you set one.
- Runs are per-agent scoped: `/v1/runs/{run_id}` and its `events`, `stop`,
  `steer`, and `approval` routes only answer for the agent that created
  the run (including runs started via `/api/sessions/{id}/chat/stream`);
  another agent's run id returns `404`, never `403`.

:::warning[Breaking change (July 2026)]
Before this fix, a valid default-agent key was accepted on any
`/p/<profile>/` prefix. If you relied on one shared key across agent
prefixes, set a distinct `API_SERVER_KEY` in each agent's `.env` — reused
default keys on named prefixes now return `401`.
:::

:::warning[Security]
The API server gives full access to hermes-agent's toolset, **including terminal commands**. `API_SERVER_KEY` is **required for every deployment**, including the default loopback bind on `127.0.0.1`. Keep `API_SERVER_CORS_ORIGINS` narrow to control browser access when you explicitly allow browser callers.
:::

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_SERVER_ENABLED` | `false` | Enable the API server |
| `API_SERVER_PORT` | `8642` | HTTP server port |
| `API_SERVER_HOST` | `127.0.0.1` | Bind address (localhost only by default) |
| `API_SERVER_KEY` | _(required)_ | Bearer token for auth |
| `API_SERVER_CORS_ORIGINS` | _(none)_ | Comma-separated allowed browser origins |
| `API_SERVER_MODEL_NAME` | _(agent name)_ | Model name on `/v1/models`. Defaults to agent name, or `hermes-agent` for default agent. |

### config.yaml

The same settings can live in `~/.hermes/config.yaml` under a nested `gateway.api_server:` section:

```yaml
gateway:
  api_server:
    enabled: true
    port: 8642
    host: 127.0.0.1
    key: your-secret-key
    cors_origins: http://localhost:3000
    model_name: my-hermes
    max_concurrent_runs: 10   # concurrent-run cap; 0 disables the limit
    history_tool_output_max_chars: 0   # cap tool outputs in stored /v1/responses history; 0 = verbatim
```

`port`, `key`, `host`, `cors_origins`, and `model_name` are automatically bridged into the platform's `extra` settings, so they behave exactly like their `API_SERVER_*` environment-variable counterparts. Environment variables take precedence over `config.yaml` values. The block is also accepted under `gateway.platforms.api_server:` or a top-level `platforms.api_server:` section.

### Concurrent-run cap

The API server limits how many agent runs may execute at once across the endpoints that start one directly: the OpenAI-compatible endpoints, the Runs endpoints, and the session-chat endpoints (`POST /api/sessions/{id}/chat` and its `/stream` variant, which carry cross-machine agent DMs). Cron-triggered runs (`POST /api/jobs/{id}/run`, `POST /api/cron/fire`) go through the cron scheduler and are governed by cron's own limits, not this cap. The cap is read from `gateway.api_server.max_concurrent_runs` (default **10**; `0` disables the limit, negative values clamp to 0). When the cap is reached, new run-starting requests are rejected with **HTTP 429** `Too many concurrent runs (max N)` — clients should back off and retry.

### Stored history size for `previous_response_id` chaining

Each stored `/v1/responses` snapshot embeds the full cumulative conversation history (that is what `previous_response_id` and `conversation` chaining replay), including every tool output verbatim. A conversation with a few large tool outputs can therefore make a single `response_store.db` write several hundred KB. Set `gateway.api_server.history_tool_output_max_chars` (default **0** = store verbatim) to cap each tool output and each string tool-call argument in the **stored** history at that many characters; anything longer is cut to the head plus a `...[N more chars]` marker. User and assistant text is never touched, and the `response.completed` payload and incremental SSE events are unaffected. Because the stored history is what the model sees on the next chained turn, enabling the cap also trims what the model is replayed — leave it at 0 if your workflow needs complete tool outputs across turns.

## Security Headers

All responses include security headers:
- `X-Content-Type-Options: nosniff` — prevents MIME type sniffing
- `Referrer-Policy: no-referrer` — prevents referrer leakage

## CORS

The API server does **not** enable browser CORS by default.

For direct browser access, set an explicit allowlist:

```bash
API_SERVER_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

When CORS is enabled:
- **Preflight responses** include `Access-Control-Max-Age: 600` (10 minute cache)
- **SSE streaming responses** include CORS headers so browser EventSource clients work correctly
- **`X-Hermes-Session-Id`** is an allowed request header, so browsers on an allowlisted origin can request session continuation.
- **`Idempotency-Key`** is an allowed request header — clients can send it for deduplication (see [Idempotency keys](#idempotency-keys) for what a key covers and how long it is kept)

Most documented frontends such as Open WebUI connect server-to-server and do not need CORS at all.

## Compatible Frontends

Any frontend that supports the OpenAI API format works. Tested/documented integrations:

| Frontend | Stars | Connection |
|----------|-------|------------|
| [Open WebUI](../messaging/open-webui.md) | 126k | Full guide available |
| LobeChat | 73k | Custom provider endpoint |
| LibreChat | 34k | Custom endpoint in librechat.yaml |
| AnythingLLM | 56k | Generic OpenAI provider |
| NextChat | 87k | BASE_URL env var |
| ChatBox | 39k | API Host setting |
| Jan | 26k | Remote model config |
| HF Chat-UI | 8k | OPENAI_BASE_URL |
| big-AGI | 7k | Custom endpoint |
| OpenAI Python SDK | — | `OpenAI(base_url="http://localhost:8642/v1")` |
| curl | — | Direct HTTP requests |

## Multi-User Setup with Agents [#multi-user-setup-with-profiles]

To give multiple users their own isolated Hermes instance (separate config, memory, skills), use [agents](../profiles.md):

```bash
# Create a profile per user
hermes profile create alice
hermes profile create bob

# Configure each profile's API server on a different port. API_SERVER_* are env
# vars (not config.yaml keys), so write them to each profile's .env:
cat >> ~/.hermes/profiles/alice/.env <<EOF
API_SERVER_ENABLED=true
API_SERVER_PORT=8643
API_SERVER_KEY=alice-secret
EOF

cat >> ~/.hermes/profiles/bob/.env <<EOF
API_SERVER_ENABLED=true
API_SERVER_PORT=8644
API_SERVER_KEY=bob-secret
EOF

# Start each profile's gateway
hermes -p alice gateway &
hermes -p bob gateway &
```

Each agent's API server automatically advertises the agent name as the model ID:

- `http://localhost:8643/v1/models` → model `alice`
- `http://localhost:8644/v1/models` → model `bob`

In Open WebUI, add each as a separate connection. The model dropdown shows `alice` and `bob` as distinct models, each backed by a fully isolated Hermes instance. See the [Open WebUI guide](../messaging/open-webui.md#multi-user-setup-with-profiles) for details.

## Limitations

- **Message size** — a request body may be up to 10 MB. A message inside an accepted request reaches the agent whole, never cut.
- **Response storage** — stored responses (for `previous_response_id`) are persisted in SQLite and survive gateway restarts. Max 100 stored responses (LRU eviction).
- **No file upload** — inline images are supported on both `/v1/chat/completions` and `/v1/responses`, but uploaded files (`file`, `input_file`, `file_id`) and non-image document inputs are not supported through the API.
- **Simple OpenAI clients still see an alias** — `/v1/models` advertises the
  stable Hermes alias (`hermes-agent` or the active agent name). Richer
  clients can send explicit `provider` / `model_options` overrides on requests.

## Proxy Mode

The API server also serves as the backend for **gateway proxy mode**. When another Hermes gateway instance is configured with `GATEWAY_PROXY_URL` pointing at this API server, it forwards all messages here instead of running its own agent. This enables split deployments — for example, a Docker container handling Matrix E2EE that relays to a host-side agent.

See [Matrix Proxy Mode](../messaging/matrix.md#proxy-mode-matrix-adapter-in-a-separate-environment) for the full setup guide.
