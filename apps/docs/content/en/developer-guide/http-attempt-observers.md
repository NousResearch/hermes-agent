---
title: "HTTP attempt and auxiliary stream observers"
description: "Correlate provider HTTP retries, logical request terminals, and auxiliary stream outcomes in a plugin."
---

# HTTP attempt and auxiliary stream observers

Use `http_attempt_start`, `http_attempt_headers`, `http_attempt_end`, and
`auxiliary_stream_end` to observe retry and stream boundaries from a plugin.
See [Observer Hooks](./observer-hooks) for the shared payload and correlation rules.

## Logical request terminals

`post_api_request` fires for a normalized provider response, including a capped
or partial response before truncation recovery. A `finish_reason` of `length`
can still carry usage. When usage is missing, its value remains unknown. Use the
sanitized `response` for logging. `assistant_message` is the raw normalized message.

`api_request_error` also fires on interrupts and redirected attempts. Early
request rebuilds and interpreter exits keep their original request identity.
Protocol fallback preserves the failed request's API mode. Each request start
allows at most one terminal dispatch across the post and error paths, even
when a retry reuses an identifier. A failed attempt to prepare a terminal
payload leaves the request eligible for a later terminal dispatch.

## HTTP attempts

For provider clients built by `build_keepalive_http_client` after an HTTP
subscriber registers, each httpx transport dispatch gets a distinct
`http_attempt_id`. SDK retries can share a logical `api_request_id`.

- `http_attempt_start` carries `http_attempt_id`, `endpoint_sha256`,
  `started_at`, and the owning turn, task, provider, and model when available.
- `http_attempt_headers` adds `status_code` and an optional `provider_request_id`.
- `http_attempt_end` adds `ended_at`, `api_duration`, `transport_outcome`, and
  the exception class in `error_type`. The outcomes are `body_exhausted`,
  `body_closed`, `body_error`, and `transport_error`.

An attempt ends when its body is exhausted or closed, or the transport or body
raises. The observer leaves body consumption, headers, and proxy and TLS policy
with the client. A cancelled logical request can lack `http_attempt_end` if its
body closure was never observed. Endpoint hashes are pseudonymous identifiers.
Requests outside an owning turn can have empty identity fields.

## Auxiliary stream terminals

For streams returned through `run_with_aux_hooks` or `arun_with_aux_hooks`, the
post hook records handoff. `auxiliary_stream_end` fires once when the stream is
exhausted, explicitly closed, or raises during consumption. It carries a
distinct `auxiliary_stream_id`, `started_at`, the auxiliary identity, timing,
an exception class, and any available `status_code`. `stream_outcome` is
`consumed`, `closed_early`, or `consumer_error`.

`usage` is the last normalized usage exposed by a supported Chat Completions
or Responses chunk, or `None`. `raw_provider_usage` carries the allowed numeric
counters, with optional provider response and request IDs in separate fields.
Native adapter translations can omit fields.

Terminal callbacks use the context captured by the owning attempt or stream
even when another profile consumes it. Chunks and exceptions still reach the
consumer. If the consumer neither exhausts nor closes a stream, its terminal
state stays unknown. Merge stream usage into its existing logical observation.
Count tokens at the logical request level.

Coverage is limited to instrumented clients and the supported auxiliary stream
paths. Provider app-server subprocesses and other transports fall outside those
paths. Retries that occur within a single HTTP transport dispatch share one
observation. Plugins own collection, retention, and pricing.
