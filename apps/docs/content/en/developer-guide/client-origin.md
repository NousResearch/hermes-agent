# Client origin contract

Per-message `client_origin` lets an adopting client tell the agent which surface sent a message
instead of the agent inferring it from the session's platform. The contract is additive and opt-in:
a client that never sends the field behaves exactly as before.

## Wire field

`prompt.submit` and `prompt.replace_queued` accept an optional `client_origin` object:

```json
{"client_id": "desktop", "input_kind": "text", "device_label": "mac"}
```

- `client_id` is required. It is lowercased and must match `^[a-z0-9][a-z0-9._-]{0,31}$`.
- `input_kind` is optional: `"text"` or `"voice"` (aliases `keyboard` → `text`, `mic` → `voice`);
  a missing/blank value defaults to `text`, or `voice` on a voice turn (`voice_turn` /
  `surface == "voice-live"`).
- `device_label` is optional. Whitespace is collapsed, it must match
  `^[a-z0-9][a-z0-9 ._-]{0,31}$`, and an empty label is dropped. Two devices with the same
  `client_id` but different labels are different surfaces for the marker delta.
- Unknown keys, multiline values, and malformed values are refused at admission rather than
  silently normalized away.

Admission normalizes the object and commits it in the admission's `display_v1.client_origin`; the
gateway persists it on the user row's `display_metadata.client_origin`. The server does **not**
infer an origin for platform adapters: a Telegram/Discord message is tagged only if its adapter
sends `client_origin`. Native messaging-adapter admissions (`native_text_v1`) do not send
`client_origin` today; if such a row carries `display_v1.client_origin`, native queue batching
splits on it exactly like local prompts.

### Relationship to other surfaces

- `surface_v1.client` is the connection-announced transport label for an admission. It is not
  guaranteed present or unique per device and carries no `input_kind` or `device_label`, so it is
  parallel metadata, not a replacement for `client_origin`.
- `pre_llm_call` receives both `client_origin` (the full normalized object or `None`) and `origin`
  (the `client_id` string, or `""` when absent). `origin` is a convenience string alias for plugins
  that key on a string rather than the full object; no second wire field is added.

## Prompt markers

At request build (`agent/turn_context.py:build_api_messages`) a transition-only marker is prepended
to the per-request wire copy of each tagged user row whose declared origin differs from the last
declared one:

```
[client: <client_id>[ · <device_label>] | <input_kind>]
```

- Persisted rows (`content`) are never rewritten; markers exist only on the wire copy.
- Omitting `client_origin` emits no marker and resets the delta chain, so the next tagged row
  re-announces its origin. No `[client: unknown | …]` marker is ever emitted.
- An origin-less non-human summary row (such as micro-compaction's assistant
  `_compressed_summary` marker) neither emits a marker nor resets the chain, so the next
  same-origin human message does not re-emit a duplicate marker.
- A merged summary+tail carrier whose tail row declares its own `client_origin` gets exactly one
  marker for that origin; an untagged tail emits no marker, resets the delta chain, and never uses
  the carried `compaction_last_origin`. A standalone summary announces the carried origin.
- Marker injection understands string content, list parts with `text`/`input_text`/`output_text`,
  dict-envelope content (for example `{"_multimodal": true, "content": [...]}`), and preserves an
  unknown provider block dict by wrapping it as a part beside the marker text part.

## Compaction carry

When a turn starts a compaction, the latest explicit origin before the summarized span is copied
onto the summary row's `display_metadata.compaction_last_origin`. Both a standalone summary
handoff and a merged summary+tail carrier keep the carry; the live human projection keeps the row's
own `client_origin` rather than treating the carried origin as the sender's. A merged carrier whose
tail is an untagged human row still keeps the carried field for the next handoff, but it does not
emit a marker from it. Replay preserves both `display_metadata.client_origin` and
`display_metadata.compaction_last_origin`.

## Sidecar fidelity

The `api_content` sidecar records the exact wire bytes sent to the API. For a tagged current turn
the marker is applied before the sidecar is stamped (and before mid-turn backfill), and marker
plans are computed over the same canonicalized replay rows on every path, so `api_content` equals
the wire content and replay is byte-stable. Historical tagged rows that replay a sidecar and then
receive a canonical marker have that sidecar updated in the store (row-addressed CAS; a read-only
or detached row with no durable address is left untouched) to the final wire bytes. Stored message
`content` is never rewritten by markers; the sidecar update is the only persistence carve-out.
Marker injection is idempotent, so a replayed sidecar that already begins with the marker is not
marked twice.
