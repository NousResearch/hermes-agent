# Response Annotation Attachments (Composer SDK v1)

Hermes Desktop supports self-contained response annotation attachments so a user can collect passage/comment feedback across an assistant message and attach it to their next reply as a single native chip without storing hidden sidecar state in `localStorage`.

On stock Hermes builds that do not ship `host.composer.annotations` (`version === 1`), plugins fall back to inserting plain quoted text through the public draft API (see `plugin-catalog/annotate-for-hermes.yaml:17-20`).

## Versioned Wire Contract (`version: 1`)

### Wire token

Response annotations travel inline in draft text, queued turns, and persisted user messages as a single `@annotation:` reference recognized by `WIRE_REFERENCE_KINDS` and `referenceRe()` (`apps/desktop/src/components/assistant-ui/reference-kinds.ts`):

```text
@annotation:`<escaped-json>`
```

`formatResponseAnnotations()` (`apps/desktop/src/lib/response-annotations.ts`) encodes JSON with `JSON.stringify` and escapes `` ` ``, `@`, `<`, `>`, and `/` as `\uXXXX`. That guarantees:

- The entire attachment stays inside one backtick-fenced wire token.
- Selected text containing `@file:`, `@session:`, `/command`, backticks, or HTML cannot hydrate into secondary directives or markup on any surface.
- Every character round-trips losslessly through `JSON.parse()` / `parseResponseAnnotations()`.

### Payload schema (`version: 1`)

```json
{
  "type": "response-annotations",
  "version": 1,
  "label": "2 annotations",
  "annotations": [
    {
      "id": "ann-1",
      "text": "Exact selected assistant passage",
      "comment": "Optional user comment (may be empty string)"
    }
  ]
}
```

| Field | Type / Constraint | Validation rule |
| --- | --- | --- |
| Wire JSON string | `string` | `length <= 512_000` (`MAX_WIRE_CHARS`) |
| `type` | `'response-annotations'` | Exact literal required |
| `version` | `1` | Exact integer `1`; unknown versions are rejected fail-closed |
| `label` | `string` | `length <= 80` |
| `annotations` | `ResponseAnnotation[]` | Non-empty array, `1 <= length <= 1000` |
| `annotations[i].id` | `string` | Non-empty, unique within the batch |
| `annotations[i].text` | `string` | Non-empty, `length <= 64_000` |
| `annotations[i].comment` | `string` | String (may be `""`), `length <= 64_000` |

### Fail-closed validation & versioning

- `parseResponseAnnotations(value)` returns `null` for malformed JSON, unknown `type` or `version`, duplicate `id` values, empty batches, or any violated size limit.
- `formatResponseAnnotations(data)` re-validates the escaped wire output with `parseResponseAnnotations` and throws `Error('Invalid response annotations')` instead of emitting a truncated or unparseable token.
- Future breaking schema changes must bump `version` (e.g. `version: 2`); a `v1` parser rejects newer versions rather than misinterpreting fields.

## Desktop SDK Surface

### `host.composer.annotations` (`version: 1`)

Exposed on `composerHost.annotations` (`apps/desktop/src/sdk/composer.ts`):

- `version`: `1` (plugins feature-detect `host.composer.annotations?.version === 1`).
- `captureSelection()`: captures a non-collapsed, non-whitespace selection (`text.trim().length > 0`, `text.length <= 64_000`) fully inside `[data-slot="aui_assistant-message-root"]` and outside editable inputs, reading `Range.toString()` and returning `{ text, range, anchor }` (cloned `Range` and `DOMRect`).
- `format(data)` / `parse(value)`: validate and convert between `ResponseAnnotations` and the `@annotation:\`...\`` wire token.
- `onOpen(listener)`: subscribes to `hermes:response-annotations-open` (`CustomEvent<ResponseAnnotationOpen>`, `cancelable: true`). Returning anything other than `false` calls `event.preventDefault()` and claims the request.

### Plugin-absent readable fallback

Because `@annotation:` payloads are self-contained inside persisted messages and drafts, a native chip remains visible even if the plugin that created it is later disabled, uninstalled, or absent on another machine:

- `openResponseAnnotations(request)` returns `boolean` (`true` when a consumer claimed the cancelable event, `false` when unclaimed).
- When a user activates (clicks or presses `Enter` / `Space` on) a saved or draft annotation chip and no consumer claims the request, Desktop renders its built-in read-only `AnnotationFallbackPopover` displaying the batch label plus every quoted passage and comment (selectable text, keyboard `Escape` + Close dismissal with focus restoration).
- When no consumer claims `remove: true` on a draft chip's remove control (`[data-annotation-remove]`), the composer removes the chip from the editor and dispatches an `input` event so the draft stays editable without the plugin.
- When a plugin listener is registered via `onOpen`, it claims the event and suppresses the built-in fallback completely.

### Plugin-field dictation (`host.composer.dictation` vs `useSurfaceDictation`)

Desktop offers two complementary dictation seams for plugin fields:

1. **React plugin surfaces (`useSurfaceDictation` + `DictationStrip`, `apps/desktop/src/sdk/index.ts`):** preferred for React components rendered inside Desktop. Provides explicit `{ connectionId, profile }` ownership and a non-submitting transcript destination (`apps/desktop/src/app/chat/composer/hooks/use-surface-dictation.ts`).
2. **Imperative / non-React plugin surfaces (`host.composer.dictation`, `version: 1`, `apps/desktop/src/sdk/composer.ts`):** shares the addressed composer's `useVoiceRecorder` so vanilla-JS plugins (such as `annotate-for-hermes`) inherit the composer's STT configuration, active mic strip, and `$voiceOwner` exclusivity without allocating a second recorder. Its invariants are:
   - **Synchronous ownership:** `usePluginDictation` checks `recorder.hasDictation()` before returning a handle, rejecting plugin takes while an ordinary composer take is still opening (pending microphone permission while `voiceStatus === 'idle'`), recording, or transcribing.
   - **Latched non-submitting destination:** plugin takes latch `allowSend: false` on `DictationDestination`. Even if `stopAndSend()` is invoked while a plugin take is active, `useVoiceRecorder` never invokes the composer's `onTranscriptAndSend` callback—non-empty speech settles only to the plugin recipient and empty speech never submits an existing composer draft.
