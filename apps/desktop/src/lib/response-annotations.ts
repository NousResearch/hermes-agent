/** Self-contained response references: the draft, queue and saved message all
 * carry the same data. No local-storage lookup is required to recover a reply.
 *
 * Wire contract (v1, documented in `apps/desktop/docs/response-annotations.md`):
 *   - Token: `@annotation:\`<escaped-json>\`` (backticks, `@`, `<`, `>`, `/` escaped as `\uXXXX`)
 *   - Payload: `{ type: 'response-annotations', version: 1, label: string (<=80), annotations: 1..1000 }`
 *   - Entry: `{ id: non-empty unique string, text: non-empty string (<=64k), comment: string (<=64k) }`
 *   - Total wire JSON length: `<= 512_000` UTF-16 code units.
 */
export interface ResponseAnnotation {
  id: string
  text: string
  comment: string
}

export interface ResponseAnnotations {
  type: 'response-annotations'
  version: 1
  label: string
  annotations: ResponseAnnotation[]
}

export interface ResponseAnnotationOpen {
  value: string
  editable: boolean
  remove?: boolean
  /** Passive previews never move focus; leave gives the plugin a pointer-gap grace period. */
  interaction?: 'hover' | 'focus' | 'leave'
  anchor?: { left: number; top: number; bottom: number; width: number }
}

const OPEN_EVENT = 'hermes:response-annotations-open'
const MAX_WIRE_CHARS = 512_000

/** Capture at the native boundary so plugins never depend on transcript markup. */
export function captureResponseSelection(): { text: string; range: Range; anchor: DOMRect } | null {
  const selection = window.getSelection()

  if (!selection?.rangeCount || selection.isCollapsed) {return null}
  const range = selection.getRangeAt(0).cloneRange()
  const ancestor = range.commonAncestorContainer
  const element = ancestor instanceof Element ? ancestor : ancestor.parentElement
  const response = element?.closest('[data-slot="aui_assistant-message-root"]')

  if (!response || !response.contains(range.startContainer) || !response.contains(range.endContainer)) {return null}

  if (element?.closest('input, textarea, [contenteditable="true"]')) {return null}
  // Range text (not Selection.toString()): Blink returns '' from the latter
  // for some real selections (unfocused window, composer-focused) while the
  // range always carries the exact selected text.
  const text = range.toString()

  if (!text.trim() || text.length > 64_000) {return null}

  return { text, range, anchor: range.getBoundingClientRect() }
}

function isValidResponseAnnotation(item: ResponseAnnotation | null | undefined, ids: Set<string>): boolean {
  if (
    !item ||
    typeof item.id !== 'string' ||
    !item.id ||
    ids.has(item.id) ||
    typeof item.text !== 'string' ||
    !item.text ||
    item.text.length > 64_000 ||
    typeof item.comment !== 'string' ||
    item.comment.length > 64_000
  ) {
    return false
  }

  ids.add(item.id)

  return true
}

export function parseResponseAnnotations(value: string): ResponseAnnotations | null {
  if (typeof value !== 'string' || value.length > MAX_WIRE_CHARS) {
    return null
  }

  try {
    const data = JSON.parse(value) as ResponseAnnotations

    if (
      data?.type !== 'response-annotations' ||
      data.version !== 1 ||
      typeof data.label !== 'string' ||
      data.label.length > 80 ||
      !Array.isArray(data.annotations) ||
      !data.annotations.length ||
      data.annotations.length > 1000
    ) {
      return null
    }

    const ids = new Set<string>()

    for (const item of data.annotations) {
      if (!isValidResponseAnnotation(item, ids)) {
        return null
      }
    }

    return data
  } catch {
    return null
  }
}

export function formatResponseAnnotations(data: ResponseAnnotations): string {
  const value = JSON.stringify(data)
    // Keep a single reference token and prevent selected @file:/slash content
    // from becoming a second executable reference in another surface.
    .replace(/[`@<>/]/g, char => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`)

  if (!parseResponseAnnotations(value)) {
    throw new Error('Invalid response annotations')
  }

  return `@annotation:\`${value}\``
}

/** Dispatches an annotation open/preview request to registered consumers.
 *  Returns `true` when a consumer claimed the request (by handling `onResponseAnnotationsOpen`
 *  without returning `false`, or calling `event.preventDefault()`). Returns `false` when no
 *  consumer claimed it so the host can render its built-in read-only fallback preview. */
export function openResponseAnnotations(request: ResponseAnnotationOpen): boolean {
  if (!parseResponseAnnotations(request.value)) {
    return false
  }

  const event = new CustomEvent<ResponseAnnotationOpen>(OPEN_EVENT, {
    cancelable: true,
    detail: request
  })
  window.dispatchEvent(event)

  return event.defaultPrevented
}

/** Subscribe to annotation open/preview requests. Returning anything other than `false`
 *  claims the request and suppresses the host's built-in plugin-absent fallback preview. */
export function onResponseAnnotationsOpen(listener: (request: ResponseAnnotationOpen) => unknown): () => void {
  const receive = (event: Event) => {
    if (listener((event as CustomEvent<ResponseAnnotationOpen>).detail) !== false) {
      event.preventDefault()
    }
  }

  window.addEventListener(OPEN_EVENT, receive)

  return () => window.removeEventListener(OPEN_EVENT, receive)
}
