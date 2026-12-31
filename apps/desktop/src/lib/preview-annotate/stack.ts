import type { CompactIdentity } from './identity'
import type { AnnotateAnchor } from './in-page'

/**
 * Numbered pin stack for comment mode. Saving a pin only appends — it never
 * sends a turn. Numbers are assigned 1..N in add order and stay put if a pin
 * is removed, so Comment 3 in the composer still matches marker 3 on the page.
 */

export type AnnotatePinKind = 'area' | 'element'

export interface AnnotateRect {
  height: number
  width: number
  x: number
  y: number
}

/** What a pin knows about its element. One shape, owned by `identity`. */
export type AnnotateIdentity = CompactIdentity

export interface AnnotatePin {
  /** What an area is on, for drawing its mark again. Never told to the agent. */
  anchor?: AnnotateAnchor
  id: string
  identity?: AnnotateIdentity
  imageDataUrl: string
  kind: AnnotatePinKind
  note: string
  number: number
  /** `rect` from the start of the page, for an area, which has no selector. */
  page?: AnnotateRect
  pageTitle: string
  pageUrl: string
  rect: AnnotateRect
}

export interface AnnotateStack {
  nextNumber: number
  pins: AnnotatePin[]
}

/** With a `number` it is a saved comment being changed. */
export type AnnotatePinDraft = Omit<AnnotatePin, 'id' | 'number'> & { id?: string; number?: number }

export function emptyAnnotateStack(): AnnotateStack {
  return { nextNumber: 1, pins: [] }
}

export function addAnnotatePin(stack: AnnotateStack, draft: AnnotatePinDraft): AnnotateStack {
  const pin: AnnotatePin = {
    ...draft,
    id: draft.id || `annotate-${stack.nextNumber}`,
    number: stack.nextNumber
  }

  return {
    nextNumber: stack.nextNumber + 1,
    pins: [...stack.pins, pin]
  }
}

/** The stack once `draft`, new or a saved comment, has `note`. */
export function saveAnnotateDraft(stack: AnnotateStack, draft: AnnotatePinDraft, note: string): AnnotateStack {
  return draft.id && draft.number !== undefined
    ? updateAnnotatePinNote(stack, draft.id, note)
    : addAnnotatePin(stack, { ...draft, note })
}

export function updateAnnotatePinNote(stack: AnnotateStack, id: string, note: string): AnnotateStack {
  return {
    ...stack,
    pins: stack.pins.map(pin => (pin.id === id ? { ...pin, note } : pin))
  }
}

export function removeAnnotatePin(stack: AnnotateStack, id: string): AnnotateStack {
  return {
    ...stack,
    pins: stack.pins.filter(pin => pin.id !== id)
  }
}

export function clearAnnotateStack(stack: AnnotateStack): AnnotateStack {
  void stack

  return emptyAnnotateStack()
}

/** Clear a flushed batch while keeping comment numbers unique in this page session. */
export function clearAnnotatePins(stack: AnnotateStack): AnnotateStack {
  return { ...stack, pins: [] }
}

export interface AnnotateSession {
  /** In-progress pick that has a crop but no saved note yet. */
  draft: AnnotatePinDraft | null
  mode: boolean
  overlayLive: boolean
  stack: AnnotateStack
}

export function emptyAnnotateSession(): AnnotateSession {
  return { draft: null, mode: false, overlayLive: false, stack: emptyAnnotateStack() }
}

export function beginAnnotateMode(session: AnnotateSession): AnnotateSession {
  return { ...session, mode: true, overlayLive: true }
}

export function endAnnotateMode(session: AnnotateSession): AnnotateSession {
  return { ...session, draft: null, mode: false, overlayLive: false }
}
