/**
 * Correction pins on a lightbox image (WORK-030).
 *
 * Pins live in normalized image space (0..1 on each axis of the source
 * image), so zoom, pan and a window resize never move a pin off its target:
 * the marker is drawn at `x * 100%` / `y * 100%` of the image box, whatever
 * size that box has right now. Every pin set is bound to the SHA-256 of the
 * source bytes it was placed on; a different hash means a different image and
 * the old pins are dropped instead of being re-applied to new pixels.
 */

export interface ImagePin {
  id: string
  note: string
  /** Stays fixed once assigned, so "Pin 3" keeps its label after pin 2 is removed. */
  number: number
  /** Normalized 0..1, left to right across the source image. */
  x: number
  /** Normalized 0..1, top to bottom across the source image. */
  y: number
}

export type ImagePinSourceState =
  | { kind: 'error' }
  | { kind: 'hashing' }
  | { kind: 'ready'; sha256: string }

export interface ImagePinSession {
  nextNumber: number
  pins: ImagePin[]
  /** True once a re-hash found new bytes and cleared the previous pins. */
  invalidated: boolean
  source: ImagePinSourceState
}

/** Backend contract (hermes_cli/web_routers/image_pins.py MAX_PINS / MAX_NOTE_CHARS). */
export const MAX_IMAGE_PINS = 20
export const MAX_IMAGE_PIN_NOTE_CHARS = 500

/** Characters as the backend counts them (code points, not UTF-16 units). */
export function noteLength(note: string): number {
  return Array.from(note).length
}

export function emptyImagePinSession(): ImagePinSession {
  return { invalidated: false, nextNumber: 1, pins: [], source: { kind: 'hashing' } }
}

export function clampUnit(value: number): number {
  if (!Number.isFinite(value)) {
    return 0.5
  }

  return Math.min(1, Math.max(0, value))
}

/**
 * Map a viewport point onto the image's on-screen box. The box comes from
 * `getBoundingClientRect()`, which already includes the zoom/pan transform,
 * so the same source pixel yields the same coordinates at any zoom level.
 */
export function normalizePoint(
  clientX: number,
  clientY: number,
  box: { height: number; left: number; top: number; width: number }
): { x: number; y: number } | null {
  if (!(box.width > 0) || !(box.height > 0)) {
    return null
  }

  const x = (clientX - box.left) / box.width
  const y = (clientY - box.top) / box.height

  if (x < 0 || x > 1 || y < 0 || y > 1) {
    return null
  }

  return { x, y }
}

/** Pins may only be placed once the source bytes have a known hash. */
export function canPlacePins(session: ImagePinSession): boolean {
  return session.source.kind === 'ready'
}

export function addImagePin(session: ImagePinSession, point: { x: number; y: number }): ImagePinSession {
  if (!canPlacePins(session) || session.pins.length >= MAX_IMAGE_PINS) {
    return session
  }

  const number = session.nextNumber

  return {
    ...session,
    invalidated: false,
    nextNumber: number + 1,
    pins: [...session.pins, { id: `image-pin-${number}`, note: '', number, x: clampUnit(point.x), y: clampUnit(point.y) }]
  }
}

export function moveImagePin(session: ImagePinSession, id: string, dx: number, dy: number): ImagePinSession {
  return {
    ...session,
    pins: session.pins.map(pin =>
      pin.id === id ? { ...pin, x: clampUnit(pin.x + dx), y: clampUnit(pin.y + dy) } : pin
    )
  }
}

/** Longer notes (typed or pasted) are cut at the backend limit; the panel says so. */
export function updateImagePinNote(session: ImagePinSession, id: string, note: string): ImagePinSession {
  const capped = noteLength(note) > MAX_IMAGE_PIN_NOTE_CHARS ? Array.from(note).slice(0, MAX_IMAGE_PIN_NOTE_CHARS).join('') : note

  return { ...session, pins: session.pins.map(pin => (pin.id === id ? { ...pin, note: capped } : pin)) }
}

/**
 * Drop the pins a successful edit consumed: only those still exactly as they
 * were sent. Pins added, re-worded or moved while the send was pending stay,
 * so edits made during the request are never lost.
 */
export function removeSentImagePins(
  session: ImagePinSession,
  sent: readonly { note: string; number: number; x: number; y: number }[]
): ImagePinSession {
  const consumed = (pin: ImagePin) =>
    sent.some(item => item.number === pin.number && item.note === pin.note.trim() && item.x === pin.x && item.y === pin.y)

  return { ...session, pins: session.pins.filter(pin => !consumed(pin)) }
}

export function removeImagePin(session: ImagePinSession, id: string): ImagePinSession {
  return { ...session, pins: session.pins.filter(pin => pin.id !== id) }
}

export function clearImagePins(session: ImagePinSession): ImagePinSession {
  return { ...session, pins: [] }
}

/**
 * Record a fresh hash of the source bytes. Same hash keeps the pins; a
 * different hash (the image was replaced or edited) clears them and flags the
 * session so the UI can say why they disappeared.
 */
export function applySourceHash(session: ImagePinSession, sha256: string): ImagePinSession {
  const previous = session.source.kind === 'ready' ? session.source.sha256 : null

  if (previous === sha256) {
    return session
  }

  const hadPins = session.pins.length > 0

  return {
    ...session,
    invalidated: previous !== null && hadPins,
    pins: previous === null ? session.pins : [],
    source: { kind: 'ready', sha256 }
  }
}

/** Hashing failed: no hash means no binding, so existing pins cannot be trusted either. */
export function applySourceHashError(session: ImagePinSession): ImagePinSession {
  return { ...session, invalidated: session.pins.length > 0, pins: [], source: { kind: 'error' } }
}

export function pinsWithNotes(session: ImagePinSession): ImagePin[] {
  return session.pins.filter(pin => pin.note.trim().length > 0)
}
