/**
 * Original pixel-art SVG tails, icons, and 4-way screen-aware placement helper
 * for the G1 pet companion UI. Pure inline SVGs (`shapeRendering="crispEdges"`)
 * with zero image assets and zero external dependencies.
 */

export type BubbleSide = 'above' | 'below' | 'left' | 'right'
export type PetChatStyle = 'pixel' | 'hermes'

const PET_CHAT_STYLE_KEY = 'hermes.desktop.pet-chat-style.v1'

export function loadPetChatStyle(): PetChatStyle {
  try {
    return window.localStorage.getItem(PET_CHAT_STYLE_KEY) === 'hermes' ? 'hermes' : 'pixel'
  } catch {
    return 'pixel'
  }
}

export function savePetChatStyle(style: PetChatStyle): void {
  try {
    window.localStorage.setItem(PET_CHAT_STYLE_KEY, style)
  } catch {
    // Storage unavailable: keep in-memory choice without throwing.
  }
}

export interface ScreenArea {
  availLeft: number
  availTop: number
  availWidth: number
  availHeight: number
}

export interface OverlayPlacementInput {
  petScreenX: number
  petScreenY: number
  petW: number
  petH: number
  boxW: number
  boxH: number
  screen: ScreenArea
  gap?: number
  edgeMargin?: number
}

/**
 * Pick the best side (`above`, `below`, `left`, `right`) for the pet's bubble
 * or chat panel so it avoids screen-edge overflow while keeping the pet visible.
 *
 * - Near right edge → prefer `left` of pet
 * - Near left edge → prefer `right` of pet
 * - Otherwise → prefer `above`, falling back to `below`, then widest horizontal side
 */
export function chooseOverlaySide({
  petScreenX,
  petScreenY,
  petW,
  petH,
  boxW,
  boxH,
  screen,
  gap = 16,
  edgeMargin = 14
}: OverlayPlacementInput): BubbleSide {
  const { availLeft, availTop, availWidth, availHeight } = screen

  if (availWidth <= 0 || availHeight <= 0) {
    return 'above'
  }

  const petCx = petScreenX + petW / 2
  const spaceAbove = petScreenY - (availTop + edgeMargin)
  const spaceBelow = availTop + availHeight - edgeMargin - (petScreenY + petH)
  const spaceLeft = petScreenX - (availLeft + edgeMargin)
  const spaceRight = availLeft + availWidth - edgeMargin - (petScreenX + petW)

  const nearRight = petCx > availLeft + availWidth * 0.72
  const nearLeft = petCx < availLeft + availWidth * 0.28

  if (nearRight && spaceLeft >= boxW + gap) {
    return 'left'
  }

  if (nearLeft && spaceRight >= boxW + gap) {
    return 'right'
  }

  if (spaceAbove >= boxH + gap) {
    return 'above'
  }

  if (spaceBelow >= boxH + gap) {
    return 'below'
  }

  if (spaceLeft >= boxW + gap && spaceLeft >= spaceRight) {
    return 'left'
  }

  if (spaceRight >= boxW + gap) {
    return 'right'
  }

  const scores: Array<{ side: BubbleSide; room: number }> = [
    { side: 'above', room: spaceAbove - boxH },
    { side: 'below', room: spaceBelow - boxH },
    { side: 'left', room: spaceLeft - boxW },
    { side: 'right', room: spaceRight - boxW }
  ]

  scores.sort((a, b) => b.room - a.room)

  return scores[0]?.side ?? 'above'
}

export interface OverlayWindowRect {
  x: number
  y: number
  width: number
  height: number
}

export interface OverlayLayoutResult {
  side: BubbleSide
  bounds: OverlayWindowRect
  /** Exact local position of the pet sprite inside `bounds` so `bounds.x + petLocalX === petScreenX` (0px jump!). */
  petLocalX: number
  petLocalY: number
  /** Exact local position of the bubble/panel inside `bounds`. */
  boxLocalX: number
  boxLocalY: number
  /** Clamped pixel offset along the bubble's edge so the tail points directly at the pet. */
  tailPx: number
}

const clampNum = (v: number, lo: number, hi: number): number => (hi < lo ? lo : Math.max(lo, Math.min(v, hi)))

/**
 * Compute multi-monitor-safe overlay window bounds, best side (`above` | `below`
 * | `left` | `right`), and exact tail offset (`tailPx`) while keeping the pet
 * pinned at `(petScreenX, petScreenY)` on its CURRENT monitor.
 *
 * Guarantees:
 * - Never overflows the pet's current monitor (`screen.availLeft/Top/Width/Height`).
 * - Never pushes the bubble onto a different monitor from the pet.
 * - Keeps the pet free to sit at extreme corners/edges (minimal `petEdgePad`).
 * - Computes `tailPx` so the speech/thought tail continuously points at the pet.
 */
export function computeOverlayLayout({
  petScreenX,
  petScreenY,
  petW,
  petH,
  boxW,
  boxH,
  screen,
  gap = 14,
  edgeMargin = 8,
  petEdgePad = 8
}: OverlayPlacementInput & { petEdgePad?: number }): OverlayLayoutResult {
  const side = chooseOverlaySide({
    petScreenX,
    petScreenY,
    petW,
    petH,
    boxW,
    boxH,
    screen,
    gap,
    edgeMargin
  })

  const { availLeft, availTop, availWidth, availHeight } = screen
  const horizontal = side === 'left' || side === 'right'
  const width = horizontal
    ? Math.min(availWidth, Math.round(boxW + petW + gap + petEdgePad * 2 + 16))
    : Math.min(availWidth, Math.round(Math.max(boxW, petW) + petEdgePad * 2 + 16))
  const height = horizontal
    ? Math.min(availHeight, Math.round(Math.max(boxH, petH) + petEdgePad * 2 + 16))
    : Math.min(availHeight, Math.round(boxH + petH + gap + petEdgePad * 2 + 16))

  const petCx = petScreenX + petW / 2
  const petCy = petScreenY + petH / 2

  let rawX: number
  let rawY: number

  if (side === 'above') {
    rawX = petCx - width / 2
    rawY = petScreenY + petH + petEdgePad - height
  } else if (side === 'below') {
    rawX = petCx - width / 2
    rawY = petScreenY - petEdgePad
  } else if (side === 'left') {
    rawX = petScreenX + petW + petEdgePad - width
    rawY = petCy - height / 2
  } else {
    // side === 'right'
    rawX = petScreenX - petEdgePad
    rawY = petCy - height / 2
  }

  const x = Math.round(clampNum(rawX, availLeft, availLeft + availWidth - width))
  const y = Math.round(clampNum(rawY, availTop, availTop + availHeight - height))

  // Keep the pet pinned at its exact screen position inside `bounds` (0px movement!).
  const petLocalX = Math.round(clampNum(petScreenX - x, 0, Math.max(0, width - petW)))
  const petLocalY = Math.round(clampNum(petScreenY - y, 0, Math.max(0, height - petH)))

  // Place the bubble/panel around the pet inside `bounds`, clamped so it never clips.
  let boxLocalX: number
  let boxLocalY: number

  if (side === 'above') {
    boxLocalX = Math.round(clampNum(petLocalX + petW / 2 - boxW / 2, petEdgePad, Math.max(petEdgePad, width - boxW - petEdgePad)))
    boxLocalY = Math.round(clampNum(petLocalY - gap - boxH, petEdgePad, Math.max(petEdgePad, height - boxH - petEdgePad)))
  } else if (side === 'below') {
    boxLocalX = Math.round(clampNum(petLocalX + petW / 2 - boxW / 2, petEdgePad, Math.max(petEdgePad, width - boxW - petEdgePad)))
    boxLocalY = Math.round(clampNum(petLocalY + petH + gap, petEdgePad, Math.max(petEdgePad, height - boxH - petEdgePad)))
  } else if (side === 'left') {
    boxLocalX = Math.round(clampNum(petLocalX - gap - boxW, petEdgePad, Math.max(petEdgePad, width - boxW - petEdgePad)))
    boxLocalY = Math.round(clampNum(petLocalY + petH / 2 - boxH / 2, petEdgePad, Math.max(petEdgePad, height - boxH - petEdgePad)))
  } else {
    boxLocalX = Math.round(clampNum(petLocalX + petW + gap, petEdgePad, Math.max(petEdgePad, width - boxW - petEdgePad)))
    boxLocalY = Math.round(clampNum(petLocalY + petH / 2 - boxH / 2, petEdgePad, Math.max(petEdgePad, height - boxH - petEdgePad)))
  }

  // Tail offset relative to the bubble's own edge so it points straight at the pet
  // while staying strictly on the flat straight border (never past rounded corners).
  const minTailInset = horizontal ? Math.min(26, Math.floor(boxH / 2)) : Math.min(26, Math.floor(boxW / 2))
  const tailPx = horizontal
    ? Math.round(clampNum(petLocalY + petH / 2 - boxLocalY, minTailInset, Math.max(minTailInset, boxH - minTailInset)))
    : Math.round(clampNum(petLocalX + petW / 2 - boxLocalX, minTailInset, Math.max(minTailInset, boxW - minTailInset)))

  return {
    side,
    bounds: { x, y, width, height },
    petLocalX,
    petLocalY,
    boxLocalX,
    boxLocalY,
    tailPx
  }
}

/** 4-way speech tail: swept RPG pixel tail in 'pixel' mode, organically curved Bézier tail in 'hermes' mode. */
export function PixelSpeechTail({
  petStyle = 'pixel',
  side = 'above'
}: {
  petStyle?: PetChatStyle
  side?: BubbleSide
}) {
  if (petStyle === 'hermes') {
    if (side === 'below') {
      return (
        <svg aria-hidden="true" className="pet-px-tail tail-top" viewBox="0 0 22 13">
          <path
            d="M0 13 C5 13 7 6 10.2 2.2 C11 1.2 12.2 1.4 12.4 2.7 C12.9 6.8 15.8 13 22 13 Z"
            data-fill="surface"
            fill="var(--pet-surface)"
          />
          <path
            d="M0.5 12.5 C5 12.5 7 6 10.2 2.2 C11 1.2 12.2 1.4 12.4 2.7 C12.9 6.8 15.8 12.5 21.5 12.5"
            fill="none"
            stroke="var(--ui-stroke-secondary)"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="1"
          />
        </svg>
      )
    }

    if (side === 'left') {
      return (
        <svg aria-hidden="true" className="pet-px-tail tail-right" viewBox="0 0 13 22">
          <path
            d="M0 0 C0 5 7 7 10.8 10.2 C11.8 11 11.6 12.2 10.3 12.4 C6.2 12.9 0 15.8 0 22 Z"
            data-fill="surface"
            fill="var(--pet-surface)"
          />
          <path
            d="M0.5 0.5 C0.5 5 7 7 10.8 10.2 C11.8 11 11.6 12.2 10.3 12.4 C6.2 12.9 0.5 15.8 0.5 21.5"
            fill="none"
            stroke="var(--ui-stroke-secondary)"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="1"
          />
        </svg>
      )
    }

    if (side === 'right') {
      return (
        <svg aria-hidden="true" className="pet-px-tail tail-left" viewBox="0 0 13 22">
          <path
            d="M13 0 C13 5 6 7 2.2 10.2 C1.2 11 1.4 12.2 2.7 12.4 C6.8 12.9 13 15.8 13 22 Z"
            data-fill="surface"
            fill="var(--pet-surface)"
          />
          <path
            d="M12.5 0.5 C12.5 5 6 7 2.2 10.2 C1.2 11 1.4 12.2 2.7 12.4 C6.8 12.9 12.5 15.8 12.5 21.5"
            fill="none"
            stroke="var(--ui-stroke-secondary)"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="1"
          />
        </svg>
      )
    }

    // Default: side === 'above' (tail molded smoothly out of bottom border)
    return (
      <svg aria-hidden="true" className="pet-px-tail tail-bottom" viewBox="0 0 22 13">
        <path
          d="M0 0 C5 0 7 7 10.2 10.8 C11 11.8 12.2 11.6 12.4 10.3 C12.9 6.2 15.8 0 22 0 Z"
          data-fill="surface"
          fill="var(--pet-surface)"
        />
        <path
          d="M0.5 0.5 C5 0.5 7 7 10.2 10.8 C11 11.8 12.2 11.6 12.4 10.3 C12.9 6.2 15.8 0.5 21.5 0.5"
          fill="none"
          stroke="var(--ui-stroke-secondary)"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth="1"
        />
      </svg>
    )
  }

  if (side === 'below') {
    return (
      <svg aria-hidden="true" className="pet-px-tail tail-top" shapeRendering="crispEdges" viewBox="0 0 18 12">
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="12" x="2" y="10" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="8" x="4" y="8" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="6" x="4" y="6" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="4" x="6" y="4" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="2" x="6" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="8" />
        <rect fill="var(--pet-outline)" height="4" width="2" x="2" y="4" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="4" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="4" x="6" y="0" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="10" y="4" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="10" y="6" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="12" y="8" />
      </svg>
    )
  }

  if (side === 'left') {
    return (
      <svg aria-hidden="true" className="pet-px-tail tail-right" shapeRendering="crispEdges" viewBox="0 0 12 18">
        <rect data-fill="surface" fill="var(--pet-surface)" height="12" width="2" x="0" y="2" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="8" width="2" x="2" y="4" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="6" width="2" x="4" y="4" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="4" width="2" x="6" y="6" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="2" x="8" y="6" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="4" x="4" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="4" />
        <rect fill="var(--pet-outline)" height="4" width="2" x="10" y="6" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="8" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="6" y="10" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="4" y="10" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="12" />
      </svg>
    )
  }

  if (side === 'right') {
    return (
      <svg aria-hidden="true" className="pet-px-tail tail-left" shapeRendering="crispEdges" viewBox="0 0 12 18">
        <rect data-fill="surface" fill="var(--pet-surface)" height="12" width="2" x="10" y="2" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="8" width="2" x="8" y="4" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="6" width="2" x="6" y="4" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="4" width="2" x="4" y="6" />
        <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="2" x="2" y="6" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="4" x="4" y="2" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="4" />
        <rect fill="var(--pet-outline)" height="4" width="2" x="0" y="6" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="8" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="4" y="10" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="6" y="10" />
        <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="12" />
      </svg>
    )
  }

  // Default: side === 'above' (swept RPG pixel tail molded out of bottom border)
  return (
    <svg aria-hidden="true" className="pet-px-tail tail-bottom" shapeRendering="crispEdges" viewBox="0 0 18 12">
      <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="12" x="2" y="0" />
      <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="8" x="4" y="2" />
      <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="6" x="4" y="4" />
      <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="4" x="6" y="6" />
      <rect data-fill="surface" fill="var(--pet-surface)" height="2" width="2" x="6" y="8" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="2" />
      <rect fill="var(--pet-outline)" height="4" width="2" x="2" y="4" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="4" y="8" />
      <rect fill="var(--pet-outline)" height="2" width="4" x="6" y="10" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="8" y="8" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="10" y="6" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="10" y="4" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="12" y="2" />
    </svg>
  )
}

/** Two descending thought-puffs oriented toward the pet. */
export function PixelThoughtPuffs({
  petStyle = 'pixel',
  side = 'above'
}: {
  petStyle?: PetChatStyle
  side?: BubbleSide
}) {
  const cls =
    side === 'above' ? 'tail-bottom' : side === 'below' ? 'tail-top' : side === 'left' ? 'tail-right' : 'tail-left'

  if (petStyle === 'hermes') {
    return (
      <svg aria-hidden="true" className={`pet-px-thought-puffs ${cls}`} viewBox="0 0 16 14">
        <circle cx="8" cy="4" fill="var(--pet-surface)" r="3.2" stroke="var(--ui-stroke-secondary)" strokeWidth="1" />
        <circle cx="8" cy="11" fill="var(--pet-surface)" r="1.8" stroke="var(--ui-stroke-secondary)" strokeWidth="1" />
      </svg>
    )
  }

  return (
    <svg aria-hidden="true" className={`pet-px-thought-puffs ${cls}`} shapeRendering="crispEdges" viewBox="0 0 16 14">
      <rect fill="var(--pet-outline)" height="2" width="6" x="4" y="0" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="2" y="2" />
      <rect fill="var(--pet-outline)" height="2" width="2" x="10" y="2" />
      <rect fill="var(--pet-surface)" height="2" width="6" x="4" y="2" />
      <rect fill="var(--pet-outline)" height="2" width="6" x="4" y="4" />
      <rect fill="var(--pet-outline)" height="4" width="4" x="6" y="8" />
      <rect fill="var(--pet-surface)" height="2" width="2" x="7" y="9" />
    </svg>
  )
}

/** Staggered pixel dots — mount ONLY while waiting for an answer. */
export function PixelDots() {
  return (
    <span aria-hidden="true" className="pet-px-dots">
      <span className="pet-px-dot" />
      <span className="pet-px-dot" />
      <span className="pet-px-dot" />
    </span>
  )
}

export function PixelChatCueIcon() {
  return (
    <svg aria-hidden="true" height="14" shapeRendering="crispEdges" viewBox="0 0 16 14" width="16">
      <rect fill="currentColor" height="2" width="12" x="2" y="1" />
      <rect fill="currentColor" height="6" width="2" x="0" y="3" />
      <rect fill="currentColor" height="6" width="2" x="14" y="3" />
      <rect fill="currentColor" height="2" width="3" x="2" y="9" />
      <rect fill="currentColor" height="2" width="7" x="7" y="9" />
      <rect fill="currentColor" height="2" width="2" x="3" y="11" />
      <rect fill="currentColor" height="1" width="2" x="5" y="11" />
      <rect fill="currentColor" height="2" width="2" x="4" y="5" />
      <rect fill="currentColor" height="2" width="2" x="7" y="5" />
      <rect fill="currentColor" height="2" width="2" x="10" y="5" />
    </svg>
  )
}

export function PixelExclaimIcon() {
  return (
    <svg aria-hidden="true" height="16" shapeRendering="crispEdges" viewBox="0 0 8 16" width="8">
      <rect fill="currentColor" height="9" width="4" x="2" y="1" />
      <rect fill="currentColor" height="3" width="4" x="2" y="12" />
    </svg>
  )
}

export function PixelExpandIcon() {
  return (
    <svg aria-hidden="true" height="10" shapeRendering="crispEdges" viewBox="0 0 10 10" width="10">
      <rect fill="currentColor" height="2" width="4" x="5" y="1" />
      <rect fill="currentColor" height="2" width="2" x="7" y="3" />
      <rect fill="currentColor" height="2" width="2" x="5" y="3" />
      <rect fill="currentColor" height="4" width="2" x="1" y="5" />
      <rect fill="currentColor" height="2" width="2" x="3" y="7" />
      <rect fill="currentColor" height="2" width="2" x="3" y="5" />
    </svg>
  )
}

export function PixelShrinkIcon() {
  return (
    <svg aria-hidden="true" height="10" shapeRendering="crispEdges" viewBox="0 0 10 10" width="10">
      <rect fill="currentColor" height="2" width="2" x="1" y="1" />
      <rect fill="currentColor" height="2" width="2" x="3" y="3" />
      <rect fill="currentColor" height="2" width="2" x="1" y="3" />
      <rect fill="currentColor" height="2" width="2" x="7" y="7" />
      <rect fill="currentColor" height="2" width="2" x="5" y="5" />
      <rect fill="currentColor" height="2" width="2" x="7" y="5" />
    </svg>
  )
}

export function PixelCloseIcon() {
  return (
    <svg aria-hidden="true" height="10" shapeRendering="crispEdges" viewBox="0 0 10 10" width="10">
      <rect fill="currentColor" height="2" width="2" x="1" y="1" />
      <rect fill="currentColor" height="2" width="2" x="7" y="1" />
      <rect fill="currentColor" height="4" width="4" x="3" y="3" />
      <rect fill="currentColor" height="2" width="2" x="1" y="7" />
      <rect fill="currentColor" height="2" width="2" x="7" y="7" />
    </svg>
  )
}
