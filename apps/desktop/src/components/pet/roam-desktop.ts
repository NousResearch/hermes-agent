/**
 * Pure geometry for the popped-out pet's roam — the desktop-coordinate sibling
 * of `roam-geometry.ts` (which measures the in-window DOM). Everything here is
 * in absolute screen DIPs and takes an injectable `rng`, so the boundaries and
 * multi-monitor planning are unit-testable without Electron or a DOM.
 *
 * The *decisions* (rest vs stroll vs hop, dwell times, stroll length) still come
 * from `roam-behavior.ts`; this file only answers "where may the pet stand" and
 * "how does it get to the next area". It reuses `pickStrollTarget` so a desktop
 * stroll has the same feel as the original in-window one.
 *
 * Avatar-agnostic on purpose: the only pet input is the sprite's pixel size.
 */

import { pickStrollTarget, type Rng } from './roam-behavior'

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

/** Top-left range the pet sprite may occupy inside an area. */
export interface PetBounds {
  minX: number
  maxX: number
  minY: number
  maxY: number
}

export interface RoamPoint {
  x: number
  y: number
}

/** One step of a plan: walk (continuous) or leap (hop across a monitor seam). */
export interface RoamLeg extends RoamPoint {
  kind: 'walk' | 'leap'
}

// Autonomous roaming keeps this far from an area edge. Dragging is never
// limited by it (it is a roam preference, not a wall).
export const ROAM_EDGE_MARGIN = 4
// Monitors count as adjacent when their work areas touch within this many DIPs
// (taskbars/rounding leave 1-2px gaps on some setups).
const SEAM_TOLERANCE = 4
// Chance that a stroll beat crosses to a neighbouring monitor when one exists.
export const CROSS_CHANCE = 0.3

/** The wanderable top-left range for a pet of size `petW`×`petH` inside `area`. */
export function petBoundsIn(area: Rect, petW: number, petH: number, margin = ROAM_EDGE_MARGIN): PetBounds {
  const minX = area.x + margin
  const minY = area.y + margin

  return {
    minX,
    maxX: Math.max(minX, area.x + area.width - petW - margin),
    minY,
    maxY: Math.max(minY, area.y + area.height - petH - margin)
  }
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** Structural copy of `PetDesktopInfo` (store/pet-overlay.ts) — kept local so this file stays dependency-free. */
export interface DesktopInfoLike {
  displays: Array<{ workArea: Rect }>
  host: { bounds: Rect; minimized: boolean; visible: boolean } | null
}

/**
 * The rectangles the pet may wander for a roam scope.
 *  - `desktop`: every display's work area (taskbar/menu bar excluded). Falls back
 *    to `fallback` (the overlay's own monitor) if main reported none.
 *  - `window`: only the Hermes window's content rect — and none at all while it
 *    is minimized, hidden or gone, which pauses roaming until it is restored.
 * A `window` scope never falls back to the screen: that would be exactly the
 * accidental desktop-wide movement the mode exists to prevent.
 */
export function roamAreasFor(scope: 'desktop' | 'window', info: DesktopInfoLike | null | undefined, fallback: Rect | null): Rect[] {
  if (scope === 'window') {
    const host = info?.host

    return host && !host.minimized && host.visible ? [host.bounds] : []
  }

  const areas = (info?.displays ?? []).map(d => d.workArea)

  if (areas.length) {
    return areas
  }

  return fallback ? [fallback] : []
}


export function clampToBounds(point: RoamPoint, bounds: PetBounds): RoamPoint {
  return { x: clamp(point.x, bounds.minX, bounds.maxX), y: clamp(point.y, bounds.minY, bounds.maxY) }
}

export function isWithin(point: RoamPoint, bounds: PetBounds, slack = 1): boolean {
  return (
    point.x >= bounds.minX - slack &&
    point.x <= bounds.maxX + slack &&
    point.y >= bounds.minY - slack &&
    point.y <= bounds.maxY + slack
  )
}

/**
 * Index of the area the pet is on: the one containing the sprite's centre, else
 * the closest by centre distance (a dragged/stale position never has no home).
 * -1 only for an empty list.
 */
export function areaIndexFor(areas: Rect[], point: RoamPoint, petW: number, petH: number): number {
  const cx = point.x + petW / 2
  const cy = point.y + petH / 2
  let best = -1
  let bestDist = Infinity

  areas.forEach((a, i) => {
    const dx = cx < a.x ? a.x - cx : cx > a.x + a.width ? cx - (a.x + a.width) : 0
    const dy = cy < a.y ? a.y - cy : cy > a.y + a.height ? cy - (a.y + a.height) : 0
    const dist = Math.hypot(dx, dy)

    if (dist < bestDist) {
      best = i
      bestDist = dist
    }
  })

  return best
}

interface Neighbour {
  /** Walk to this point on the current area's edge… */
  edge: RoamPoint
  /** …then leap to this point inside the neighbour. */
  landing: RoamPoint
}

/** Every area that touches `areas[cur]` along a side wide enough for the pet. */
export function neighboursOf(areas: Rect[], cur: number, petW: number, petH: number, rng: Rng): Neighbour[] {
  const a = areas[cur]
  const ba = petBoundsIn(a, petW, petH)
  const out: Neighbour[] = []

  areas.forEach((b, i) => {
    if (i === cur) {
      return
    }

    const bb = petBoundsIn(b, petW, petH)
    const loY = Math.max(ba.minY, bb.minY)
    const hiY = Math.min(ba.maxY, bb.maxY)
    const loX = Math.max(ba.minX, bb.minX)
    const hiX = Math.min(ba.maxX, bb.maxX)
    const pickY = () => loY + rng() * Math.max(0, hiY - loY)
    const pickX = () => loX + rng() * Math.max(0, hiX - loX)

    if (loY <= hiY && Math.abs(a.x + a.width - b.x) <= SEAM_TOLERANCE) {
      const y = pickY()

      out.push({ edge: { x: ba.maxX, y }, landing: { x: bb.minX, y } })
    } else if (loY <= hiY && Math.abs(b.x + b.width - a.x) <= SEAM_TOLERANCE) {
      const y = pickY()

      out.push({ edge: { x: ba.minX, y }, landing: { x: bb.maxX, y } })
    } else if (loX <= hiX && Math.abs(a.y + a.height - b.y) <= SEAM_TOLERANCE) {
      const x = pickX()

      out.push({ edge: { x, y: ba.maxY }, landing: { x, y: bb.minY } })
    } else if (loX <= hiX && Math.abs(b.y + b.height - a.y) <= SEAM_TOLERANCE) {
      const x = pickX()

      out.push({ edge: { x, y: ba.minY }, landing: { x, y: bb.maxY } })
    }
  })

  return out
}

/**
 * Plan a stroll. Returns the legs to travel, or `[]` when there is nowhere to go.
 *
 *  1. Outside every wanderable range (dragged out of the host window, a monitor
 *     unplugged, the window moved): walk straight back to the nearest valid spot.
 *  2. Sometimes (desktop with several monitors): walk to a shared edge, then leap
 *     onto the neighbouring monitor. Monitor seams are leaps because the overlay
 *     window is always kept wholly on one display (`resolvePetOverlayBounds`).
 *  3. Otherwise a regular stroll along the current area via `pickStrollTarget`.
 */
export function planStroll(
  areas: Rect[],
  from: RoamPoint,
  petW: number,
  petH: number,
  { allowCross, rng = Math.random }: { allowCross: boolean; rng?: Rng }
): RoamLeg[] {
  const cur = areaIndexFor(areas, from, petW, petH)

  if (cur < 0) {
    return []
  }

  const bounds = petBoundsIn(areas[cur], petW, petH)

  if (!isWithin(from, bounds)) {
    return [{ kind: 'walk', ...clampToBounds(from, bounds) }]
  }

  if (allowCross && areas.length > 1 && rng() < CROSS_CHANCE) {
    const options = neighboursOf(areas, cur, petW, petH, rng)

    if (options.length) {
      const pick = options[Math.floor(rng() * options.length)]

      return [
        { kind: 'walk', ...pick.edge },
        { kind: 'leap', ...pick.landing }
      ]
    }
  }

  const x = clamp(pickStrollTarget({ left: bounds.minX, right: bounds.maxX, y: from.y }, from.x, rng), bounds.minX, bounds.maxX)

  return Math.abs(x - from.x) < 16 ? [] : [{ kind: 'walk', x, y: from.y }]
}

/** Playful hop inside the current area, biased to the roomier side and gently toward the floor. */
export function planHop(areas: Rect[], from: RoamPoint, petW: number, petH: number, rng: Rng = Math.random): RoamPoint | null {
  const cur = areaIndexFor(areas, from, petW, petH)

  if (cur < 0) {
    return null
  }

  const b = petBoundsIn(areas[cur], petW, petH)

  if (!isWithin(from, b)) {
    return clampToBounds(from, b)
  }

  const roomLeft = from.x - b.minX
  const roomRight = b.maxX - from.x
  const goRight = rng() < 0.8 === roomRight >= roomLeft
  const dist = 70 + rng() * 110
  const x = clamp(from.x + (goRight ? 1 : -1) * dist, b.minX, b.maxX)
  const y = from.y < b.maxY - 24 && rng() < 0.5 ? Math.min(b.maxY, from.y + 60 + rng() * 100) : from.y

  return { x, y: clamp(y, b.minY, b.maxY) }
}
