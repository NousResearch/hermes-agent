/**
 * Where the in-window pet is allowed to live. Kept apart from the component so
 * the clamp (viewport edges + the window's native drag chrome) is pure and
 * testable, and so a position persisted by an older build can be rescued on
 * load instead of rendering the pet behind the titlebar.
 */

import { layoutViewport } from '@/lib/browser-zoom'
import { storedString } from '@/lib/storage'

// v2: positions are now top/left anchored (v1 stored bottom-anchored values,
// which dragged inverted). Bumping the key discards stale v1 coordinates.
export const PET_POSITION_KEY = 'hermes.desktop.pet-position.v2'

// Stand-in pet size for the pre-load clamp (real size flows in with `info`).
export const NOMINAL_PET_PX = 96

// Sprites carry a few px of transparent padding below the feet; resting sinks
// the pet by this much so the visible feet meet the surface instead of hovering.
// The resting position therefore hangs this far past a surface flush with the
// window bottom, and the clamp must allow it (#167865 review).
export const PET_FEET_DROP_PX = 4

export interface PetPoint {
  x: number
  y: number
}

export interface PetViewportSize {
  width: number
  height: number
}

/**
 * The pet's viewport in the same coordinate space as its `position: fixed`
 * `left`/`top`: layout CSS pixels. Under the Webapp's CSS zoom `window.innerWidth`
 * reports screen pixels, so the raw viewport must be divided by the active scale
 * or the bottom-right clamp lands off the visible page (#165956).
 */
export function petViewport(): PetViewportSize {
  const { height, width } = layoutViewport()

  return { height: height || 600, width: width || 800 }
}

/**
 * Clamp a pet's top-left so the whole visible sprite stays on-screen and below
 * the native drag chrome. The transparent foot padding may sit
 * `PET_FEET_DROP_PX` past the bottom edge, so a pet resting on the window floor
 * (`groundTop`) is not clamped above its resting line and pushed into a fall
 * loop. `top` wins over `height - petH` in a window too short to hold both, so
 * the pet is always reachable rather than parked under the band.
 */
export function clampPetPoint(
  x: number,
  y: number,
  petW: number,
  petH: number,
  top: number,
  viewport: PetViewportSize = petViewport()
): PetPoint {
  return {
    x: Math.min(Math.max(0, x), Math.max(0, viewport.width - petW)),
    y: Math.min(Math.max(top, y), Math.max(top, viewport.height - petH + PET_FEET_DROP_PX))
  }
}

/**
 * The pet's persisted position, clamped into today's safe bounds. A position
 * saved before the chrome inset existed (e.g. `y: 0`, parked on the titlebar)
 * comes back below it, so the pet is grabbable again on the next click.
 */
export function loadPetPosition(top: number): PetPoint {
  const viewport = petViewport()

  try {
    const raw = storedString(PET_POSITION_KEY)

    if (raw) {
      const parsed = JSON.parse(raw) as Partial<PetPoint>

      if (typeof parsed.x === 'number' && typeof parsed.y === 'number') {
        return clampPetPoint(parsed.x, parsed.y, NOMINAL_PET_PX, NOMINAL_PET_PX, top, viewport)
      }
    }
  } catch {
    // fall through to default
  }

  // Default: lower-left corner (top/left anchored).
  return clampPetPoint(24, viewport.height - 220, NOMINAL_PET_PX, NOMINAL_PET_PX, top, viewport)
}
