/**
 * Where the in-window pet is allowed to live. Kept apart from the component so
 * the clamp (viewport edges + the window's native drag chrome) is pure and
 * testable, and so a position persisted by an older build can be rescued on
 * load instead of rendering the pet behind the titlebar.
 */

import { storedString } from '@/lib/storage'

// v2: positions are now top/left anchored (v1 stored bottom-anchored values,
// which dragged inverted). Bumping the key discards stale v1 coordinates.
export const PET_POSITION_KEY = 'hermes.desktop.pet-position.v2'

// Stand-in pet size for the pre-load clamp (real size flows in with `info`).
export const NOMINAL_PET_PX = 96

export interface PetPoint {
  x: number
  y: number
}

export interface PetViewportSize {
  width: number
  height: number
}

/**
 * Clamp a pet's top-left so the whole sprite stays on-screen and below the
 * native drag chrome. `top` wins over `height - petH` in a window too short to
 * hold both, so the pet is always reachable rather than parked under the band.
 */
export function clampPetPoint(
  x: number,
  y: number,
  petW: number,
  petH: number,
  top: number,
  viewport: PetViewportSize = { height: window.innerHeight || 600, width: window.innerWidth || 800 }
): PetPoint {
  return {
    x: Math.min(Math.max(0, x), Math.max(0, viewport.width - petW)),
    y: Math.min(Math.max(top, y), Math.max(top, viewport.height - petH))
  }
}

/**
 * The pet's persisted position, clamped into today's safe bounds. A position
 * saved before the chrome inset existed (e.g. `y: 0`, parked on the titlebar)
 * comes back below it, so the pet is grabbable again on the next click.
 */
export function loadPetPosition(top: number): PetPoint {
  const viewport = { height: window.innerHeight || 600, width: window.innerWidth || 800 }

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
