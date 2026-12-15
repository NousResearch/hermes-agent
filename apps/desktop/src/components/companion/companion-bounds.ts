/**
 * Where the in-window companion is allowed to live. Kept apart from the component so
 * the clamp (viewport edges + the window's native drag chrome) is pure and
 * testable, and so a position persisted by an older build can be rescued on
 * load instead of rendering the companion behind the titlebar.
 */

import { storedString } from '@/lib/storage'

// v2: positions are now top/left anchored (v1 stored bottom-anchored values,
// which dragged inverted). Bumping the key discards stale v1 coordinates.
export const COMPANION_POSITION_KEY = 'hermes.desktop.companion-position.v2'

// Stand-in companion size for the pre-load clamp (real size flows in with `info`).
export const NOMINAL_COMPANION_PX = 96

export interface CompanionPoint {
  x: number
  y: number
}

export interface CompanionViewportSize {
  width: number
  height: number
}

/**
 * Clamp a companion's top-left so the whole sprite stays on-screen and below the
 * native drag chrome. `top` wins over `height - companionH` in a window too short to
 * hold both, so the companion is always reachable rather than parked under the band.
 */
export function clampCompanionPoint(
  x: number,
  y: number,
  companionW: number,
  companionH: number,
  top: number,
  viewport: CompanionViewportSize = { height: window.innerHeight || 600, width: window.innerWidth || 800 }
): CompanionPoint {
  return {
    x: Math.min(Math.max(0, x), Math.max(0, viewport.width - companionW)),
    y: Math.min(Math.max(top, y), Math.max(top, viewport.height - companionH))
  }
}

/**
 * The companion's persisted position, clamped into today's safe bounds. A position
 * saved before the chrome inset existed (e.g. `y: 0`, parked on the titlebar)
 * comes back below it, so the companion is grabbable again on the next click.
 */
export function loadCompanionPosition(top: number): CompanionPoint {
  const viewport = { height: window.innerHeight || 600, width: window.innerWidth || 800 }

  try {
    const raw = storedString(COMPANION_POSITION_KEY)

    if (raw) {
      const parsed = JSON.parse(raw) as Partial<CompanionPoint>

      if (typeof parsed.x === 'number' && typeof parsed.y === 'number') {
        return clampCompanionPoint(parsed.x, parsed.y, NOMINAL_COMPANION_PX, NOMINAL_COMPANION_PX, top, viewport)
      }
    }
  } catch {
    // fall through to default
  }

  // Default: lower-left corner (top/left anchored).
  return clampCompanionPoint(24, viewport.height - 220, NOMINAL_COMPANION_PX, NOMINAL_COMPANION_PX, top, viewport)
}
