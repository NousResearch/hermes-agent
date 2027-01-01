/**
 * Pure geometry helpers for the popped-out pet overlay — deciding where its
 * window may open and where it must be re-homed when the display topology
 * changes. Side-effect-free so the on-screen validation is unit-testable
 * without booting Electron; main.ts owns the live `screen` displays, the
 * anchor window, and the overlay window itself.
 *
 * The bug this exists for: the renderer remembers the overlay's absolute
 * screen position (localStorage hermes.desktop.pet-overlay-bounds.v1) and
 * reuses it verbatim on the next pop-out / app restart. If that spot was on an
 * external monitor that has since been unplugged, the overlay is created
 * off-screen — and because it is a transparent, frameless, non-activating
 * always-on-top panel hidden from Mission Control, an off-screen overlay is
 * completely unfindable: the pet "vanishes." A window that only *mostly* left
 * the screen is just as lost, so the overlay is kept wholly inside a work area
 * rather than trusting a sliver of overlap (#85092).
 */

import { matchingWorkArea } from './window-state'

// Below this, a pet window is too small to be useful — mirrors the floor
// enforced in main.ts's spawnPetOverlayWindow.
const MIN_SIZE = 80

const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi))

/**
 * Whether the overlay may start click-through. `setIgnoreMouseEvents(true, { forward: true })`
 * only forwards pointer moves on macOS/Windows; on Linux an ignoring overlay never hears the
 * cursor re-enter the sprite, so it stays a solid window (the X11 HUD makes the same call).
 */
export const petOverlayClickThrough = (platform = process.platform) => platform !== 'linux'

/**
 * Whether the overlay window's 'closed' handler should tell the main renderer
 * to pop the pet back in (#55920).
 *
 * The overlay going away on its own (⌘W, a display teardown) must echo back so
 * the pet doesn't stay hidden. But when the app itself is quitting — the
 * before-quit teardown closes the overlay, and on Windows/Linux so does the
 * primary window's 'closed' handler — that echo is a bug: it runs popInPet(),
 * which persists `$petOverlayActive=false`, so restorePetOverlay() on the next
 * boot skips restoration and the pet silently reverts to in-window. The quit
 * path must leave the persisted popped-out flag alone.
 */
export function shouldPopInOnOverlayClosed({
  appQuitting,
  mainWindowAlive
}: {
  appQuitting: boolean
  mainWindowAlive: boolean
}): boolean {
  return !appQuitting && mainWindowAlive
}

/**
 * Keep the WHOLE rect inside `workArea`: size is capped to the work area, then
 * the origin is clamped so no edge crosses it.
 */
export function clampRectToWorkArea(rect, workArea) {
  const width = clamp(Math.round(rect.width), MIN_SIZE, Math.round(workArea.width))
  const height = clamp(Math.round(rect.height), MIN_SIZE, Math.round(workArea.height))

  return {
    x: clamp(Math.round(rect.x), workArea.x, workArea.x + workArea.width - width),
    y: clamp(Math.round(rect.y), workArea.y, workArea.y + workArea.height - height),
    width,
    height
  }
}

/**
 * Resolve where the pet-overlay window may sit. A `requested` screen rect that
 * overlaps any connected display is clamped wholly into the work area it
 * overlaps most (the display Electron's `screen.getDisplayMatching` picks).
 *
 * A rect on no display at all (saved on a since-unplugged monitor) is
 * re-centered on the display holding `anchor` (the main window's content
 * bounds — where the user actually is), falling back to the primary display
 * when the anchor is missing.
 *
 * Returns null for missing/garbage input (main falls back to its defaults);
 * returns `requested` unchanged when there is nothing to validate against.
 */
export function resolvePetOverlayBounds(requested, displays, anchor) {
  if (!requested) {
    return null
  }

  const { x, y, width, height } = requested

  if (![x, y, width, height].every(Number.isFinite)) {
    return null
  }

  const list = Array.isArray(displays) ? displays : []

  if (!list.length) {
    return requested
  }

  // When the renderer supplies `petRect` (the pet sprite's local rect inside the
  // transparent overlay window), clamp ONLY the pet sprite to the target display's
  // workArea — NOT the invisible transparent bubble margins around it. This removes
  // invisible walls at screen corners/edges and lets the pet cross monitor seams
  // freely while still preventing the pet from vanishing off-screen (#85092).
  const pr = requested.petRect
  const hasPetRect =
    pr &&
    [pr.x, pr.y, pr.width, pr.height].every(Number.isFinite) &&
    pr.width > 0 &&
    pr.height > 0

  if (hasPetRect) {
    const petScreen = {
      x: x + pr.x,
      y: y + pr.y,
      width: pr.width,
      height: pr.height
    }
    // Prefer a display whose workArea overlaps the pet; if the user dragged the
    // cursor into a taskbar/menu-bar strip (inside `bounds` but just outside
    // `workArea`), still match that display so the pet slides along the border
    // right above the taskbar instead of re-centering.
    const overlappingPet =
      matchingWorkArea(petScreen, list, 1) ??
      list.find(d => {
        const b = d?.bounds

        if (!b || !d?.workArea) {
          return false
        }

        return (
          petScreen.x + petScreen.width > b.x &&
          petScreen.x < b.x + b.width &&
          petScreen.y + petScreen.height > b.y &&
          petScreen.y < b.y + b.height
        )
      })?.workArea ??
      null

    if (overlappingPet) {
      const clampedPetX = clamp(
        Math.round(petScreen.x),
        overlappingPet.x,
        overlappingPet.x + overlappingPet.width - Math.round(pr.width)
      )
      const clampedPetY = clamp(
        Math.round(petScreen.y),
        overlappingPet.y,
        overlappingPet.y + overlappingPet.height - Math.round(pr.height)
      )

      return {
        x: Math.round(clampedPetX - pr.x),
        y: Math.round(clampedPetY - pr.y),
        width: Math.max(MIN_SIZE, Math.round(width)),
        height: Math.max(MIN_SIZE, Math.round(height))
      }
    }
  }

  const overlapping = matchingWorkArea({ x, y, width, height }, list, 1)

  if (overlapping) {
    return clampRectToWorkArea(requested, overlapping)
  }

  const area = workAreaForAnchor(list, anchor)

  if (!area) {
    return requested
  }

  const { width: w, height: h } = clampRectToWorkArea(requested, area)

  return {
    x: Math.round(area.x + (area.width - w) / 2),
    y: Math.round(area.y + (area.height - h) / 2),
    width: w,
    height: h
  }
}

const finiteRect = r =>
  Boolean(r) && [r.x, r.y, r.width, r.height].every(Number.isFinite) && r.width > 0 && r.height > 0

const toRect = r => ({ x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) })

/**
 * What the popped-out pet's roam loop needs to know about the desktop, in
 * absolute screen DIPs: every connected display's usable work area (taskbar and
 * menu bar excluded) and the Hermes window's content rect + whether it is
 * actually on screen. The overlay renderer only sees `window.screen` (its own
 * monitor), so multi-monitor roaming and window-only roaming both ask main.
 *
 * `host` is null when the main window is gone; `minimized`/`visible` let
 * window-only roaming pause while Hermes is minimized or hidden and resume on
 * restore. Pure so it is unit-testable without Electron.
 */
export function describePetDesktop(displays, host) {
  const list = (Array.isArray(displays) ? displays : [])
    .filter(d => finiteRect(d?.workArea))
    .map(d => ({ id: d.id, workArea: toRect(d.workArea) }))

  const hostInfo =
    host && finiteRect(host.bounds)
      ? { bounds: toRect(host.bounds), minimized: Boolean(host.minimized), visible: host.visible !== false }
      : null

  return { displays: list, host: hostInfo }
}

// The work area of the display whose bounds contain the anchor's center (the
// display the main window sits on), or the first display when the anchor is
// missing/unknown. Null when there are no usable displays at all.
function workAreaForAnchor(displays, anchor) {
  if (
    anchor &&
    Number.isFinite(anchor.x) &&
    Number.isFinite(anchor.y) &&
    Number.isFinite(anchor.width) &&
    Number.isFinite(anchor.height)
  ) {
    const cx = anchor.x + anchor.width / 2
    const cy = anchor.y + anchor.height / 2

    const containing = displays.find(({ workArea: a }) => {
      if (!a) {
        return false
      }

      return cx >= a.x && cx < a.x + a.width && cy >= a.y && cy < a.y + a.height
    })

    if (containing?.workArea) {
      return containing.workArea
    }
  }

  return displays.find(({ workArea: a }) => a)?.workArea ?? null
}
