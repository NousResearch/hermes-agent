import type { BrowserWindow } from 'electron'

/** Trailing reservation in CSS px: the 138px self-drawn cluster (`WindowControls`) plus the
 *  portal card's 6px inset it sits inside. */
export const OVERLAY_FALLBACK_WIDTH = 144

export function isHexColor(value: unknown): value is string {
  return typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value)
}

interface TitleBarOverlayOptionsInput {
  platform?: 'linux' | 'mac' | 'windows' | 'wslg'
  darwinMajor?: number
  titlebarHeight?: number
}

/**
 * Static reservation (px) for the right-side caption cluster. Only a FALLBACK —
 * once laid out the renderer reads the exact width from
 * navigator.windowControlsOverlay when a host exposes it and otherwise uses this
 * value. Windows, Linux and WSLg all paint the same DOM cluster, so they reserve
 * its CSS width; macOS seats traffic lights at the start and reserves nothing.
 *
 * @param {{ isMac?: boolean }} opts
 */
export function nativeOverlayWidth({ isWindows = false, isWsl = false, isMac = false } = {}) {
  if (isMac) {
    return 0
  }

  return OVERLAY_FALLBACK_WIDTH
}

export type TitleBarOverlayOptions = false | { height: number }

/**
 * Electron's Window Controls Overlay options for every desktop host. Only macOS
 * uses the API at all (to reserve the traffic-light band's height). Windows,
 * Linux and WSLg return false: their windows carry no native caption buttons and
 * the renderer draws the cluster itself, in CSS px that scale with page zoom.
 */
export function titleBarOverlayOptions({
  platform = 'linux',
  darwinMajor = 0,
  titlebarHeight = 0
}: TitleBarOverlayOptionsInput = {}) {
  if (platform !== 'mac') {
    return false
  }

  return { height: macTitleBarOverlayHeight({ darwinMajor, titlebarHeight }) }
}

/** Apply refreshed options, tolerating platforms/builds without native overlays. */
export function applyTitleBarOverlay(
  win: BrowserWindow | null | undefined,
  options: TitleBarOverlayOptions | null | undefined
) {
  if (!options || typeof options !== 'object') {
    return
  }

  try {
    win?.setTitleBarOverlay?.(options)
  } catch {
    // Overlay not supported on this platform/build — leave the frameless
    // titlebar as-is.
  }
}

// macOS Tahoe ships as Darwin 25 (Sequoia is 24); the Darwin number is truthful,
// unlike the product version which macOS reports as 16 or 26 depending on the
// build SDK.
export const MACOS_TAHOE_DARWIN_MAJOR = 25

/**
 * Height (px) to pass to `titleBarOverlay` on macOS. Tahoe (Darwin 25+)
 * miscalculates the native traffic-light position when the overlay carries a
 * nonzero height (electron#49183), shoving the lights into the left titlebar
 * tools. Return 0 there so `setWindowButtonPosition` lands them at the configured
 * inset; the renderer paints its own drag strips, so nothing is lost. Pre-Tahoe
 * keeps the full titlebar height, byte-identical.
 *
 * @param {{ darwinMajor?: number, titlebarHeight?: number }} opts
 */
export function macTitleBarOverlayHeight({ darwinMajor = 0, titlebarHeight = 0 } = {}) {
  return darwinMajor >= MACOS_TAHOE_DARWIN_MAJOR ? 0 : titlebarHeight
}
