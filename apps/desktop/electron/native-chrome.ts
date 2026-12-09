/**
 * Cross-platform native window chrome geometry (HADESK-303).
 *
 * macOS traffic lights stay fixed in physical window DIPs while Chromium page zoom scales CSS pixels.
 * Main converts physical DIP anchors to CSS px once (`Math.ceil(physical / zoomFactor)`), and the
 * renderer consumes these CSS px guards via root CSS variables (`--window-native-start`,
 * `--window-native-top`, `--window-controls-right`).
 *
 * Windows, Linux and WSLg paint their 138px caption cluster (3 × 46px) inside the renderer DOM,
 * so its geometry is already CSS px and scales with zoom like every other surface. The trailing
 * reservation adds the portal card's 6px inset (144px total).
 */

import { OVERLAY_FALLBACK_WIDTH } from './titlebar-overlay-width'

export const MAC_LIGHTS_WIDTH = 58
export const MAC_LIGHTS_HEIGHT = 14
/** Minimum physical breathing room between native OS controls and renderer chrome. */
export const NATIVE_CHROME_GAP = 8
/** Self-drawn caption cluster height in CSS px. */
export const WINDOW_CONTROLS_HEIGHT = 34

export type NativeChromePlatform = 'linux' | 'mac' | 'windows' | 'wslg'

export interface NativeChromeGeometry {
  /** Leading horizontal inset in CSS px (macOS traffic lights). */
  start: number
  /** Top vertical clearance in CSS px (traffic lights or caption cluster band). */
  top: number
  /** Trailing horizontal inset in CSS px (Windows/Linux/WSLg caption buttons). */
  end: number
}

export interface NativeChromeInput {
  platform: NativeChromePlatform
  fullscreen?: boolean
  buttonPosition?: { x: number; y: number } | null
  /** Active Chromium webContents zoom factor (1.0 = 100%). */
  zoomFactor?: number
  /** Trailing caption reservation in CSS px when the live WCO rect is unavailable. */
  overlayFallbackWidth?: number
}

export function nativeChromeGeometry({
  buttonPosition = null,
  fullscreen = false,
  overlayFallbackWidth = OVERLAY_FALLBACK_WIDTH,
  platform,
  zoomFactor = 1
}: NativeChromeInput): NativeChromeGeometry {
  if (fullscreen) {
    return { end: 0, start: 0, top: 0 }
  }

  const z = Number.isFinite(zoomFactor) && zoomFactor > 0 ? zoomFactor : 1

  if (platform === 'mac') {
    if (!buttonPosition) {
      return { end: 0, start: 0, top: 0 }
    }

    return {
      end: 0,
      start: Math.ceil((buttonPosition.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP) / z),
      top: Math.ceil((buttonPosition.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP) / z)
    }
  }

  // Windows/Linux/WSLg: the renderer draws the cluster in CSS px, so zoom needs no conversion.
  return {
    end: Math.max(0, Math.ceil(overlayFallbackWidth)),
    start: 0,
    top: WINDOW_CONTROLS_HEIGHT
  }
}

export interface BuildWindowStateInput {
  isMac: boolean
  isWindows: boolean
  isWsl: boolean
  darwinMajor: number
  isFullscreen: boolean
  isMinimized: boolean
  isVisible: boolean
  buttonPosition: { x: number; y: number } | null
  overlayFallbackWidth: number
  zoomFactor: number
  controls: Record<string, unknown>
}

export function buildNativeWindowState({
  buttonPosition,
  controls,
  darwinMajor,
  isFullscreen,
  isMac,
  isMinimized,
  isVisible,
  isWindows,
  isWsl,
  overlayFallbackWidth,
  zoomFactor
}: BuildWindowStateInput) {
  const nativeChrome = nativeChromeGeometry({
    buttonPosition,
    fullscreen: isFullscreen,
    overlayFallbackWidth,
    platform: isMac ? 'mac' : isWindows ? 'windows' : isWsl ? 'wslg' : 'linux',
    zoomFactor
  })

  return {
    isFullscreen,
    isMinimized,
    isVisible,
    nativeChrome,
    nativeOverlayWidth: nativeChrome.end,
    windowButtonPosition: buttonPosition,
    darwinMajor: isMac ? darwinMajor : 0,
    ...controls
  }
}
