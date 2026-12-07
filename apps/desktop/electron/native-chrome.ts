/**
 * Cross-platform native window chrome geometry (HADESK-303).
 *
 * macOS traffic lights and Windows/Linux native caption buttons stay fixed in physical
 * window DIPs while Chromium page zoom scales CSS pixels. Main converts physical DIP
 * anchors to CSS px once (`Math.ceil(physical / zoomFactor)`), and the renderer only
 * consumes these CSS px guards via root CSS variables (`--window-native-start`,
 * `--window-native-top`, `--window-controls-right`).
 */

export const MAC_LIGHTS_WIDTH = 58
export const MAC_LIGHTS_HEIGHT = 14
/** Minimum physical breathing room between native OS controls and renderer chrome. */
export const NATIVE_CHROME_GAP = 8
export const NATIVE_OVERLAY_FALLBACK_WIDTH = 144

export type NativeChromePlatform = 'linux' | 'mac' | 'windows' | 'wslg'

export interface NativeChromeGeometry {
  /** Leading horizontal inset in CSS px (macOS traffic lights). */
  start: number
  /** Top vertical clearance in CSS px (traffic lights or caption overlay band). */
  top: number
  /** Trailing horizontal inset in CSS px (Windows/Linux/WSLg caption buttons). */
  end: number
}

export interface NativeChromeInput {
  platform: NativeChromePlatform
  fullscreen?: boolean
  buttonPosition?: { x: number; y: number } | null
  /** Renderer titlebar band height in CSS px (34 classic, 60 portal). */
  titlebarHeight: number
  /** Active Chromium webContents zoom factor (1.0 = 100%). */
  zoomFactor?: number
  /** Fallback caption button cluster width in DIPs when WCO live rect is unavailable. */
  overlayFallbackWidth?: number
}

export function nativeChromeGeometry({
  buttonPosition = null,
  fullscreen = false,
  overlayFallbackWidth = NATIVE_OVERLAY_FALLBACK_WIDTH,
  platform,
  titlebarHeight,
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

  // WSLg paints custom window controls inside the renderer DOM in CSS px, so they scale with zoom.
  if (platform === 'wslg') {
    return {
      end: Math.max(0, Math.ceil(overlayFallbackWidth)),
      start: 0,
      top: Math.max(0, Math.ceil(titlebarHeight))
    }
  }

  // Windows & native Linux caption buttons stay fixed in physical DIPs while page CSS scales by z
  // (with Electron clamping titleBarOverlay height to >= 30 physical DIPs at low zoom).
  return {
    end: Math.ceil(overlayFallbackWidth / z),
    start: 0,
    top: Math.max(0, Math.ceil(titlebarHeight), Math.ceil(30 / z))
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
  titlebarHeight: number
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
  titlebarHeight,
  zoomFactor
}: BuildWindowStateInput) {
  const nativeChrome = nativeChromeGeometry({
    buttonPosition,
    fullscreen: isFullscreen,
    overlayFallbackWidth,
    platform: isMac ? 'mac' : isWindows ? 'windows' : isWsl ? 'wslg' : 'linux',
    titlebarHeight,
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
