import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { WINDOW_CONTROLS_RESERVE_CSS } from '@/app/shell/titlebar'
import { $connection } from '@/store/session'

// Measure the EXACT width of Electron's native Window Controls Overlay
// (min/max/close) when a host exposes one, instead of a hardcoded reservation.
//
// Chromium exposes `navigator.windowControlsOverlay` only while its native
// overlay is active. Its getTitlebarAreaRect() returns the draggable title-bar
// rect that EXCLUDES the controls, so the controls' width on the right is
// `innerWidth - rect.right`. Precise and self-correcting across DPI / host
// themes / window states.
//
// Windows, Linux and WSLg now draw their cluster in the renderer and expose no
// native overlay, so this returns null there; callers fall back to the static
// 138px reservation from the main process. macOS returns null too (traffic
// lights sit at the start).

interface WindowControlsOverlayLike {
  visible: boolean
  getTitlebarAreaRect: () => DOMRect
  addEventListener: (type: 'geometrychange', cb: () => void) => void
  removeEventListener: (type: 'geometrychange', cb: () => void) => void
}

const overlay = () =>
  (navigator as Navigator & { windowControlsOverlay?: WindowControlsOverlayLike }).windowControlsOverlay ?? null

function measure(wco: WindowControlsOverlayLike | null): number | null {
  const rect = wco?.visible ? wco.getTitlebarAreaRect() : null

  // No overlay, or it isn't laid out yet.
  if (!rect?.width) {
    return null
  }

  const width = Math.round(window.innerWidth - rect.right)

  return width > 0 ? width : null
}

/**
 * Live width (px) of the right-side native window-controls overlay, or null when
 * the platform/build exposes no overlay (caller should use the static fallback).
 */
export function useWindowControlsOverlayWidth(): number | null {
  const [width, setWidth] = useState<number | null>(() => measure(overlay()))

  useEffect(() => {
    const wco = overlay()

    if (!wco) {
      return
    }

    const update = () => setWidth(measure(wco))

    // Re-measure on overlay geometry changes (maximize/restore, DPI) and on
    // window resize (innerWidth feeds the calc).
    wco.addEventListener('geometrychange', update)
    window.addEventListener('resize', update)
    update()

    return () => {
      wco.removeEventListener('geometrychange', update)
      window.removeEventListener('resize', update)
    }
  }, [])

  return width
}

/**
 * The caption reservation as a CSS length. A renderer-drawn cluster is rem-sized, so its footprint
 * must be rem too — a numeric px value would stop matching the buttons under root-font scaling.
 * A measured native overlay (macOS/legacy WCO hosts) is physical and stays in CSS px.
 */
export function useNativeWindowControlsReserve(): string {
  const measured = useWindowControlsOverlayWidth()
  const connection = useStore($connection)

  if (measured != null) {
    return `${measured}px`
  }

  const custom =
    connection?.customWindowControls ?? window.hermesDesktop?.windowControls?.custom ?? false

  if (custom && !connection?.isFullscreen) {
    return WINDOW_CONTROLS_RESERVE_CSS
  }

  return `${connection?.nativeOverlayWidth ?? 0}px`
}
