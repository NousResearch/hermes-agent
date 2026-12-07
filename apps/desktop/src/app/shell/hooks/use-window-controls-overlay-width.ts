import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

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

/** Px the caption cluster holds at the window's right edge: the live native-WCO measurement when a
 *  host exposes one, else the main process's static reservation, else 0 (macOS lights sit at the
 *  start; the web app has no titlebar). For surfaces outside the shell wrapper publishing these
 *  vars. */
export function useNativeWindowControlsWidth(): number {
  const measured = useWindowControlsOverlayWidth()
  const reserved = useStore($connection)?.nativeOverlayWidth

  return measured ?? reserved ?? 0
}
