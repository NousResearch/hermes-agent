import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import {
  portalBandLeadingInset,
  titlebarBandHeight,
  WINDOW_CONTROLS_RESERVE_CSS,
  WINDOW_CONTROLS_TOP_CSS,
  windowControlsBottom,
  windowTopDragInset
} from '@/app/shell/titlebar'
import type { HermesConnection } from '@/global'
import { useMediaQuery } from '@/hooks/use-media-query'
import { hostHas } from '@/lib/host-capabilities'
import { $touchPointer, TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'
import { $windowControlsRect, type WindowControlsRect } from '@/store/native-chrome'
import { $connection } from '@/store/session'
import { $portalShell, usePortalShell } from '@/store/shell-variant'

/** Browser touch chrome needs a 44px band, not Electron's compact 34px band. */
export function useTouchTitlebar(): boolean {
  const touch = useMediaQuery(TOUCH_POINTER_QUERY)

  return hostHas('touchSizedControls') && touch
}

/** This window's titlebar band (see titlebarBandHeight): touch sizing in classic, and the workspace
 *  frame's inset in the redesign, which has no band of its own. */
export function useTitlebarHeight(): number {
  const portal = usePortalShell()
  const touch = useTouchTitlebar()

  return titlebarBandHeight({ portal, touch })
}

/** The band body-portalled and event-time readers place against. Classic's readers (find bar, toast
 *  stack, floating HUDs, companions, floating panes) have always used its compact band, touch or not, as on
 *  main; only the redesign's band follows touch sizing (`$touchPointer` is already browser-host only,
 *  the same host `touchSizedControls` names). The redesign's answer is the workspace frame's inset,
 *  which every body-portalled surface sits on. */
export const $titlebarBandHeight = computed([$portalShell, $touchPointer], (portal, touch) =>
  titlebarBandHeight({ portal, touch: portal && touch })
)

/** The band outside React (geometry read at event time). */
export function titlebarHeightNow(): number {
  return $titlebarBandHeight.get()
}

/** The deepest window-top chrome the OS drags (band + overlay overhang in classic; the redesign's
 *  rail-top strip). Surfaces that must take pointer input clamp below it (see windowTopDragInset). */
export function useWindowTopDragInset(): number {
  const portal = usePortalShell()
  const touch = useTouchTitlebar()

  return windowTopDragInset({ portal, touch })
}

/** Where the redesigned band's leading cluster starts (portalBandLeadingInset), from the live
 *  window chrome facts: the titlebar clusters and every page's Back read it. */
export const $portalBandStart = computed([$connection, $widthClass, $portalShell], (connection, width, portal) =>
  portalBandLeadingInset(
    connection?.windowButtonPosition,
    Boolean(connection?.isFullscreen),
    undefined,
    portal && width === 'compact'
  )
)

/** Whether this window draws its own caption cluster (Windows/Linux/WSLg, not fullscreen). */
function drawsCustomWindowControls(connection: HermesConnection | null): boolean {
  const controlsEnd = connection?.nativeChrome?.end ?? connection?.nativeOverlayWidth ?? 0

  return (
    !connection?.isFullscreen &&
    controlsEnd > 0 &&
    (connection?.customWindowControls ?? window.hermesDesktop?.windowControls?.custom ?? false)
  )
}

/** Where the redesign's window controls sit (see WindowControlsRect), for floating menus to clear.
 *  Only the redesign clears them: classic keeps main's plain 8px menu edge. */
const $controlsRect = computed([$connection, $portalShell], (connection, portal): WindowControlsRect | null => {
  const chrome = connection?.nativeChrome
  const customControls = drawsCustomWindowControls(connection)
  const bottom = windowControlsBottom({ customControls, nativeTop: chrome?.top ?? 0 })

  if (!portal || bottom <= 0) {
    return null
  }

  // The self-drawn cluster owns the trailing corner only; native controls report both sides.
  return {
    bottom,
    end: chrome?.end ?? connection?.nativeOverlayWidth ?? 0,
    start: customControls ? 0 : (chrome?.start ?? 0)
  }
})

/** Publishes the band on <html> as `--titlebar-band-height` and the redesign's leading cluster start
 *  as `--portal-band-start`. The shell scopes `--titlebar-height` (zero inside content, the band on its
 *  own chrome), so body-portalled surfaces — find bar, toast stack, palette HUDs, page toolbars — read these root
 *  values instead of guessing a classic fallback. Called at boot beside `installShellAttribute`, so
 *  they follow runtime shell flips and fullscreen changes. */
export function installTitlebarBandProperty(root: HTMLElement = document.documentElement): () => void {
  const stopHeight = $titlebarBandHeight.subscribe(height =>
    root.style.setProperty('--titlebar-band-height', `${height}px`)
  )

  const stopStart = $portalBandStart.subscribe(start => root.style.setProperty('--portal-band-start', `${start}px`))

  const stopChrome = $connection.subscribe(connection => {
    const chrome = connection?.nativeChrome
    const controlsEnd = chrome?.end ?? connection?.nativeOverlayWidth ?? 0
    // The renderer-drawn cluster (Windows/Linux/WSLg) is a rem-sized DOM surface, so its
    // reservation must be rem too: a px value would drift from the buttons whenever the root
    // font size (or a host that scales rem) changes. Native caption overlays stay in CSS px.
    const customControls = drawsCustomWindowControls(connection)
    root.style.setProperty('--window-native-start', `${chrome?.start ?? 0}px`)
    root.style.setProperty(
      '--window-native-top',
      customControls ? WINDOW_CONTROLS_TOP_CSS : `${chrome?.top ?? 0}px`
    )
    root.style.setProperty(
      '--window-controls-right',
      customControls ? WINDOW_CONTROLS_RESERVE_CSS : `${controlsEnd}px`
    )

    // Windows/Linux/WSLg paint their caption cluster over the top-right corner; right-side
    // sheets and narrow overlays keep their full height and shift their × / headers below it.
    if (!connection?.isFullscreen && controlsEnd > 0) {
      root.setAttribute('data-window-controls-end', '')
    } else {
      root.removeAttribute('data-window-controls-end')
    }
  })

  // A new object per connection update would re-render every open menu; publish real changes only.
  const stopControls = $controlsRect.subscribe(rect => {
    const prev = $windowControlsRect.get()

    if (prev?.bottom !== rect?.bottom || prev?.start !== rect?.start || prev?.end !== rect?.end) {
      $windowControlsRect.set(rect)
    }
  })

  return () => {
    stopHeight()
    stopStart()
    stopChrome()
    stopControls()
    root.style.removeProperty('--window-native-start')
    $windowControlsRect.set(null)
    root.style.removeProperty('--window-native-top')
    root.style.removeProperty('--window-controls-right')
    root.removeAttribute('data-window-controls-end')
  }
}
