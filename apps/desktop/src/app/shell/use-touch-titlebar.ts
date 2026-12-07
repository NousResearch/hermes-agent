import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import { portalBandLeadingInset, titlebarBandHeight, windowControlsAtEnd, windowTopDragInset } from '@/app/shell/titlebar'
import { useMediaQuery } from '@/hooks/use-media-query'
import { hostHas } from '@/lib/host-capabilities'
import { $touchPointer, TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'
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
 *  stack, floating HUDs, pets, floating panes) have always used its compact band, touch or not, as on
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

/** Publishes the band on <html> as `--titlebar-band-height`, the redesign's leading cluster start
 *  as `--portal-band-start`, and the native chrome facts as `--window-native-*` /
 *  `--window-controls-right`. `data-window-controls-end` marks hosts whose native min/max/close
 *  buttons hold the window's trailing top corner (Windows/Linux/WSLg): right-side sheets, the
 *  narrow overlays and the workspace frame read it to stay clear of `- □ ×`. macOS (lights at the
 *  leading edge), the browser and fullscreen never carry it, so their layout does not move. The
 *  shell scopes `--titlebar-height` (zero inside content, the band on its own chrome), so
 *  body-portalled surfaces — find bar, toast stack, palette HUDs, page toolbars — read these root
 *  values instead of guessing a classic fallback. Called at boot beside `installShellAttribute`, so
 *  they follow runtime shell flips and fullscreen changes. */
export function installTitlebarBandProperty(root: HTMLElement = document.documentElement): () => void {
  const stopHeight = $titlebarBandHeight.subscribe(height =>
    root.style.setProperty('--titlebar-band-height', `${height}px`)
  )

  const stopStart = $portalBandStart.subscribe(start => root.style.setProperty('--portal-band-start', `${start}px`))

  const stopChrome = $connection.subscribe(connection => {
    const chrome = connection?.nativeChrome
    root.style.setProperty('--window-native-start', `${chrome?.start ?? 0}px`)
    root.style.setProperty('--window-native-top', `${chrome?.top ?? 0}px`)
    root.style.setProperty('--window-controls-right', `${chrome?.end ?? connection?.nativeOverlayWidth ?? 0}px`)

    if (windowControlsAtEnd(connection)) {
      root.setAttribute('data-window-controls-end', '')
    } else {
      root.removeAttribute('data-window-controls-end')
    }
  })

  return () => {
    stopHeight()
    stopStart()
    stopChrome()
    root.style.removeProperty('--window-native-start')
    root.style.removeProperty('--window-native-top')
    root.style.removeProperty('--window-controls-right')
    root.removeAttribute('data-window-controls-end')
  }
}
