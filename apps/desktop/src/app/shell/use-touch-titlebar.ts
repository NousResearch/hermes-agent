import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import { portalBandLeadingInset, titlebarBandHeight, windowTopDragInset } from '@/app/shell/titlebar'
import { useMediaQuery } from '@/hooks/use-media-query'
import { hostHas } from '@/lib/host-capabilities'
import { $touchPointer, TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'
import { $connection } from '@/store/session'
import { $portalShell, usePortalShell } from '@/store/shell-variant'

/** True when Portal reserves a dedicated 34px top window-controls band above the rounded frame
 *  (Windows/Linux/WSLg desktop, non-fullscreen). macOS seats traffic lights in the left rail. */
export const $portalNativeCaptionBar = computed([$portalShell, $connection], (portal, connection) =>
  Boolean(portal && !connection?.isFullscreen && (connection?.nativeOverlayWidth ?? 0) > 0)
)

/** Browser touch chrome needs a 44px band, not Electron's compact 34px band. */
export function useTouchTitlebar(): boolean {
  // `hostHas` reads the live host marker (the browser bridge writes it after modules evaluate);
  // the compiler cannot see that change and would pin the first render's answer in its memo cache.
  'use no memo'

  const touch = useMediaQuery(TOUCH_POINTER_QUERY)

  return hostHas('touchSizedControls') && touch
}

/** This window's titlebar band (see titlebarBandHeight): touch sizing in classic, the 34px OS
 *  caption band above the Portal frame on Windows/Linux/WSLg, and the 6px frame inset otherwise. */
export function useTitlebarHeight(): number {
  const portal = usePortalShell()
  const touch = useTouchTitlebar()
  const nativeOverlay = useStore($portalNativeCaptionBar)

  return titlebarBandHeight({ nativeOverlay, portal, touch })
}

/** The band body-portalled and event-time readers place against. Classic's readers (find bar, toast
 *  stack, floating HUDs, pets, floating panes) have always used its compact band, touch or not, as on
 *  main; only the redesign's band follows touch sizing (`$touchPointer` is already browser-host only,
 *  the same host `touchSizedControls` names). On Windows/Linux/WSLg Portal reserves the 34px band
 *  above the rounded frame so caption buttons never overhang the card. */
export const $titlebarBandHeight = computed(
  [$portalShell, $touchPointer, $portalNativeCaptionBar],
  (portal, touch, nativeOverlay) => titlebarBandHeight({ nativeOverlay, portal, touch: portal && touch })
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

/** Publishes the band on <html> as `--titlebar-band-height` and the redesign's leading cluster start
 *  as `--portal-band-start`. The shell scopes `--titlebar-height` (zero inside content, the band on its
 *  own chrome), so body-portalled surfaces — find bar, toast stack, palette HUDs, page toolbars — read these root
 *  values instead of guessing a classic fallback. Called at boot beside `installShellAttribute`, so
 *  they follow runtime shell flips and fullscreen changes. */
export function installTitlebarBandProperty(root: HTMLElement = document.documentElement): () => void {
  const stopHeight = $titlebarBandHeight.subscribe(height =>
    root.style.setProperty('--titlebar-band-height', `${height}px`)
  )

  const stopCaptionBar = $portalNativeCaptionBar.subscribe(active => {
    if (active) {
      root.setAttribute('data-window-controls-bar', '')
    } else {
      root.removeAttribute('data-window-controls-bar')
    }
  })

  const stopStart = $portalBandStart.subscribe(start => root.style.setProperty('--portal-band-start', `${start}px`))

  const stopChrome = $connection.subscribe(connection => {
    const chrome = connection?.nativeChrome
    root.style.setProperty('--window-native-start', `${chrome?.start ?? 0}px`)
    root.style.setProperty('--window-native-top', `${chrome?.top ?? 0}px`)
    root.style.setProperty('--window-controls-right', `${chrome?.end ?? connection?.nativeOverlayWidth ?? 0}px`)
  })

  return () => {
    stopHeight()
    stopCaptionBar()
    stopStart()
    stopChrome()
    root.style.removeProperty('--window-native-start')
    root.style.removeProperty('--window-native-top')
    root.style.removeProperty('--window-controls-right')
  }
}
