import { atom } from 'nanostores'
import { useEffect, useLayoutEffect, useRef } from 'react'
import {
  type NavigateFunction,
  type NavigationType,
  type Path,
  useLocation,
  useNavigate,
  useNavigationType
} from 'react-router'

import { hostHas } from '@/lib/host-capabilities'
import { $chromiumAppWindow } from '@/lib/keybinds/app-window'
import { isBrowserHostedDesktop, isLinuxPlatform } from '@/lib/platform'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { usePortalShell } from '@/store/shell-variant'

import { $workspaceIsPage, NEW_CHAT_ROUTE, sessionRoute, SETTINGS_ROUTE } from '../routes'
import { globalSettingsPage, handleSettingsBack } from '../settings/settings-back'

/** Where this window stands in its own router history: the entry it shows and the newest entry a
 *  Forward can reach. The browser keeps the stack; this keeps only what the band's Back/Forward need
 *  to know (a History API cannot be asked whether a forward entry exists). */
export interface HistoryPosition {
  index: number
  last: number
}

export const $historyPosition = atom<HistoryPosition>({ index: 0, last: 0 })

/** A push drops every forward entry; a pop or replace moves within (or onto) the known stack. */
export function nextHistoryPosition(
  previous: HistoryPosition,
  action: `${NavigationType}`,
  index: number
): HistoryPosition {
  return action === 'PUSH' ? { index, last: index } : { index, last: Math.max(previous.last, index) }
}

export const canGoBack = (position: HistoryPosition) => position.index > 0

/** Whether a band draws its own Back and Forward. A compact band has no room, and a browser tab leaves
 *  them to the browser at any width: its buttons walk the same history. An installed Chromium app
 *  window has no toolbar, so it keeps them. */
export const bandOffersHistory = (compact: boolean, appWindow = $chromiumAppWindow.get()) =>
  !compact && (appWindow || !isBrowserHostedDesktop())

export const canGoForward = (position: HistoryPosition) => position.index < position.last

/** The router's own entry number (react-router keeps `idx` in `history.state`). */
function routerEntryIndex(): null | number {
  const index = (window.history.state as { idx?: unknown } | null)?.idx

  return typeof index === 'number' ? index : null
}

/** Chromium also indexes entries created by assigning location.hash, without a router `idx`. */
function traversalIndex() {
  const { navigation } = window as Window & { navigation?: { currentEntry?: { index: number } } }

  return navigation?.currentEntry?.index ?? routerEntryIndex()
}

/** Hash-assigned entries (`location.hash = ...`) have `history.state === null`. Stamp a monotonic
 *  `idx` in place when the Navigation API is unavailable so Back still knows traversal direction. */
function ensureTraversalIndex(): number {
  const existing = traversalIndex()

  if (existing !== null) {
    return existing
  }

  // A new hash entry discards Forward history, so count from the current entry.
  const next = $historyPosition.get().index + 1
  const current = window.history.state
  const stamped =
    typeof current === 'object' && current !== null
      ? { ...(current as Record<string, unknown>), idx: next }
      : { idx: next }

  window.history.replaceState(stamped, '')
  $historyPosition.set({ index: next, last: next })

  return next
}

/** Follows every navigation of the window's router. Mount once, inside it. */
export function useTrackHistoryPosition() {
  const location = useLocation()
  const action = useNavigationType()
  const navigate = useNavigate()
  const portal = usePortalShell()

  // Browser Back and native Linux traversal can bypass the app's Back handlers. Restore the
  // original entry before stepping up, without rendering the external route or losing Forward.
  useLayoutEffect(() => {
    if (!portal || location.pathname !== SETTINGS_ROUTE || !globalSettingsPage(location.search)) {
      return
    }

    const index = ensureTraversalIndex()
    let restoring = false
    const onPop = (event: PopStateEvent) => {
      const target = traversalIndex()

      if (target === null || target > index) {
        return
      }

      if (target < index) {
        event.stopImmediatePropagation()
        restoring = true
        window.history.go(index - target)
      } else if (restoring) {
        event.stopImmediatePropagation()
        restoring = false
        handleSettingsBack(navigate, location)
      }
    }

    window.addEventListener('popstate', onPop, true)

    return () => window.removeEventListener('popstate', onPop, true)
  }, [location, navigate, portal])

  useEffect(() => {
    const index = routerEntryIndex()

    if (index !== null) {
      $historyPosition.set(nextHistoryPosition($historyPosition.get(), action, index))
    }
  }, [action, location])
}

export const historyBack = () => window.history.back()
export const historyForward = () => window.history.forward()

/** Where Back goes with nothing behind it: a workspace page (Capabilities, Library, …) reached by a
 *  deep link or in a fresh window returns to the chat the Chats destination would open. */
export function backFallbackRoute(): null | string {
  if (canGoBack($historyPosition.get()) || !$workspaceIsPage.get()) {
    return null
  }

  const sessionId = $focusedStoredSessionId.get()

  return sessionId ? sessionRoute(sessionId) : NEW_CHAT_ROUTE
}

/** The one Back: the band's button, the chord and the mouse's back button all take it. */
export function goBack(navigate: NavigateFunction, location?: Partial<Path>): void {
  if (handleSettingsBack(navigate, location)) {
    return
  }

  const fallback = backFallbackRoute()

  if (fallback) {
    navigate(fallback)
  } else {
    historyBack()
  }
}

const isHistoryButton = (event: MouseEvent) => event.button === 3 || event.button === 4

/** A mouse's back/forward buttons (3/4) walk this history in an app window (a browser tab's own
 *  buttons already do). The preview pane claims them first for its page (it prevents the default),
 *  so they never move the app while the pointer is over a preview.
 *
 *  One press must move ONE entry. Here the press acts on mousedown and the release is cancelled,
 *  because Chromium's own traversal comes on the RELEASE; leaving both alone made one click walk
 *  two entries (so Back skipped the session the user had just left).
 *
 *  Linux already walks the host history for these buttons (electron#32763: the app commands are
 *  emitted in addition to the native traversal), so there the renderer leaves the step entirely to
 *  Chromium — doing it here as well is exactly the two-entry skip. Only a workspace page with
 *  nothing behind it still needs the band Back's fallback. */
export function useMouseHistoryButtons(enabled: boolean, navigate: NavigateFunction) {
  const claimed = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- press ownership survives a router change until mouseup
  useEffect(() => {
    if (!enabled || !hostHas('appMouseHistoryButtons')) {
      return
    }

    const nativeTraversal = isLinuxPlatform()

    const onMouseDown = (event: MouseEvent) => {
      if (!isHistoryButton(event)) {
        return
      }

      // A pane (the preview) took this press for its own page; its release must not walk the host.
      claimed.current = event.defaultPrevented

      if (claimed.current) {
        return
      }

      if (event.button === 3) {
        if (nativeTraversal) {
          if (handleSettingsBack(navigate)) {
            event.preventDefault()
            claimed.current = true

            return
          }

          const fallback = backFallbackRoute()

          if (fallback) {
            event.preventDefault()
            claimed.current = true
            void navigate(fallback)
          }

          return
        }

        event.preventDefault()
        claimed.current = true
        goBack(navigate)

        return
      }

      if (nativeTraversal) {
        return
      }

      event.preventDefault()
      claimed.current = true
      historyForward()
    }

    const onMouseUp = (event: MouseEvent) => {
      if (!isHistoryButton(event)) {
        return
      }

      if (claimed.current) {
        event.preventDefault()
      }

      claimed.current = false
    }

    window.addEventListener('mousedown', onMouseDown)
    window.addEventListener('mouseup', onMouseUp)

    return () => {
      window.removeEventListener('mousedown', onMouseDown)
      window.removeEventListener('mouseup', onMouseUp)
    }
  }, [enabled, navigate])
}
