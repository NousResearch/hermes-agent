import type { BrowserWindow, WebContents } from 'electron'

import { browserNavOwner } from './browser-nav-gesture'
import { commandFocusedGuest } from './preview-guest-offscreen'

interface BrowserNavHost {
  focusedWebContents: () => null | WebContents
  mainWindow: () => BrowserWindow | null
}

/** Walk the window's own router history — the same stack the band's Back/Forward use. */
function navigateHostHistory(host: BrowserNavHost, command: 'back' | 'forward') {
  const main = host.mainWindow()

  if (!main || main.isDestroyed()) {
    return
  }

  const contents = main.webContents

  if (!contents || contents.isDestroyed()) {
    return
  }

  const history = contents.navigationHistory

  if (command === 'back' ? history.canGoBack() : history.canGoForward()) {
    if (command === 'back') {
      history.goBack()
    } else {
      history.goForward()
    }
  }
}

/**
 * The native back/forward gestures, which never reach the renderer on their own.
 *
 * - macOS: a two/three-finger swipe. Chromium's own overscroll navigation is
 *   off in an Electron window, so the OS gesture surfaces as this event and
 *   nothing consumes it. Requires "Swipe between pages" in System Settings.
 * - Windows/Linux: the dedicated back/forward buttons on a mouse, delivered as
 *   `WM_APPCOMMAND`.
 *
 * One press must move one history entry. Linux already walks the host history
 * for the mouse's buttons (electron#32763: app commands are emitted in addition
 * to the native traversal), so there main stays out of the way; claiming the
 * command too is what made Back skip a session per click. Windows relies on the
 * renderer's press handler, so main only suppresses Chromium's own traversal.
 */
export function installBrowserNavGestures(window: BrowserWindow, host: BrowserNavHost): void {
  window.on('swipe', (_event, direction) => {
    if (direction !== 'left' && direction !== 'right') {
      return
    }

    // Swipe LEFT moves the page left, revealing what's behind it — that's
    // back. Matches Safari, Chrome, and Finder.
    const gesture = direction === 'left' ? 'back' : 'forward'
    const guestFocused = commandFocusedGuest(gesture, host.focusedWebContents())

    if (browserNavOwner('swipe', guestFocused, process.platform) === 'host') {
      navigateHostHistory(host, gesture)
    }
  })

  window.on('app-command', (event, command) => {
    if (command !== 'browser-backward' && command !== 'browser-forward') {
      return
    }

    const gesture = command === 'browser-backward' ? 'back' : 'forward'
    const guestFocused = commandFocusedGuest(gesture, host.focusedWebContents())

    if (browserNavOwner('app-command', guestFocused, process.platform) === 'native') {
      return
    }

    event.preventDefault()
  })
}
