import type { BrowserWindow, webContents, WebContents } from 'electron'

import { isAskingIn } from './app-question'
import { browserNavOwner } from './browser-nav-gesture'
import { isHardReloadChord } from './preview-guest-escape'
import { commandFocusedGuest } from './preview-guest-offscreen'

interface BrowserNavHost {
  focusedWebContents: () => null | WebContents
}

/** A swipe that main answered itself, awaiting the renderer's "was a preview pane focused?" reply. */
interface PendingPreviewNav {
  command: 'back' | 'forward' | 'hard-reload'
  requestId: number
  window: BrowserWindow
}

/** One pending swipe per window: a newer gesture supersedes an unanswered one, so a renderer that
 *  never replies cannot grow this map. */
const pendingPreviewNav = new Map<number, PendingPreviewNav>()
let nextPreviewNavRequest = 1

/** Walk ONE entry of the swiped window's own router history — the same stack the band's
 *  Back/Forward use. The gesture belongs to the window that received it, never to `mainWindow`. */
function navigateHostHistory(window: BrowserWindow, command: 'back' | 'forward') {
  if (window.isDestroyed()) {
    return
  }

  const contents = window.webContents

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
 * Ask the renderer whether a FOCUSED PREVIEW PANE (its chrome, not its guest page) will take the
 * swipe. Main cannot see that: the preview's own controls live in the host document.
 *
 * The renderer answers `notePreviewNavClaim`; only an unclaimed swipe moves the window's history.
 */
function requestPreviewNav(window: BrowserWindow, command: PendingPreviewNav['command']): number {
  const requestId = nextPreviewNavRequest++

  pendingPreviewNav.set(window.webContents.id, { command, requestId, window })
  window.webContents.send('hermes:preview-nav', command, requestId)

  return requestId
}

/** Reload from scratch, but not behind the question whether to quit: that would take away the question, or the
 *  page that it is about. */
function reloadUnlessAsking(contents: WebContents): void {
  if (!isAskingIn(contents) && !isAskingIn(contents.hostWebContents)) {
    contents.reloadIgnoringCache()
  }
}

/** View > Force Reload, for whatever has the focus: the app, a page, or what the focused DevTools inspect.
 *  Electron's `forceReload` menu role does the same, but nothing can hold a role back. */
export function forceReload(source: Pick<typeof webContents, 'getAllWebContents' | 'getFocusedWebContents'>): void {
  const focused = source.getFocusedWebContents()

  if (focused) {
    reloadUnlessAsking(source.getAllWebContents().find(one => one.devToolsWebContents === focused) ?? focused)
  }
}

/** A window that hangs answers nothing, and reloading it is what the key is for then. */
const HARD_RELOAD_ANSWER_MS = 1_000

/** Cmd+Shift+R on macOS with the focus in the app's own window, not in a page. The View menu's item would
 *  reload the whole app, also from a Browser tab's address field, so the key is claimed before it. */
function claimHardReload(window: BrowserWindow): void {
  window.webContents.on('before-input-event', (event, input) => {
    if (process.platform !== 'darwin' || input.type !== 'keyDown' || !isHardReloadChord(input)) {
      return
    }

    event.preventDefault()

    if (!input.isAutoRepeat && !isAskingIn(window.webContents)) {
      const { webContents } = window
      const requestId = requestPreviewNav(window, 'hard-reload')
      setTimeout(() => notePreviewNavClaim(webContents, requestId, false), HARD_RELOAD_ANSWER_MS)
    }
  })
}

/** The renderer's verdict for one swipe request. False = no preview pane claimed it, so the window
 *  takes the step it would have taken for any other chrome-focused swipe. */
export function notePreviewNavClaim(sender: WebContents, requestId: number, claimed: boolean): void {
  const pending = pendingPreviewNav.get(sender.id)

  if (
    !pending ||
    pending.requestId !== requestId ||
    pending.window.isDestroyed() ||
    pending.window.webContents !== sender
  ) {
    return
  }

  pendingPreviewNav.delete(sender.id)

  if (claimed) {
    return
  }

  if (pending.command === 'hard-reload') {
    reloadUnlessAsking(sender)
  } else {
    navigateHostHistory(pending.window, pending.command)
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
 *
 * A macOS swipe first lets a focused preview page (guest or chrome) take it.
 * Anything else walks the window that received the gesture — the same stack a
 * mouse Back would use — rather than the primary window's.
 */
export function installBrowserNavGestures(window: BrowserWindow, host: BrowserNavHost): void {
  claimHardReload(window)
  window.on('swipe', (_event, direction) => {
    if ((direction !== 'left' && direction !== 'right') || isAskingIn(window.webContents)) {
      return
    }

    // Swipe LEFT moves the page left, revealing what's behind it — that's
    // back. Matches Safari, Chrome, and Finder.
    const gesture = direction === 'left' ? 'back' : 'forward'
    const guestFocused = commandFocusedGuest(gesture, host.focusedWebContents())

    if (browserNavOwner('swipe', guestFocused, process.platform) !== 'host') {
      return
    }

    // Focus may be in the preview PANE's own chrome instead of its guest; the renderer alone knows.
    requestPreviewNav(window, gesture)
  })

  window.on('app-command', (event, command) => {
    if (command !== 'browser-backward' && command !== 'browser-forward') {
      return
    }

    if (isAskingIn(window.webContents)) {
      event.preventDefault()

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
