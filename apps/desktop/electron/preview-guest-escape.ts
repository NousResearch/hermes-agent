/**
 * The preview pane's escape hatch (#97213).
 *
 * A `<webview>` guest is its own out-of-process webContents: once a guest
 * page takes HTML5 fullscreen it owns the input focus, and nothing in the
 * host renderer — menus, HUD chords, the app's own keybinds — can reach
 * the user while the guest holds the screen. On Wayland there is no
 * xdotool/wmctrl to force a window change from outside either, so a page
 * that swallows Esc (or simply never offers one) locks the whole display.
 *
 * Electron's `before-input-event` fires on the guest's webContents BEFORE
 * the page sees the key, which is the one interception point the host
 * always owns. This module holds the pure routing decision so the policy
 * is unit-testable without a live guest.
 */

import { f11FullscreenAction, FOCUS_GRACE_MS } from './window-accelerator'

/** The parts of Electron's guest `WebContents` and its window used here. */
export interface PreviewGuestContents {
  executeJavaScript(code: string): Promise<unknown>
  isDestroyed(): boolean
  on(event: 'destroyed' | 'enter-html-full-screen' | 'leave-html-full-screen', listener: () => void): unknown
}

export interface PreviewGuestWindow {
  isDestroyed(): boolean
  isFullScreen(): boolean
  on(event: 'enter-full-screen' | 'leave-full-screen' | 'will-leave-full-screen', listener: () => void): unknown
  setFullScreen(flag: boolean): void
}

interface ScreenState {
  /** The guest whose page or video fills the screen. */
  holder: null | PreviewGuestContents
  /** Counts the times a guest took the screen. */
  entries: number
  /** The window is fullscreen because the user made it so, not a guest. */
  own: boolean
}

const screens = new WeakMap<PreviewGuestWindow, ScreenState>()

// The page may have replaced `document.exitFullscreen` to keep the screen.
const LEAVE_HTML_FULLSCREEN = 'void Document.prototype.exitFullscreen.call(document).catch(() => {})'

// How long a page gets to give the screen back before the window takes it.
const HAND_BACK_MS = 1000

/** Whose fullscreen `win` is in. Electron takes and gives back the window in one
 *  turn with the guest's own events, so each question is settled after it. */
function screenOf(win: PreviewGuestWindow): ScreenState {
  const known = screens.get(win)

  if (known) {
    return known
  }

  const state: ScreenState = { entries: 0, holder: null, own: win.isFullScreen() }

  const settle = () =>
    void setImmediate(() => {
      // While a guest has the screen, only the user leaving can change whose it is.
      state.own = !win.isDestroyed() && (state.holder ? state.own && win.isFullScreen() : win.isFullScreen())
    })

  screens.set(win, state)
  win.on('enter-full-screen', settle)
  win.on('leave-full-screen', settle)

  // macOS says so before its animation, during which the window still reads fullscreen.
  win.on('will-leave-full-screen', () => void setImmediate(() => (state.own = state.own && !state.holder)))

  return state
}

/** Follow what `guest` does to its window's fullscreen, and undo one thing: when
 *  a video ends, Electron also takes the window out of a fullscreen the user had
 *  set before it, once any other page is open (#170453). */
export function trackGuestFullscreen(guest: PreviewGuestContents, win: null | PreviewGuestWindow): void {
  if (!win) {
    return
  }

  const state = screenOf(win)

  const release = () => {
    if (state.holder !== guest) {
      return
    }

    state.holder = null

    if (state.own) {
      setImmediate(() => win.isDestroyed() || win.setFullScreen(true))
    }
  }

  guest.on('enter-html-full-screen', () => {
    state.holder = guest
    state.entries++
  })
  guest.on('leave-html-full-screen', release)
  guest.on('destroyed', release)
}

/** Whether a guest has the screen, so that Escape must get it back. */
export const guestHoldsScreen = (win: null | PreviewGuestWindow): boolean =>
  Boolean(win && !win.isDestroyed() && screens.get(win)?.holder && win.isFullScreen())

/** Take the screen back from the guest: all of it when the guest took the window
 *  there, else only the guest's part. A page that will not let go loses both. */
export function handBackScreen(win: null | PreviewGuestWindow): void {
  const state = win && screens.get(win)
  const holder = state?.holder

  if (!win || win.isDestroyed() || !holder) {
    return
  }

  if (!holder.isDestroyed()) {
    void holder.executeJavaScript(LEAVE_HTML_FULLSCREEN).catch(() => {})
  }

  if (!state.own) {
    win.setFullScreen(false)

    return
  }

  const { entries } = state

  setTimeout(() => {
    if (state.holder === holder && state.entries === entries && !win.isDestroyed()) {
      state.own = false
      win.setFullScreen(false)
    }
  }, HAND_BACK_MS)
}

export type PreviewGuestInputAction =
  | 'close-preview'
  | 'exit-fullscreen'
  | 'forward-f11'
  | 'toggle-fullscreen'
  | 'swallow'

/** The subset of Electron's `Input` the decision needs. */
export interface PreviewGuestInput {
  alt?: boolean
  code?: string
  control?: boolean
  isAutoRepeat?: boolean
  isComposing?: boolean
  key: string
  meta?: boolean
  shift?: boolean
  type: string
}

/**
 * Decide what a keypress inside a preview guest must trigger on the host.
 *
 * - Escape while the guest holds the screen: take it back (`handBackScreen`).
 *   Otherwise Esc goes through to the page (video players and web UIs use it
 *   for their own exits), also in a window the user made fullscreen (#170453).
 * - ⌘W (macOS) / Ctrl+W (elsewhere): close the preview tab — the same
 *   `mod+w` close-tab chord the host window claims in window-accelerator.ts,
 *   so muscle memory works no matter who has focus (#163609). The modifier
 *   is platform-exact: on macOS Ctrl+W is Unix word-erase inside text
 *   fields, and Alt / Cmd+Ctrl variants are left for the page.
 *   Within FOCUS_GRACE_MS of the owning window gaining focus the plain chord
 *   is 'swallow'ed instead, exactly like the host's own ⌘W (#105498): a
 *   keydown landing as focus arrives belongs to the app that just closed.
 * - Plain F11 on Windows/Linux: toggle the host window fullscreen, so a guest
 *   that took the screen can always hand it back through the platform chord.
 *   macOS keeps Ctrl+Cmd+F; F11 is never a fullscreen key there.
 *   When the host window's renderer owns F11 (a saved keybind, recording, or
 *   the focused terminal) a fresh keydown is forwarded to that owner — the
 *   guest has focus, so the renderer would never see it otherwise — and its
 *   auto-repeats are swallowed so a held key cannot repeat the action. The
 *   exception is a fullscreen window, where plain F11 must still hand the
 *   screen back.
 * - Ctrl/Cmd+Shift+W on any platform: the original #97213 escape-hatch
 *   alias, kept so the fullscreen exit path never changes under the user.
 *   It is never grace-swallowed — an escape hatch must always answer.
 *
 * Returns null when the page should see the key unchanged.
 */
export function previewGuestInputAction(
  input: PreviewGuestInput,
  hostIsFullscreen: boolean,
  isMac: boolean,
  msSinceFocus = Number.POSITIVE_INFINITY,
  hostOwnsF11 = false,
  guestHasScreen = hostIsFullscreen
): PreviewGuestInputAction | null {
  if (input.type !== 'keyDown') {
    return null
  }

  const fullscreen = f11FullscreenAction(input, isMac)

  if (fullscreen !== null) {
    if (hostOwnsF11 && !hostIsFullscreen) {
      return input.isAutoRepeat ? 'swallow' : 'forward-f11'
    }

    return fullscreen
  }

  if (input.isAutoRepeat) {
    return null
  }

  if (input.key === 'Escape') {
    return guestHasScreen ? 'exit-fullscreen' : null
  }

  if (!isLetterKey(input, 'w')) {
    return null
  }

  if ((input.control || input.meta) && input.shift) {
    return 'close-preview'
  }

  const mod = isMac ? input.meta && !input.control : input.control && !input.meta

  if (mod && !input.alt) {
    return msSinceFocus < FOCUS_GRACE_MS ? 'swallow' : 'close-preview'
  }

  return null
}

/**
 * Whether the key is `letter`, with the same layout rule as the renderer's
 * `comboFromEvent` (src/lib/keybinds/combo.ts): a Latin letter in `key` is
 * the user's layout and wins (Dvorak / AZERTY follow the typed character);
 * anything else — a non-Latin script such as Russian `ц` — falls back to the
 * physical `code`. Keys typed in a guest never reach that renderer fallback,
 * so it has to be mirrored here. IME composition keystrokes are never chords.
 */
export function isLetterKey(
  { code, isComposing, key }: Pick<PreviewGuestInput, 'code' | 'isComposing' | 'key'>,
  letter: string
): boolean {
  if (/^[a-z]$/i.test(key)) {
    return key.toLowerCase() === letter
  }

  return !isComposing && /^\p{L}$/u.test(key) && code === `Key${letter.toUpperCase()}`
}

/** Exactly Cmd+Shift+R, the key of the macOS View menu's Force Reload. */
export const isHardReloadChord = (input: PreviewGuestInput): boolean =>
  Boolean(input.meta && input.shift && !input.alt && !input.control) && isLetterKey(input, 'r')

/**
 * Recognize the `--close-preview` summon flag in an argv, accepting both
 * the bare form and the `--close-preview=<value>` form Electron may pass
 * through verbatim. Mirrors `hasQuickEntryFlag` so the CLI can forward the
 * same flag shape (#82654's compositor-keybind path).
 */
export function hasClosePreviewFlag(argv: readonly string[]): boolean {
  return argv.some(arg => arg === '--close-preview' || arg.startsWith('--close-preview='))
}
