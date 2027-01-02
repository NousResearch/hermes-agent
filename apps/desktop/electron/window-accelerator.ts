// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isLetterKey } from '../../shared/src/letter-key'

export type WindowAcceleratorAction =
  'close-tab' | 'reload' | 'zoom-in' | 'zoom-out' | 'zoom-reset' | 'toggle-fullscreen' | 'swallow' | 'ignore'

/**
 * How long after the window gains focus a Close Tab / Reload keyDown is
 * treated as belonging to the app that just lost focus (#105498).
 */
export const FOCUS_GRACE_MS = 200

export interface WindowAcceleratorInput {
  alt?: boolean
  code?: string
  control?: boolean
  isAutoRepeat?: boolean
  isComposing?: boolean
  key?: string
  meta?: boolean
  shift?: boolean
  type?: string
}

/**
 * Windows and Linux have no application menu, so nothing else offers
 * fullscreen there: plain F11 is the platform action. macOS keeps Ctrl+Cmd+F
 * (the View menu's togglefullscreen item) — F11 never maps to fullscreen
 * there. Auto-repeats are claimed ('swallow') but not acted on, the same
 * hold-safe policy as Close Tab.
 *
 * `rendererOwned` is the F11 shortcut-ownership bridge: when the caller's
 * window renderer owns the key (a saved binding, keybind recording, or the
 * focused integrated terminal) neither the keydown nor its auto-repeats are
 * claimed, so the renderer's own handler receives them. Preview guests leave
 * it false and decide host ownership themselves.
 */
export function f11FullscreenAction(
  input: WindowAcceleratorInput,
  isMac: boolean,
  rendererOwned = false
): 'toggle-fullscreen' | 'swallow' | null {
  if (isMac || input.key !== 'F11' || input.control || input.alt || input.meta || input.shift) {
    return null
  }

  if (rendererOwned) {
    return null
  }

  return input.isAutoRepeat ? 'swallow' : 'toggle-fullscreen'
}

/** The subset of a BrowserWindow the `toggle-fullscreen` action needs. */
export interface FullscreenWindow {
  isDestroyed(): boolean
  isFullScreen(): boolean
  isFullScreenable(): boolean
  setFullScreen(fullscreen: boolean): void
}

/** Act on a `toggle-fullscreen` classification for its own window. */
export function toggleWindowFullscreen(window: FullscreenWindow | null | undefined): void {
  if (window && !window.isDestroyed() && window.isFullScreenable()) {
    window.setFullScreen(!window.isFullScreen())
  }
}

/**
 * Classify a main-process before-input-event for Close Tab, Reload, zoom, and
 * fullscreen.
 *
 * `before-input-event` fires for keydown and keyup. A keyup that arrives after
 * Windows transfers focus (Ctrl+W started in another app) is not a chord this
 * window owns, so only `keyDown` is an accelerator.
 *
 * Close Tab and Reload are destructive, so two more keyDowns are claimed but
 * not acted on ('swallow'): auto-repeats (W held through a browser's own
 * Ctrl+W keeps repeating once this window is foreground) and anything within
 * FOCUS_GRACE_MS of focus arriving (a keydown synthesized on activation).
 * They are still claimed so the renderer's `mod+w` keybind can't act on them.
 *
 * `f11RendererOwned` only affects F11: when the renderer reported it owns the
 * key, F11 (and its repeats) is 'ignore'd — no preventDefault — and Close Tab
 * / Reload claiming is unchanged.
 */
export function windowAcceleratorAction(
  input: WindowAcceleratorInput,
  isMac: boolean,
  msSinceFocus = Number.POSITIVE_INFINITY,
  f11RendererOwned = false
): WindowAcceleratorAction {
  if (input.type !== 'keyDown') {
    return 'ignore'
  }

  const fullscreen = f11FullscreenAction(input, isMac, f11RendererOwned)

  if (fullscreen !== null) {
    return fullscreen
  }

  const key = String(input.key || '')
  const closeTab = isLetterKey(input, 'w')
  const accel = Boolean((isMac ? input.meta : input.control) && !input.alt)

  if (!accel) {
    return 'ignore'
  }

  if ((closeTab || isLetterKey(input, 'r')) && !input.shift) {
    if (input.isAutoRepeat || msSinceFocus < FOCUS_GRACE_MS) {
      return 'swallow'
    }

    return closeTab ? 'close-tab' : 'reload'
  }

  if (key === '0') {
    // Ctrl/Cmd+Shift+0 is not a zoom chord.
    return input.shift ? 'ignore' : 'zoom-reset'
  }

  if (key === '=' || key === '+') {
    // Zoom-in accepts Shift: on US layouts Plus is physically Shift+=, so
    // Cmd+Plus arrives as Cmd+Shift+'+' or '=' (#43517).
    return 'zoom-in'
  }

  if (key === '-' && !input.shift) {
    // Shift+'-' is '_' on most layouts, not zoom-out.
    return 'zoom-out'
  }

  return 'ignore'
}
