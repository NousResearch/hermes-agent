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
 * - Escape while the host window is fullscreen: exit fullscreen. Gated on
 *   the fullscreen state so a pane in normal mode keeps passing Esc through
 *   to the page (video players and web UIs use it for their own exits).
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
  hostOwnsF11 = false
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
    return hostIsFullscreen ? 'exit-fullscreen' : null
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

/**
 * Recognize the `--close-preview` summon flag in an argv, accepting both
 * the bare form and the `--close-preview=<value>` form Electron may pass
 * through verbatim. Mirrors `hasQuickEntryFlag` so the CLI can forward the
 * same flag shape (#82654's compositor-keybind path).
 */
export function hasClosePreviewFlag(argv: readonly string[]): boolean {
  return argv.some(arg => arg === '--close-preview' || arg.startsWith('--close-preview='))
}
