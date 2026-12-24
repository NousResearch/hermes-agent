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

export type PreviewGuestInputAction = 'close-preview' | 'exit-fullscreen'

/** The subset of Electron's `Input` the decision needs. */
export interface PreviewGuestInput {
  alt?: boolean
  control?: boolean
  isAutoRepeat?: boolean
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
 * - Ctrl/Cmd+Shift+W on any platform: the original #97213 escape-hatch
 *   alias, kept so the fullscreen exit path never changes under the user.
 *
 * Returns null when the page should see the key unchanged.
 */
export function previewGuestInputAction(
  input: PreviewGuestInput,
  hostIsFullscreen: boolean,
  isMac: boolean
): PreviewGuestInputAction | null {
  if (input.type !== 'keyDown' || input.isAutoRepeat) {
    return null
  }

  if (input.key === 'Escape') {
    return hostIsFullscreen ? 'exit-fullscreen' : null
  }

  if (input.key.toLowerCase() !== 'w') {
    return null
  }

  if ((input.control || input.meta) && input.shift) {
    return 'close-preview'
  }

  const mod = isMac ? input.meta && !input.control : input.control && !input.meta

  if (mod && !input.alt) {
    return 'close-preview'
  }

  return null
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
