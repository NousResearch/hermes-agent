/**
 * Who moves the window for a native Back/Forward gesture.
 *
 * The same gesture has different plumbing per platform, and getting two owners
 * involved is the bug this encodes against: one press then walks two history
 * entries, so Back skips the session the user had just left.
 *
 * - `guest`  — a visible preview page has focus. Main acts on that out-of-process
 *              page and claims the command; the window must not move under it.
 * - `host`   — nothing in the renderer ever sees a DOM press for this gesture
 *              (a macOS trackpad swipe, whose overscroll navigation is off), so
 *              main walks the window's own router history here.
 * - `renderer` — Chromium's native host traversal is suppressed for the command
 *              (Windows) and the renderer's button handler takes the one step.
 * - `native` — Chromium already walks the host history for the physical button
 *              on Linux (electron#32763: the app commands are emitted *in
 *              addition to* the native traversal). Claiming it here as well is
 *              what would add a second step.
 */

export type BrowserNavSource = 'app-command' | 'swipe'

export type BrowserNavOwner = 'guest' | 'host' | 'native' | 'renderer'

export function browserNavOwner(
  source: BrowserNavSource,
  guestFocused: boolean,
  platform: NodeJS.Platform
): BrowserNavOwner {
  if (guestFocused) {
    return 'guest'
  }

  if (source === 'swipe') {
    return 'host'
  }

  return platform === 'linux' ? 'native' : 'renderer'
}
