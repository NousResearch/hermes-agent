/**
 * Where a ⌘W / Ctrl+W close request goes, and when its window last gained
 * focus. Shared by the host window's own shortcut (installPreviewShortcut) and
 * the preview guest hook (installPreviewGuestEscapeHatch) in main.ts, so both
 * paths act on the window the key was typed in — never on another window's
 * tabs — and apply the same activation grace (#105498).
 */

/** The subset of a BrowserWindow the routing needs. */
export interface CloseRequestWindow {
  close(): void
  isDestroyed(): boolean
  webContents?: null | { isDestroyed(): boolean; send(channel: string): void }
}

export interface CloseRequestDeps<W extends CloseRequestWindow> {
  /** Leave HUD mode through the HUD's own close path (no-op for a superseded HUD). */
  closeHud: (win: W) => void
  /** A popped-out Browser: no layout tree, so closing it IS closing the tab. */
  isBrowserPopout: (win: W) => boolean
  isHud: (win: W) => boolean
}

export const CLOSE_PREVIEW_REQUESTED_CHANNEL = 'hermes:close-preview-requested'

/**
 * Deliver a close request to exactly `target`:
 *  - a HUD window leaves HUD mode instead of closing a tab in the hidden app
 *    window behind it,
 *  - a Browser pop-out closes itself (its `closed` handler docks the tab
 *    again via `hermes:browser-popout:closed`),
 *  - any other window's renderer decides tab-vs-window itself.
 * A missing or destroyed target does nothing: a guest whose owner can't be
 * resolved must never fall back to closing the main window's tab.
 */
export function deliverCloseRequest<W extends CloseRequestWindow>(
  target: null | undefined | W,
  deps: CloseRequestDeps<W>
): void {
  if (!target || target.isDestroyed()) {
    return
  }

  if (deps.isHud(target)) {
    deps.closeHud(target)

    return
  }

  if (deps.isBrowserPopout(target)) {
    target.close()

    return
  }

  const { webContents } = target

  if (webContents && !webContents.isDestroyed()) {
    webContents.send(CLOSE_PREVIEW_REQUESTED_CHANNEL)
  }
}

/** Per-window "when did this window last gain focus", for FOCUS_GRACE_MS. */
export function createWindowFocusClock<W extends object>(now: () => number = Date.now) {
  const focusedAt = new WeakMap<W, number>()

  return {
    /** A window never seen focusing is not inside any grace period. */
    msSinceFocus: (win: null | undefined | W) => {
      const at = win ? focusedAt.get(win) : undefined

      return at === undefined ? Number.POSITIVE_INFINITY : now() - at
    },
    noteFocus: (win: W) => {
      focusedAt.set(win, now())
    }
  }
}
