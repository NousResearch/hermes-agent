/**
 * Per-window ownership of a native key the renderer may also want (F11, F12).
 *
 * Chromium claims a few keys in the main process before the renderer can see
 * them, so the window's `before-input-event` handler normally consumes them.
 * The renderer is the only side that knows whether a user keybind, keybind
 * recording, or a focused surface owns the key there; it publishes that fact
 * over IPC and the main process leaves the key alone for that window only.
 *
 * Ownership is keyed by `webContents.id`, so each window (main, HUD, a
 * session window) decides for itself, and an entry dies with its contents.
 */

/** The subset of Electron's `ipcMain` the bridge subscribes to. */
export interface ShortcutOwnershipIpc {
  on(channel: string, listener: (event: { sender: { id: number } }, active: unknown) => void): void
}

/** The subset of Electron's `app` the bridge subscribes to. */
export interface ShortcutOwnershipApp {
  on(
    event: 'web-contents-created',
    listener: (event: unknown, contents: { id: number; once(event: 'destroyed', listener: () => void): void }) => void
  ): void
}

/**
 * Mirror `channel`'s boolean payload into `windows`: the sender's webContents
 * id is present while the renderer owns the key, absent otherwise. A window
 * that goes away never sends a release, so its entry is dropped on destroy.
 */
export function registerWindowShortcutOwnership(
  ipcMain: ShortcutOwnershipIpc,
  app: ShortcutOwnershipApp,
  windows: Set<number>,
  channel: string
): void {
  ipcMain.on(channel, (event, active) => {
    if (active) {
      windows.add(event.sender.id)
    } else {
      windows.delete(event.sender.id)
    }
  })

  app.on('web-contents-created', (_event, contents) => {
    contents.once('destroyed', () => windows.delete(contents.id))
  })
}
