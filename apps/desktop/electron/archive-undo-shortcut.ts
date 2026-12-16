import { app, BrowserWindow, ipcMain, type WebContents } from 'electron'

// macOS's Edit menu used to own ⌘Z through `role: 'undo'`, whose accelerator
// fires before the page sees the key. This module takes that menu item over:
// the renderer says when its focus-aware archive undo should claim the chord,
// and every other ⌘Z falls through to the native editing command (text undo).
//
// Keyed by webContents so a secondary window's pending archive does not change
// what a focused text field in another window does with ⌘Z.
const archiveUndoWindows = new Set<number>()

/**
 * Wire the IPC claim and per-window key listener. Called from main once startup
 * has cleared its single-instance gate, NOT at module evaluation: the bundle
 * startup test supplies minimal Electron stubs and imports this module before
 * that gate, where `app.on` does not exist yet.
 */
export function registerArchiveUndoShortcut(): void {
  ipcMain.on('hermes:archiveUndoShortcutActive', (event, active) => {
    if (active) {
      archiveUndoWindows.add(event.sender.id)
    } else {
      archiveUndoWindows.delete(event.sender.id)
    }
  })
  app.on('web-contents-created', (_event, contents) => installArchiveUndoShortcut(contents))
}

function requestArchiveUndo(contents: WebContents): void {
  contents.send('hermes:undo-shortcut')
}

/** Watch one renderer for the archive's ⌘Z claim. Registered per webContents so
 *  the handler disappears with the window that owns it. */
export function installArchiveUndoShortcut(contents: WebContents): void {
  contents.once('destroyed', () => archiveUndoWindows.delete(contents.id))

  contents.on('before-input-event', (event, input) => {
    // Windows and Linux never had the menu accelerator conflict: their page
    // keybind already receives Ctrl+Z directly.
    if (process.platform !== 'darwin') {
      return
    }

    if (input.type !== 'keyDown' || !input.meta || input.alt || input.shift || input.control) {
      return
    }

    if (input.key.toLowerCase() !== 'z' || !archiveUndoWindows.has(contents.id)) {
      return
    }

    event.preventDefault()
    contents.send('hermes:undo-shortcut')
  })
}

/** Edit → Undo. Runs the pending archive restore when the focused renderer
 *  claims the chord, otherwise the native editing command (text undo). */
export function requestUndo(): void {
  const contents = BrowserWindow.getFocusedWindow()?.webContents

  if (!contents || contents.isDestroyed()) {
    return
  }

  if (archiveUndoWindows.has(contents.id)) {
    contents.send('hermes:undo-shortcut')

    return
  }

  contents.undo()
}

