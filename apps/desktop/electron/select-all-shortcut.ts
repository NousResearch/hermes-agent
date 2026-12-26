import { app, BrowserWindow, ipcMain, webContents } from 'electron'

// macOS's Edit menu owned ⌘A through `role: 'selectAll'`, a key equivalent that
// fires before the page sees the key, so a focused file preview could never
// scope Select All to its own body. The menu item now asks: a renderer claims
// the command while its focus sits in a preview body, and every other Select
// All runs the native editing command (fields, terminal, guests, DevTools).
//
// Keyed by webContents so one window's focused preview does not change what
// Select All does in another window.
const previewSelectAllWindows = new Set<number>()

/**
 * Wire the IPC claim. Called from main once startup has cleared its
 * single-instance gate, NOT at module evaluation: the bundle startup test
 * supplies minimal Electron stubs and imports this module before that gate.
 */
export function registerPreviewSelectAll(): void {
  ipcMain.on('hermes:previewSelectAllActive', (event, active) => {
    if (active) {
      previewSelectAllWindows.add(event.sender.id)
    } else {
      previewSelectAllWindows.delete(event.sender.id)
    }
  })
  app.on('web-contents-created', (_event, contents) =>
    contents.once('destroyed', () => previewSelectAllWindows.delete(contents.id))
  )
}

/** Edit → Select All (and its ⌘A / Ctrl+A accelerator). The focused preview
 *  body selects its own text when its renderer claims the command; anything
 *  else gets the native select-all of whatever has focus. */
export function requestSelectAll(): void {
  // The focused contents, not the window's: a focused <webview> guest or
  // DevTools keeps its own native select-all, as the menu role did.
  const contents = webContents.getFocusedWebContents() ?? BrowserWindow.getFocusedWindow()?.webContents

  if (!contents || contents.isDestroyed()) {
    return
  }

  if (previewSelectAllWindows.has(contents.id)) {
    contents.send('hermes:preview-select-all')

    return
  }

  contents.selectAll()
}
