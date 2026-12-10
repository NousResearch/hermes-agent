export type WindowControlAction = 'close' | 'minimize' | 'set-always-on-top' | 'toggle-maximize'

/**
 * Windows, plain Linux and WSLg all draw their caption buttons in the renderer
 * (WindowControls, app/shell/window-controls.tsx): the app deliberately runs
 * without the OS overlay so Linux is uniform across window managers and Windows
 * keeps its DWM frame (shadow, rounded corners, Snap, resize borders).
 * macOS alone keeps the native traffic lights.
 */
export function customWindowControlsEnabled(platform: NodeJS.Platform = process.platform): boolean {
  return platform !== 'darwin'
}

interface ControllableWindow {
  close?: () => void
  focus?: () => void
  isDestroyed?: () => boolean
  isMaximized?: () => boolean
  maximize?: () => void
  minimize?: () => void
  setAlwaysOnTop?: (flag: boolean) => void
  unmaximize?: () => void
}

export function performWindowControl(win: ControllableWindow | null | undefined, action: string): boolean {
  if (!win || win.isDestroyed?.()) {
    return false
  }

  if (action === 'minimize' && win.minimize) {
    win.minimize()

    return true
  }

  if (action === 'toggle-maximize' && win.maximize && win.unmaximize) {
    if (win.isMaximized?.()) {
      win.unmaximize()
    } else {
      win.maximize()
    }

    // WSLg's RAIL host can keep pointer activation while dropping the keyboard
    // focus after a renderer-owned maximize/restore button invokes Electron.
    // Reassert the BrowserWindow immediately so typing and Ctrl+V continue to
    // reach the existing focused editor instead of requiring an app restart.
    win.focus?.()

    return true
  }

  if (action === 'close' && win.close) {
    win.close()

    return true
  }

  return false
}

export function windowControlState(win: ControllableWindow | null | undefined, customWindowControls: boolean) {
  return {
    customWindowControls,
    isMaximized: Boolean(win && !win.isDestroyed?.() && win.isMaximized?.())
  }
}

interface WindowControlIpc {
  on(
    channel: string,
    listener: (event: { sender: Electron.WebContents }, action: unknown, value?: unknown) => void
  ): unknown
}

// Registers the renderer → main channel that the Windows/Linux/WSLg window-control buttons
// send on. Kept here (not inline in main.ts) so the registration + dispatch is unit-testable
// without importing the electron entry module.
export function registerWindowControlIpc(
  ipcMain: WindowControlIpc,
  resolveWindow: (sender: Electron.WebContents) => ControllableWindow | null | undefined
): void {
  ipcMain.on('hermes:window-control', (event, action, value) => {
    const win = resolveWindow(event.sender)

    if (action === 'set-always-on-top') {
      // The renderer owns the PREFERENCE (it persists across windows and
      // relaunches); main only applies it to this one window.
      if (win && !win.isDestroyed?.() && win.setAlwaysOnTop) {
        win.setAlwaysOnTop(value === true)
      }

      return
    }

    performWindowControl(win, typeof action === 'string' ? action : '')
  })
}
