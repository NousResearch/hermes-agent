import fs from 'node:fs'
import path from 'node:path'

import type { BrowserWindow } from 'electron'

import { isAppSized } from './window-growth'
import { debounce, sanitizeWindowState } from './window-state'

interface Options {
  filePath: string
  getWindow: () => BrowserWindow | null
  onError: (error: unknown) => void
  writeFile: (filePath: string, data: string) => void
}

/** Main-window geometry persistence (window-state.json). */
export function createMainWindowState({ filePath, getWindow, onError, writeFile }: Options) {
  // Windows booted into the tray that still owe their saved maximize.
  const maximizeOnFirstShow = new WeakSet<BrowserWindow>()

  function read() {
    try {
      return sanitizeWindowState(JSON.parse(fs.readFileSync(filePath, 'utf8')))
    } catch {
      return null
    }
  }

  // Persist the window's restored (non-maximized) bounds plus its maximized flag.
  // getNormalBounds() keeps the pre-maximize size, so un-maximizing next session
  // lands back where the user actually sized the window. While fullscreen,
  // getNormalBounds() reports the fullscreen bounds with isMaximized=false — the
  // broken transition behind #94319 — so record that provenance and let recovery
  // on the next launch recognize the snapshot instead of guessing from geometry.
  function persist() {
    const win = getWindow()

    if (!win || win.isDestroyed() || win.isMinimized() || isAppSized(win)) {
      return
    }

    // Its saved maximized flag is not applied yet; persisting now would lose it.
    if (maximizeOnFirstShow.has(win)) {
      return
    }

    try {
      const { x, y, width, height } = win.getNormalBounds()
      fs.mkdirSync(path.dirname(filePath), { recursive: true })
      writeFile(
        filePath,
        JSON.stringify(
          {
            x,
            y,
            width,
            height,
            isMaximized: win.isMaximized(),
            boundsCapturedFullScreen: win.isFullScreen()
          },
          null,
          2
        )
      )
    } catch (error) {
      onError(error)
    }
  }

  // maximize() also shows the window, so a hidden boot waits for the first real show.
  function restoreMaximized(win: BrowserWindow, startHidden: boolean) {
    if (!startHidden) {
      win.maximize()

      return
    }

    maximizeOnFirstShow.add(win)
    win.once('show', () => {
      maximizeOnFirstShow.delete(win)
      win.maximize()
    })
  }

  // move/resize fire many times mid-drag; debounce to one write.
  return { read, restoreMaximized, schedulePersist: debounce(persist, 250) }
}
