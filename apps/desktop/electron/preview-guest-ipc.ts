import { BrowserWindow, ipcMain, webContents } from 'electron'

import { notePreviewNavClaim } from './browser-nav-gestures'
import { readPreviewGuestFrame } from './preview-guest-frames'
import { notePreviewGuestHidden } from './preview-guest-offscreen'
import {
  beginPreviewGuestActivity,
  endPreviewGuestActivity,
  executePreviewGuestScript
} from './preview-guest-throttle'

export function registerPreviewGuestIpc(holdWindow: (owner: BrowserWindow) => () => void): void {
  // Kept-alive, off-screen pages must not receive focused-guest gestures.
  ipcMain.on('hermes:preview-guest-hidden', (event, payload) => {
    notePreviewGuestHidden(event.sender, webContents.fromId(Number(payload?.webContentsId)), Boolean(payload?.hidden))
  })

  // A macOS swipe focused on the app's own chrome: the renderer reports whether a focused preview
  // pane took it. An unclaimed swipe walks the swiped window's history in main.
  ipcMain.on('hermes:preview-nav-result', (event, requestId, claimed) => {
    if (Number.isSafeInteger(requestId)) {
      notePreviewNavClaim(event.sender, requestId as number, claimed === true)
    }
  })

  ipcMain.handle('hermes:preview-guest-activity:begin', (event, webContentsId: unknown) => {
    if (!Number.isSafeInteger(webContentsId)) {
      throw new Error('Invalid preview guest')
    }

    const owner = BrowserWindow.fromWebContents(event.sender)

    if (!owner) {
      throw new Error('Preview owner window is unavailable')
    }

    return beginPreviewGuestActivity(
      event.sender,
      webContents.fromId(webContentsId as number) ?? undefined,
      () => holdWindow(owner)
    )
  })

  ipcMain.handle('hermes:preview-guest-activity:end', (event, token: unknown) => {
    if (Number.isSafeInteger(token)) {
      endPreviewGuestActivity(event.sender, token as number)
    }
  })

  ipcMain.handle('hermes:preview-guest-activity:script', (event, token: unknown, code: unknown) => {
    if (!Number.isSafeInteger(token) || typeof code !== 'string') {
      throw new Error('Invalid preview script request')
    }

    return executePreviewGuestScript(event.sender, token as number, code)
  })

  ipcMain.handle('hermes:preview-guest-frame:read', (event, webContentsId: unknown, steps: unknown, code: unknown) =>
    readPreviewGuestFrame(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, steps, code)
  )
}
