import type { Session } from 'electron'

import type { PreviewUblockPopupParent } from './preview-ublock-popup'
import type { PreviewUblockRuntime } from './preview-ublock-runtime'

export interface PreviewUblockIpcSender {
  id: number
}

interface PreviewUblockIpcEvent {
  sender: PreviewUblockIpcSender
}

export interface PreviewUblockGuestWebContents {
  getType(): string
  hostWebContents: PreviewUblockIpcSender | null
  isDestroyed(): boolean
  session: Session
}

interface PreviewUblockIpcMain {
  handle(channel: string, listener: (event: PreviewUblockIpcEvent, ...args: unknown[]) => unknown): void
}

export interface PreviewUblockBrowserWindow extends PreviewUblockPopupParent {}

export interface PreviewUblockIpcDependencies {
  browserWindowFromWebContents: (sender: PreviewUblockIpcSender) => PreviewUblockBrowserWindow | null
  getRuntime: () => PreviewUblockRuntime | null
  ipcMain: PreviewUblockIpcMain
  webContentsFromId: (webContentsId: number) => PreviewUblockGuestWebContents | null
}

export function registerPreviewUblockIpc({
  browserWindowFromWebContents,
  getRuntime,
  ipcMain,
  webContentsFromId
}: PreviewUblockIpcDependencies): void {
  ipcMain.handle('hermes:preview-ublock:get', async () => {
    const runtime = getRuntime()

    if (!runtime) {
      throw new Error('uBlock Origin Lite is not ready')
    }

    return runtime.getState()
  })

  // The popup opens in the calling tab's session, so only a guest the caller embeds may name one.
  const guestSession = (sender: PreviewUblockIpcSender, webContentsId: unknown): Session => {
    const guest = Number.isInteger(webContentsId) ? webContentsFromId(webContentsId as number) : null

    if (!guest || guest.isDestroyed() || guest.getType() !== 'webview' || guest.hostWebContents !== sender) {
      throw new Error('Preview uBlock popup could not be opened')
    }

    return guest.session
  }

  ipcMain.handle('hermes:preview-ublock:open-popup', async (event, webContentsId) => {
    const parent = browserWindowFromWebContents(event.sender)
    const runtime = getRuntime()

    if (!parent || !runtime) {
      throw new Error('Preview uBlock popup could not be opened')
    }

    await runtime.openPopup(parent, guestSession(event.sender, webContentsId))

    return { ok: true }
  })

  ipcMain.handle('hermes:preview-ublock:set-enabled', async (_event, enabled) => {
    const runtime = getRuntime()

    if (!runtime) {
      throw new Error('uBlock Origin Lite is not ready')
    }

    return runtime.setEnabled(enabled === true)
  })
}
