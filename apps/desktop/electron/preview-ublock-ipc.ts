import type { PreviewUblockPopupParent } from './preview-ublock-popup'
import type { PreviewUblockRuntime } from './preview-ublock-runtime'

export interface PreviewUblockIpcSender {
  id: number
}

interface PreviewUblockIpcEvent {
  sender: PreviewUblockIpcSender
}

interface PreviewUblockIpcMain {
  handle(channel: string, listener: (event: PreviewUblockIpcEvent, ...args: unknown[]) => unknown): void
}

export interface PreviewUblockBrowserWindow extends PreviewUblockPopupParent {}

export interface PreviewUblockIpcDependencies {
  browserWindowFromWebContents: (sender: PreviewUblockIpcSender) => PreviewUblockBrowserWindow | null
  getRuntime: () => PreviewUblockRuntime | null
  ipcMain: PreviewUblockIpcMain
}

export function registerPreviewUblockIpc({
  browserWindowFromWebContents,
  getRuntime,
  ipcMain
}: PreviewUblockIpcDependencies): void {
  ipcMain.handle('hermes:preview-ublock:get', async () => {
    const runtime = getRuntime()

    if (!runtime) {
      throw new Error('uBlock Origin Lite is not ready')
    }

    return runtime.getState()
  })

  ipcMain.handle('hermes:preview-ublock:open-popup', async event => {
    const parent = browserWindowFromWebContents(event.sender)
    const runtime = getRuntime()

    if (!parent || !runtime) {
      throw new Error('Preview uBlock popup could not be opened')
    }

    await runtime.openPopup(parent)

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
