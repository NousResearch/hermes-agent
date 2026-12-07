import { BrowserWindow, ipcMain } from 'electron'

import { type ExternalOpenDeps, openExternalUrl, openObsidianNote } from './external-open'

export function registerExternalOpenIpc(deps: ExternalOpenDeps): void {
  ipcMain.handle('hermes:openExternal', async (_event, url: string) => {
    const result = await openExternalUrl(url, deps)

    if (result.ok === false && result.reason === 'invalid') {
      throw new Error('Invalid external URL')
    }
  })

  ipcMain.handle('hermes:openPreviewInBrowser', async (_event, url: string) => {
    const result = await openExternalUrl(url, deps)

    if (result.ok === false && result.reason === 'invalid') {
      throw new Error('Invalid preview URL')
    }
  })

  // Application navigation belongs to the Desktop main frame. Guest preview
  // clicks use the separate browser route and can never open Obsidian.
  ipcMain.handle('hermes:openObsidianNote', async (event, url: unknown) => {
    if (
      typeof url !== 'string' ||
      !BrowserWindow.fromWebContents(event.sender) ||
      !event.senderFrame ||
      event.senderFrame !== event.sender.mainFrame
    ) {
      return
    }

    await openObsidianNote(url, deps)
  })
}
