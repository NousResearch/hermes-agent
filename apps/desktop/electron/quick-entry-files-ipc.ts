// Electron half of Quick Entry file staging: IPC bound to the Quick Entry
// renderer only. The decisions live in quick-entry-files.ts.

import fs from 'node:fs'

import { ipcMain } from 'electron'
import type { BrowserWindow, IpcMainInvokeEvent, WebContents } from 'electron'

import { createQuickEntryFileStage } from './quick-entry-files'

export function installQuickEntryFiles(isQuickEntrySender: (sender: WebContents) => boolean) {
  const files = createQuickEntryFileStage({
    stat: file => fs.promises.stat(file).then(stat => ({ isFile: stat.isFile() }))
  })

  const handle = (name: string, callback: (owner: number, value: unknown) => unknown) =>
    ipcMain.handle(`hermes:quick-entry:${name}`, (event: IpcMainInvokeEvent, value: unknown) => {
      if (!isQuickEntrySender(event.sender) || event.senderFrame !== event.sender.mainFrame) {
        if (name === 'release-file') {
          return
        }
        throw new Error('File staging request from outside Quick Entry')
      }

      return callback(event.sender.id, value)
    })

  handle('stage-file', (owner, file) => files.stage(owner, file))
  handle('release-file', (owner, id) => files.release(owner, id))

  return {
    claim: files.claim,
    bind(win: BrowserWindow) {
      const owner = win.webContents.id
      const clear = () => files.clear(owner)
      // Not on hide: a draft retained across a hide (a send still pending
      // whose refusal arrives later) keeps its chips, and those must stay
      // sendable. The renderer releases every handle it drops (dismiss,
      // removal, success); a dead or closed renderer loses them all here.
      win.webContents.on('render-process-gone', clear)
      win.webContents.once('destroyed', clear)
    }
  }
}
