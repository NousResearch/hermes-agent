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

  // The bound Quick Entry renderer, visible or not. A successful send hides the
  // window BEFORE its renderer hears the result and releases what it sent, so
  // a visibility-gated release was dropped and every send leaked its handles
  // until the per-window cap refused later drops.
  let bound: null | WebContents = null

  const handle = (
    name: string,
    allowed: (sender: WebContents) => boolean,
    callback: (owner: number, value: unknown) => unknown
  ) =>
    ipcMain.handle(`hermes:quick-entry:${name}`, (event: IpcMainInvokeEvent, value: unknown) => {
      if (!allowed(event.sender) || event.senderFrame !== event.sender.mainFrame) {
        if (name === 'release-file') {
          return
        }
        throw new Error('File staging request from outside Quick Entry')
      }

      return callback(event.sender.id, value)
    })

  handle('stage-file', isQuickEntrySender, (owner, file) => files.stage(owner, file))
  // Releasing only ever shrinks the sender's own handles, so it needs the
  // Quick Entry renderer, not a visible window.
  handle(
    'release-file',
    sender => sender === bound || isQuickEntrySender(sender),
    (owner, id) => files.release(owner, id)
  )

  return {
    claim: files.claim,
    bind(win: BrowserWindow) {
      bound = win.webContents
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
