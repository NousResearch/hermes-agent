// Electron half of the Quick Entry window picker: the IPC surface, bound to
// the Quick Entry renderer only. The decisions live in quick-entry-window-picker.ts.

import { desktopCapturer, ipcMain, nativeImage, systemPreferences } from 'electron'
import type { BrowserWindow, IpcMainInvokeEvent, WebContents } from 'electron'

import { createScreenshotCapture } from './command-screenshot-capture'
import { captureSelectedWindow } from './quick-entry-capture-win32'
import { createQuickEntryWindowPicker } from './quick-entry-window-picker'
import { enumerateWindowsFrontToBack } from './window-below'
import { readX11Windows } from './x11-windows'

// macOS shows other apps' titles and pixels only with Screen Recording; never
// prompt for it here. Elsewhere titles and window capture need no grant.
const hasScreenPermission = () =>
  process.platform !== 'darwin' || systemPreferences.getMediaAccessStatus('screen') === 'granted'

export function installQuickEntryWindowPicker(
  isQuickEntrySender: (sender: WebContents) => boolean,
  writeImage: (png: Buffer) => Promise<string>,
  log: (line: string) => void
) {
  const onFailure = (cause: string) => log(`[quick-entry] window not attached: ${cause}`)

  const picker = createQuickEntryWindowPicker({
    capture: createScreenshotCapture(
      process.platform === 'win32'
        ? { captureWindow: captureSelectedWindow, hasScreenPermission, onFailure }
        : { getSources: options => desktopCapturer.getSources(options), hasScreenPermission, onFailure }
    ),
    enumerate: async () => {
      if (!hasScreenPermission()) {
        return { reason: 'screen-permission' }
      }

      // desktopCapturer matches X ids, not Hyprland compositor addresses.
      if (process.platform === 'linux') {
        return (await readX11Windows()) ?? { reason: 'x11-unavailable' }
      }

      return enumerateWindowsFrontToBack(process.pid, true)
    },
    preview: png => nativeImage.createFromBuffer(Buffer.from(png)).resize({ height: 96 }).toDataURL(),
    save: png => writeImage(Buffer.from(png)).catch(() => ''),
    selfPid: process.pid,
    onFailure
  })

  const handle = (name: string, callback: (owner: number, value: unknown) => unknown) =>
    ipcMain.handle(`hermes:quick-entry:${name}`, (event: IpcMainInvokeEvent, value: unknown) => {
      if (!isQuickEntrySender(event.sender) || event.senderFrame !== event.sender.mainFrame) {
        if (name === 'release-window') {
          return
        }
        throw new Error('Window picker request from outside Quick Entry')
      }

      return callback(event.sender.id, value)
    })

  handle('windows', owner => picker.list(owner))
  handle('capture-window', (owner, choiceId) => picker.capture(owner, choiceId))
  handle('release-window', (owner, attachmentId) => picker.release(owner, attachmentId))

  return {
    claim: picker.claim,
    bind(win: BrowserWindow) {
      const owner = win.webContents.id
      const clear = () => picker.clear(owner)
      win.on('hide', clear)
      win.webContents.on('did-start-navigation', details => {
        if (details.isMainFrame && !details.isSameDocument) {
          clear()
        }
      })
      win.webContents.on('render-process-gone', clear)
      win.webContents.once('destroyed', clear)
    }
  }
}
