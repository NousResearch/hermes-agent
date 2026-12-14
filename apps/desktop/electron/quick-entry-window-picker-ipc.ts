// Electron half of the Quick Entry window picker: the IPC surface, bound to
// the Quick Entry renderer only. The decisions live in quick-entry-window-picker.ts.

import { desktopCapturer, ipcMain, nativeImage, systemPreferences } from 'electron'
import type { IpcMainInvokeEvent, WebContents } from 'electron'

import { createScreenshotCapture } from './command-screenshot-capture'
import { createQuickEntryWindowPicker } from './quick-entry-window-picker'
import { enumerateWindowsFrontToBack } from './window-below'

// macOS shows other apps' titles and pixels only with Screen Recording; never
// prompt for it here. Elsewhere titles and window capture need no grant.
const hasScreenPermission = () =>
  process.platform !== 'darwin' || systemPreferences.getMediaAccessStatus('screen') === 'granted'

export function installQuickEntryWindowPicker({
  isQuickEntrySender,
  writeImage
}: {
  isQuickEntrySender(sender: WebContents): boolean
  writeImage(png: Buffer): Promise<string>
}) {
  const picker = createQuickEntryWindowPicker({
    capture: createScreenshotCapture({ getSources: options => desktopCapturer.getSources(options), hasScreenPermission }),
    enumerate: () => enumerateWindowsFrontToBack(process.pid, hasScreenPermission()),
    preview: png => nativeImage.createFromBuffer(Buffer.from(png)).resize({ height: 96 }).toDataURL(),
    save: png => writeImage(Buffer.from(png)).catch(() => ''),
    selfPid: process.pid
  })

  const handle = (name: string, callback: (owner: number, value: unknown) => unknown) =>
    ipcMain.handle(`hermes:quick-entry:${name}`, (event: IpcMainInvokeEvent, value: unknown) => {
      if (!isQuickEntrySender(event.sender)) {
        throw new Error('Window picker request from outside Quick Entry')
      }

      return callback(event.sender.id, value)
    })

  handle('windows', owner => picker.list(owner))
  handle('capture-window', (owner, choiceId) => picker.capture(owner, choiceId))
  handle('release-window', (owner, attachmentId) => picker.release(owner, attachmentId))

  return picker
}
