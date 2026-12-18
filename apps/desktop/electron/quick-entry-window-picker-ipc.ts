// Electron half of the Quick Entry window picker: the IPC surface, bound to
// the Quick Entry renderer only. The decisions live in quick-entry-window-picker.ts.

import { desktopCapturer, ipcMain, nativeImage, systemPreferences } from 'electron'
import type { BrowserWindow, IpcMainInvokeEvent, WebContents } from 'electron'

import type { createQuickEntryWindowPicker } from './quick-entry-window-picker'

type WindowPickerInstance = ReturnType<typeof createQuickEntryWindowPicker>

// macOS shows other apps' titles and pixels only with Screen Recording; never
// prompt for it here. Elsewhere titles and window capture need no grant.
const hasScreenPermission = () =>
  process.platform !== 'darwin' || systemPreferences.getMediaAccessStatus('screen') === 'granted'

export function installQuickEntryWindowPicker(
  isQuickEntrySender: (sender: WebContents) => boolean,
  writeImage: (png: Buffer) => Promise<string>
) {
  let loadedPicker: WindowPickerInstance | null = null
  let pickerPromise: Promise<WindowPickerInstance> | null = null

  const ensurePicker = (): Promise<WindowPickerInstance> => {
    if (loadedPicker) {
      return Promise.resolve(loadedPicker)
    }

    pickerPromise ??= Promise.all([
      import('./command-screenshot-capture'),
      import('./quick-entry-window-picker'),
      import('./window-below')
    ]).then(([{ createScreenshotCapture }, { createQuickEntryWindowPicker }, { enumerateWindowsFrontToBack }]) => {
      const instance = createQuickEntryWindowPicker({
        capture: createScreenshotCapture({
          getSources: options => desktopCapturer.getSources(options),
          hasScreenPermission
        }),
        enumerate: async () => {
          if (!hasScreenPermission()) {
            return { reason: 'screen-permission' }
          }

          // desktopCapturer matches X ids, not Hyprland compositor addresses.
          if (process.platform === 'linux') {
            const { readX11Windows } = await import('./x11-windows')

            return (await readX11Windows()) ?? { reason: 'x11-unavailable' }
          }

          return enumerateWindowsFrontToBack(process.pid, true)
        },
        preview: png => nativeImage.createFromBuffer(Buffer.from(png)).resize({ height: 96 }).toDataURL(),
        save: png => writeImage(Buffer.from(png)).catch(() => ''),
        selfPid: process.pid
      })

      loadedPicker = instance

      return instance
    })

    return pickerPromise
  }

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

  handle('windows', async owner => (await ensurePicker()).list(owner))
  handle('capture-window', async (owner, choiceId) => (await ensurePicker()).capture(owner, choiceId))
  handle('release-window', (owner, attachmentId) => loadedPicker?.release(owner, attachmentId))

  return {
    claim: (owner: number, ids: unknown): string[] => loadedPicker?.claim(owner, ids) ?? [],
    bind(win: BrowserWindow) {
      const owner = win.webContents.id
      const clear = () => loadedPicker?.clear(owner)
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
