// Electron half of the Quick Entry window picker: the IPC surface, bound to
// the Quick Entry renderer only. The decisions live in quick-entry-window-picker.ts.

import { BrowserWindow, desktopCapturer, ipcMain, nativeImage, screen, systemPreferences } from 'electron'
import type { IpcMainInvokeEvent, WebContents } from 'electron'

import { createScreenshotCapture } from './command-screenshot-capture'
import { quickEntryWindowBounds } from './quick-entry'
import { createQuickEntryWindowPicker } from './quick-entry-window-picker'
import { enumerateWindowsFrontToBack } from './window-below'
import { readX11Windows } from './x11-windows'

// macOS shows other apps' titles and pixels only with Screen Recording; never
// prompt for it here. Elsewhere titles and window capture need no grant.
const hasScreenPermission = () =>
  process.platform !== 'darwin' || systemPreferences.getMediaAccessStatus('screen') === 'granted'

// While a region is being selected the composer grows to this, clamped to the
// display it is on; leaving region mode puts it back to the composer size.
const REGION_WINDOW = { height: 640, width: 960 }
const REGION_WINDOW_MARGIN = 24

const decode = (png: Uint8Array) => nativeImage.createFromBuffer(Buffer.from(png))

function setRegionMode(win: BrowserWindow, on: boolean) {
  const { workArea } = screen.getDisplayMatching(win.getBounds())

  if (!on) {
    win.setBounds(quickEntryWindowBounds(workArea))

    return
  }

  const width = Math.min(REGION_WINDOW.width, workArea.width - REGION_WINDOW_MARGIN * 2)
  const height = Math.min(REGION_WINDOW.height, workArea.height - REGION_WINDOW_MARGIN * 2)
  win.setBounds({
    height,
    width,
    x: Math.round(workArea.x + (workArea.width - width) / 2),
    y: Math.round(workArea.y + (workArea.height - height) / 2)
  })
}

export function installQuickEntryWindowPicker(
  isQuickEntrySender: (sender: WebContents) => boolean,
  writeImage: (png: Buffer) => Promise<string>
) {
  const picker = createQuickEntryWindowPicker({
    capture: createScreenshotCapture({
      getSources: options => desktopCapturer.getSources(options),
      hasScreenPermission
    }),
    crop: (png, rect) => {
      const image = decode(png)

      return image.isEmpty() ? null : image.crop(rect).toPNG()
    },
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
    preview: (png, maxHeight = 96) => {
      const image = decode(png)

      return image.resize({ height: Math.min(maxHeight, image.getSize().height || maxHeight) }).toDataURL()
    },
    save: png => writeImage(Buffer.from(png)).catch(() => ''),
    selfPid: process.pid,
    size: png => {
      const image = decode(png)

      return image.isEmpty() ? null : image.getSize()
    }
  })

  const handle = (name: string, callback: (owner: number, value: unknown, event: IpcMainInvokeEvent) => unknown) =>
    ipcMain.handle(`hermes:quick-entry:${name}`, (event: IpcMainInvokeEvent, value: unknown) => {
      if (!isQuickEntrySender(event.sender) || event.senderFrame !== event.sender.mainFrame) {
        if (name === 'release-window' || name === 'region-mode') {
          return
        }
        throw new Error('Window picker request from outside Quick Entry')
      }

      return callback(event.sender.id, value, event)
    })

  handle('windows', owner => picker.list(owner))
  handle('capture-window', (owner, choiceId) => picker.capture(owner, choiceId))
  handle('release-window', (owner, attachmentId) => picker.release(owner, attachmentId))
  handle('inspect-window', (owner, attachmentId) => picker.inspect(owner, attachmentId))
  handle('crop-window', (owner, request) => {
    const { attachmentId, region } = (request ?? {}) as { attachmentId?: unknown; region?: unknown }

    return picker.crop(owner, attachmentId, region)
  })
  handle('region-mode', (_owner, on, event) => {
    const win = BrowserWindow.fromWebContents(event.sender)

    if (win && !win.isDestroyed()) {
      setRegionMode(win, on === true)
    }
  })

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
