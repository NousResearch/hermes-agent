// Preload for the preview pane's `<webview>` guests. main.ts installs this
// file via `will-attach-webview` on the preview partition family only
// (see `installPreviewGuestPreload`), so no other webview inherits it. It runs
// in the page's frames too (`applyPreviewGuestAttachPrefs`), except blank ones the page fills
// itself and ones where scripts are off.
//
// The guest runs with contextIsolation, so this preload shares the guest's
// DOM but never its JavaScript world, and exposes nothing to it. What a page
// may open is decided in the main process (preview-guest-popups.ts); this side
// reports which frame a real press landed in, remembers which fields were
// password boxes (preview-guest-passwords.ts), and hands over a
// Ctrl/Cmd+Shift-clicked link, whose URL the host admits and routes through
// the audited `hermes:openExternal` channel.

import { GUEST_FIND_CHANNEL, GUEST_FIND_READY_CHANNEL, installGuestFind } from './preview-guest-find'
import { GUEST_PRESS_CHANNEL, GUEST_SPEND_CHANNEL } from './preview-guest-gesture'
import { installGuestPasswords } from './preview-guest-passwords'
import { installGuestExternalHandoff, installGuestPressReport } from './preview-guest-preload'
import { installGuestUserInput } from './preview-guest-user-input'
import { correctUserAgent } from './preview-user-agent'

const { contextBridge, ipcRenderer } = require('electron') as {
  contextBridge: Parameters<typeof correctUserAgent>[0]
  ipcRenderer: {
    send(channel: string, ...args: unknown[]): void
    sendSync(channel: string): unknown
    sendToHost(channel: string, ...args: unknown[]): void
  }
}

function installInFrame(): void {
  installGuestPressReport({
    addEventListener: (type, listener, capture) =>
      window.addEventListener(type, listener as unknown as EventListener, capture),
    report: (kind, at, link) => ipcRenderer.send(GUEST_PRESS_CHANNEL, kind, at, link)
  })

  installGuestExternalHandoff({
    addEventListener: (type, listener, capture) => window.addEventListener(type, listener, capture),
    sendToHost: (channel, ...args) => ipcRenderer.sendToHost(channel, ...args),
    spendPress: () => ipcRenderer.sendSync(GUEST_SPEND_CHANNEL) === true
  })

  // An event fires in the one frame it happened in, so a click in an embedded frame is the user
  // using this page too, and is reported once.
  installGuestUserInput({
    addEventListener: (type, listener, capture) => window.addEventListener(type, listener, capture),
    sendToHost: channel => ipcRenderer.sendToHost(channel)
  })

  installGuestPasswords(window)
  installGuestFind(window, process.platform === 'darwin', () => ipcRenderer.send(GUEST_FIND_CHANNEL))
  ipcRenderer.send(GUEST_FIND_READY_CHANNEL)
}

// The same file is the preload of the partition's service workers, which have no document.
if (typeof document === 'undefined') {
  correctUserAgent(contextBridge)
} else {
  installInFrame()
}
