// Preload for the preview pane's `<webview>` guests. main.ts installs this
// file via `will-attach-webview` on the preview partition family only
// (see `installPreviewGuestPreload`), so no other webview inherits it. It runs
// in the page's frames too (`applyPreviewGuestAttachPrefs`), except blank ones the page fills
// itself and ones where scripts are off.
//
// The guest runs with contextIsolation, so this preload shares the guest's
// DOM but not its JavaScript world, and exposes nothing to it. One thing is
// corrected in there: what a page reads about its camera and microphone
// permission (preview-guest-capture-status.ts), and `window.print` asks the
// app (preview-guest-keys.ts). What a page
// may open is decided in the main process (preview-guest-popups.ts); this side
// reports which frame a real press landed in, remembers which fields were
// password boxes (preview-guest-passwords.ts), and hands over a
// Ctrl/Cmd+Shift-clicked link, whose URL the host admits and routes through
// the audited `hermes:openExternal` channel.

import { removeAppBadge } from './preview-guest-badge'
import { CAPTURE_CHANGED_CHANNEL, CAPTURE_STATE_CHANNEL, type CaptureState, installCaptureStatus } from './preview-guest-capture-status'
import { GUEST_FIND_CHANNEL, GUEST_FIND_READY_CHANNEL, installGuestFind } from './preview-guest-find'
import { GUEST_PRESS_CHANNEL, GUEST_SPEND_CHANNEL } from './preview-guest-gesture'
import { GUEST_KEY_CHANNEL, GUEST_PRINT_CHANNEL, installGuestPrint } from './preview-guest-keys'
import { installGuestPasswords } from './preview-guest-passwords'
import { installGuestExternalHandoff, installGuestPressReport } from './preview-guest-preload'
import { GUEST_PRINT_PRESS_CHANNEL } from './preview-guest-print'
import { installGuestUserInput } from './preview-guest-user-input'
import { correctUserAgent } from './preview-user-agent'

const { contextBridge, ipcRenderer } = require('electron') as {
  contextBridge: Parameters<typeof correctUserAgent>[0]
  ipcRenderer: {
    invoke(channel: string, ...args: unknown[]): Promise<unknown>
    on(channel: string, listener: () => void): void
    send(channel: string, ...args: unknown[]): void
    sendSync(channel: string, ...args: unknown[]): unknown
    sendToHost(channel: string, ...args: unknown[]): void
  }
}

function installInFrame(): void {
  installCaptureStatus(contextBridge, {
    // The site itself can switch a device off for a frame (Permissions-Policy); main does not see that.
    ask: async name =>
      (document as { featurePolicy?: { allowsFeature(name: string): boolean } }).featurePolicy?.allowsFeature(name) === false
        ? 'denied'
        : ((await ipcRenderer.invoke(CAPTURE_STATE_CHANNEL, name)) as CaptureState),
    onChanged: listener => ipcRenderer.on(CAPTURE_CHANGED_CHANNEL, () => listener())
  })

  installGuestPressReport({
    addEventListener: (type, listener, capture) =>
      window.addEventListener(type, listener as unknown as EventListener, capture),
    report: (...press) => ipcRenderer.send(GUEST_PRESS_CHANNEL, ...press)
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
  installGuestPrint(contextBridge, (isPart, isHandler) => {
    const asker = ipcRenderer.sendSync(GUEST_PRINT_PRESS_CHANNEL, isHandler, isPart)

    if (asker) {
      ipcRenderer.sendToHost(GUEST_PRINT_CHANNEL, isPart, asker)
    }
  })
  installGuestFind(window, process.platform === 'darwin', {
    openFindBar: () => ipcRenderer.send(GUEST_FIND_CHANNEL),
    sendKey: key => ipcRenderer.send(GUEST_KEY_CHANNEL, key)
  })
  ipcRenderer.send(GUEST_FIND_READY_CHANNEL)
}

// The same file is the preload of the partition's service workers, which have no document.
if (typeof document === 'undefined') {
  correctUserAgent(contextBridge)
  removeAppBadge(contextBridge)
} else {
  installInFrame()
}
