// Preload for the preview pane's `<webview>` guests. main.ts installs this
// file via `will-attach-webview` on the `persist:hermes-preview` partition
// only (see `installPreviewGuestPreload`), so no other webview inherits it.
//
// The guest runs with contextIsolation, so this preload shares the guest's
// DOM but never its JavaScript world. A preview page's `target="_blank"`
// anchors (Streamlit traceback's "Ask Google" / "Ask …" buttons —
// #112941) are intercepted here in the DOM's capture phase and handed to the
// host renderer via `sendToHost`; the host admits the scheme and routes the
// URL through the audited `hermes:openExternal` channel. A guest URL never
// becomes an Electron popup and this side never opens anything by itself.
//
// Deliberate scope: only trusted anchor clicks are forwarded. A page's direct
// `window.open` calls stay blocked (the webview has no `allowpopups`): hooking
// them would mean reaching into the guest's JS world, and this preload exposes
// nothing there.

import { installGuestExternalHandoff } from './preview-guest-preload'
import { correctServiceWorkerUserAgent } from './preview-user-agent'

const electron = require('electron') as {
  contextBridge: Parameters<typeof correctServiceWorkerUserAgent>[0]
  ipcRenderer: { sendToHost(channel: string, ...args: unknown[]): void }
}

// The same file is the preload of the partition's service workers, which have no document.
if (typeof document === 'undefined') {
  correctServiceWorkerUserAgent(electron.contextBridge)
} else {
  installGuestExternalHandoff({
    addEventListener: (type, listener, capture) => document.addEventListener(type, listener, capture),
    sendToHost: (channel, ...args) => electron.ipcRenderer.sendToHost(channel, ...args)
  })
}
