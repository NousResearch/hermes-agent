// Electron wiring for Preview's optional uBlock Origin Lite: its windows, IPC and guest hookup.
// Kept out of main.ts; the behaviour lives in preview-ublock-runtime.ts.

import path from 'node:path'

import { app, BrowserWindow, webContents as electronWebContents, ipcMain, screen, session, type Session, type WebContents } from 'electron'

import { isPreviewGuestSession, PREVIEW_GUEST_PARTITION } from './preview-guest-throttle'
import { type PreviewUblockBrowserWindow, registerPreviewUblockIpc } from './preview-ublock-ipc'
import { createPreviewUblockRuntime, type PreviewUblockRuntime } from './preview-ublock-runtime'
import { runPreviewUblockSmoke } from './preview-ublock-smoke'

export interface PreviewUblockHost {
  /** Call at `did-attach-webview`: counts a Preview guest's blocked requests from its first one. */
  attachGuest(guest: WebContents, owner: WebContents): void
  /** Call at `will-attach-webview` with each Preview session, ahead of its first request. */
  attachSession(session: Session): void
  dispose(): void
  /** Loads a cached release before any window exists. Resolves false when the smoke run exits the app. */
  start(): Promise<boolean>
}

// The lists are changed on the extension's own pages, which report nothing: read them while one
// is up, and once more when it goes.
function followRulesets(contents: WebContents, getRuntime: () => PreviewUblockRuntime | null): void {
  const session = contents.session
  let timer: NodeJS.Timeout | null = null

  // The page can close mid-read: hold its session now, and let a dead-object throw reject.
  const page = { executeJavaScript: async (code: string) => contents.executeJavaScript(code), session }

  const stop = (): void => {
    if (timer) {
      clearInterval(timer)
      timer = null
      void getRuntime()?.refreshRulesets(session)
    }
  }

  contents.on('did-navigate', (_event, url) => {
    stop()

    if (url.startsWith('chrome-extension://')) {
      timer = setInterval(() => void getRuntime()?.readRulesets(page), 500)
    }
  })
  contents.once('destroyed', stop)
}

export function createPreviewUblockHost({
  log,
  openExternal
}: {
  log: (message: string) => void
  openExternal: (url: string) => unknown
}): PreviewUblockHost {
  let runtime: PreviewUblockRuntime | null = null

  registerPreviewUblockIpc({
    browserWindowFromWebContents: sender =>
      BrowserWindow.fromWebContents(sender as Electron.WebContents) as unknown as PreviewUblockBrowserWindow,
    getRuntime: () => runtime,
    ipcMain,
    webContentsFromId: webContentsId => electronWebContents.fromId(webContentsId) ?? null
  })

  const smoke = async (active: PreviewUblockRuntime, previewSession: Electron.Session): Promise<void> => {
    try {
      await runPreviewUblockSmoke(active, {
        createOwnerWindow: () => new BrowserWindow({ show: false, webPreferences: { webviewTag: true } }),
        findPopupWindow: ownerWindow =>
          BrowserWindow.getAllWindows().find(
            window => window !== ownerWindow && window.webContents.session === previewSession
          ) ?? null,
        getGuest: webContentsId => electronWebContents.fromId(webContentsId) ?? null,
        previewSession
      })
      console.log('uBlock Origin Lite smoke test passed')
      app.exit(0)
    } catch (error) {
      console.error(error)
      app.exit(1)
    }
  }

  return {
    attachGuest(guest, owner) {
      if (isPreviewGuestSession(guest.session)) {
        runtime?.registerGuest(guest.id, owner.id, guest)
        followRulesets(guest, () => runtime)
      }
    },
    attachSession(previewSession) {
      runtime?.attachSession(previewSession)
    },
    dispose() {
      void runtime?.dispose()
    },
    async start() {
      // Startup only reuses a verified local cache; an explicit Settings action is required for
      // network access.
      const previewSession = session.fromPartition(PREVIEW_GUEST_PARTITION)

      runtime = createPreviewUblockRuntime({
        createBootstrapWindow: target => {
          const window = new BrowserWindow({ show: false, webPreferences: { session: target } })

          return {
            destroy: () => window.destroy(),
            executeJavaScript: code => window.webContents.executeJavaScript(code),
            loadURL: url => window.loadURL(url)
          }
        },
        createPopupWindow: options => {
          const popup = new BrowserWindow({
            backgroundColor: '#ffffff',
            height: options.height,
            parent: options.parent as unknown as BrowserWindow,
            resizable: false,
            show: false,
            title: 'uBlock Origin Lite',
            webPreferences: { session: options.session as Electron.Session },
            width: options.width,
            x: options.x,
            y: options.y
          })

          followRulesets(popup.webContents, () => runtime)

          return popup
        },
        getOwnerWebContents: ownerWebContentsId => electronWebContents.fromId(ownerWebContentsId) ?? null,
        getPopupWorkArea: bounds => screen.getDisplayNearestPoint({ x: bounds.x, y: bounds.y }).workArea,
        getStateWindows: () => BrowserWindow.getAllWindows(),
        log,
        openExternal,
        previewSession,
        settingsPath: path.join(app.getPath('userData'), 'preview-ublock.json'),
        userDataPath: app.getPath('userData')
      })
      await runtime.initialize()

      if (process.env.HERMES_UBOL_SMOKE === '1') {
        await smoke(runtime, previewSession)

        return false
      }

      return true
    }
  }
}
