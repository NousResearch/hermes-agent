import { app, BrowserWindow, session } from 'electron'

import { installPreviewFileScope } from './preview-file-scope'
import { trackGuestFullscreen } from './preview-guest-escape'
import { installPreviewGuestPopups } from './preview-guest-popups'
import { applyPreviewGuestAttachPrefs } from './preview-guest-throttle'
import type { PreviewUblockHost } from './preview-ublock-host'

interface PreviewGuestInstallDependencies {
  log: (message: string) => void
  openExternal: (url: string) => unknown
  preloadPath: string
  ublock: Pick<PreviewUblockHost, 'attachGuest' | 'attachSession'>
}

/**
 * Give the preview pane's `<webview>` guests a preload and a file:// gate (preview-file-scope.ts) — and ONLY
 * those guests. The pane's webview is the one `webview` tag in the app and it always carries a preview-family
 * partition, so the partition is the ownership key: any future webview that does not opt into that partition
 * gets no preload at all, not even one it names itself; web security stays on for every guest.
 *
 * What a guest page may open (tabs, sign-in popups) and the click that has to be behind it live in
 * preview-guest-popups.ts (GHSA-9f4c-93c8-jc8g).
 */
export function installPreviewGuestPreload({ log, openExternal, preloadPath, ublock }: PreviewGuestInstallDependencies) {
  app.on('web-contents-created', (_event, contents) => {
    if (contents.getType() !== 'window') {
      return
    }

    contents.on('will-attach-webview', (_attachEvent, webPreferences, params) => {
      applyPreviewGuestAttachPrefs(webPreferences, params.partition, preloadPath, p => {
        const previewSession = installPreviewFileScope(session.fromPartition(p))
        ublock.attachSession(previewSession)

        return previewSession
      })
    })
    contents.on('did-attach-webview', (_attachEvent, guest) => {
      installPreviewGuestPopups(guest, contents, { log, openExternal })
      ublock.attachGuest(guest, contents)
      trackGuestFullscreen(guest, BrowserWindow.fromWebContents(contents))
    })
  })
}
