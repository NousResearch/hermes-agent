import type { App, WebContents, WebPreferences } from 'electron'

import type { HostedArtifactGuests } from './hosted-artifact-guest'

export interface GuestAttachRules {
  /** The Browser's attach preferences for a guest on `partition`: its preload and file:// gate. */
  applyPreviewPrefs: (webPreferences: WebPreferences, partition: string) => void
  hostedArtifacts: Pick<HostedArtifactGuests, 'attach' | 'lock'>
  /** What an attached Browser guest gets: its popup rules and fullscreen tracking. */
  installPreviewGuest: (guest: WebContents, embedder: WebContents) => void
}

/**
 * Give the preview pane's `<webview>` guests a preload and a file:// gate (preview-file-scope.ts) — and ONLY
 * those guests. The pane's webview always carries a preview-family partition, so the partition is the
 * ownership key: a hosted artifact's guest (hosted-artifact-guest.ts) and any other webview that does not opt
 * into that partition gets no preload at all, not even one it names itself; web security stays on for every guest.
 *
 * What a guest page may open (tabs, sign-in popups) and the click that has to be behind it live in
 * preview-guest-popups.ts (GHSA-9f4c-93c8-jc8g).
 */
export function installGuestAttachRules(app: App, rules: GuestAttachRules) {
  app.on('web-contents-created', (_event, contents) => {
    if (contents.getType() !== 'window') {
      return
    }

    contents.on('will-attach-webview', (attachEvent, webPreferences, params) => {
      if (rules.hostedArtifacts.attach(attachEvent, webPreferences, params)) {
        return
      }

      rules.applyPreviewPrefs(webPreferences, params.partition)
    })
    contents.on('did-attach-webview', (_attachEvent, guest) => {
      // A hosted artifact's guest has its own rules, and none of the Browser's.
      if (rules.hostedArtifacts.lock(guest, contents)) {
        return
      }

      rules.installPreviewGuest(guest, contents)
    })
  })
}
