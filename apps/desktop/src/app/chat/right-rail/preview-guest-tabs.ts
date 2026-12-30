import { type RefObject, useEffect } from 'react'

import { openExternalLink } from '@/lib/external-link'
import { openTabFromPage } from '@/store/preview-page-tab'

interface GuestElement {
  getWebContentsId?: () => number
}

/** Open the tabs this pane's page asks for. The main process already checked the click and the
 *  address (electron/preview-guest-popups.ts); every pane hears the request, its own guest answers. */
export function usePreviewGuestTabs(webviewRef: RefObject<GuestElement | null>, tabId: string | undefined): void {
  useEffect(
    () =>
      window.hermesDesktop?.onPreviewGuestOpenTab?.(({ guestId, url }) => {
        let own: number | undefined

        try {
          own = webviewRef.current?.getWebContentsId?.()
        } catch {
          // Electron throws until the guest is attached, and such a guest asked for nothing.
        }

        if (own === guestId && !openTabFromPage(tabId, url)) {
          openExternalLink(url)
        }
      }),
    [tabId, webviewRef]
  )
}
