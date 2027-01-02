import { type RefObject, useEffect } from 'react'

import { openExternalLink } from '@/lib/external-link'
import { openTabFromPage, pageIsInFront } from '@/store/preview-page-tab'

interface GuestElement {
  getWebContentsId?: () => number
}

/** Answer for this pane's page when it opens a tab or a popup. The main process already checked the
 *  click and the address (electron/preview-guest-popups.ts); every pane hears it, its own guest answers. */
export function usePreviewGuestTabs(webviewRef: RefObject<GuestElement | null>, tabId: string | undefined): void {
  useEffect(() => {
    const isOwn = (guestId: number) => {
      try {
        return webviewRef.current?.getWebContentsId?.() === guestId
      } catch {
        // Electron throws until the guest is attached, and such a guest asked for nothing.
        return false
      }
    }

    const stopTabs = window.hermesDesktop?.onPreviewGuestOpenTab?.(({ guestId, url }) => {
      if (isOwn(guestId) && !openTabFromPage(tabId, url)) {
        openExternalLink(url)
      }
    })

    const stopPopups = window.hermesDesktop?.onPreviewGuestPopup?.(guestId => isOwn(guestId) && pageIsInFront(tabId))

    return () => {
      stopTabs?.()
      stopPopups?.()
    }
  }, [tabId, webviewRef])
}
