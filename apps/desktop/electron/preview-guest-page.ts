/**
 * What every prompt raised for an in-app Browser page shares: which site is on
 * screen, and the moments that page goes away and takes its question with it.
 */

import type { WebContents } from 'electron'

export function parseHttp(url: string): null | URL {
  const parsed = URL.parse(url)

  return parsed && /^https?:$/.test(parsed.protocol) ? parsed : null
}

/** The committed page, the one on screen. `getURL()` may already name one that is still loading. */
export function shownOrigin(guest: WebContents): string | undefined {
  return parseHttp(guest.mainFrame.url)?.origin
}

export interface GuestPageChanges {
  /** Another page is on screen, the error page of a failed load included. */
  arrived: () => void
  /** The page's process or its tab is gone. */
  gone: () => void
  /** A load of another page began; it may still be cancelled, and the page stays then. */
  leaving: () => void
}

export function watchGuestPage(guest: WebContents, { arrived, gone, leaving }: GuestPageChanges): void {
  guest.on('did-start-navigation', details => {
    if (details.isMainFrame && !details.isSameDocument) {
      leaving()
    }
  })
  guest.on('did-navigate', arrived)
  guest.on('did-fail-load', (_event, code, _description, _url, isMainFrame) => {
    // An aborted load (-3) leaves the page on screen where it was.
    if (isMainFrame && code !== -3) {
      arrived()
    }
  })
  guest.on('render-process-gone', gone)
  guest.once('destroyed', gone)
}
