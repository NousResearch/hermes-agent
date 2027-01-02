/**
 * Turns a live Browser page's navigations into recent pages: only addresses
 * that really loaded, and only while the user, not the agent, is driving.
 */

import { originalPageUrl } from '@/lib/preview-origin'
import { notePageInput, userTouchedLast } from '@/lib/preview-touch'
import { recentPageUrl } from '@/lib/recent-page-url'
import { recordRecentPage, titleRecentPage } from '@/store/browser-recents'

/** Mirrors `GUEST_USER_INPUT_CHANNEL` in electron/preview-guest-user-input.ts. */
export const USER_INPUT_CHANNEL = 'preview-user-input'

/** Notes each address a tab lands on, an SSH preview by its address on the remote; `owner` is read then, as it can resolve late. */
export function visitRecorder(tabId: string, owner: () => string) {
  // What the tab last landed on: a reload, or a route set twice, is not another visit.
  let landed: null | string = null
  let kept: null | string = null
  let failed = false

  return {
    /** Whether the document on screen is an error answer. */
    failed: () => failed,
    land: (raw: string, title = '') => {
      const url = recentPageUrl(originalPageUrl(raw))

      failed = false

      if (url !== landed || !kept) {
        kept = url && userTouchedLast(tabId) ? recordRecentPage(owner(), url, title) : null
      }

      landed = url
    },
    miss: () => {
      failed = true
      landed = null
      kept = null
    },
    rename: (title: string) => {
      if (kept) {
        titleRecentPage(owner(), kept, title)
      }
    }
  }
}

type VisitedGuest = HTMLElement & { getTitle?: () => string }

export function watchVisitedPages(webview: VisitedGuest, tabId: string | undefined, owner: () => string): () => void {
  const lifetime = new AbortController()

  if (!tabId) {
    return () => undefined
  }

  const visits = visitRecorder(tabId, owner)
  const on = (type: string, run: (detail: Record<string, unknown>) => void) =>
    webview.addEventListener(type, event => run(event as unknown as Record<string, unknown>), {
      signal: lifetime.signal
    })

  on('ipc-message', ({ channel }) => {
    if (channel === USER_INPUT_CHANNEL) {
      notePageInput(tabId)
    }
  })
  on('did-navigate', ({ httpResponseCode, url }) => {
    if (Number(httpResponseCode ?? 200) >= 400) {
      visits.miss()
    } else {
      visits.land(String(url ?? ''))
    }
  })
  on('did-navigate-in-page', ({ isMainFrame, url }) => {
    if (isMainFrame !== false && !visits.failed()) {
      visits.land(String(url ?? ''), webview.getTitle?.())
    }
  })
  on('page-title-updated', ({ title }) => visits.rename(String(title ?? '')))

  return () => lifetime.abort()
}
