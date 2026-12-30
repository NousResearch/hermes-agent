/**
 * Turns a live Browser page's navigations into recent pages: only addresses
 * that really loaded, and only while the user, not the agent, is driving.
 */

import { notePageInput, userTouchedLast } from '@/lib/preview-touch'
import { recentPageUrl } from '@/lib/recent-page-url'
import { recordRecentPage, titleRecentPage } from '@/store/browser-recents'

/** Mirrors `GUEST_USER_INPUT_CHANNEL` in electron/preview-guest-user-input.ts. */
const USER_INPUT_CHANNEL = 'preview-user-input'

/** Notes each address a tab lands on; `profile` is read then, as a tab's owner can resolve late. */
export function visitRecorder(tabId: string, profile: () => string) {
  // What the tab last landed on: a reload, or a route set twice, is not another visit.
  let landed: null | string = null
  let kept: null | string = null

  return {
    land: (raw: string, title = '') => {
      const url = recentPageUrl(raw)

      if (url !== landed) {
        kept = url && userTouchedLast(tabId) ? recordRecentPage(profile(), url, title) : null
      }

      landed = url
    },
    miss: () => {
      landed = null
      kept = null
    },
    rename: (title: string) => {
      if (kept) {
        titleRecentPage(profile(), kept, title)
      }
    }
  }
}

type VisitedGuest = HTMLElement & { getTitle?: () => string }

export function watchVisitedPages(webview: VisitedGuest, tabId: string | undefined, profile: () => string): () => void {
  const lifetime = new AbortController()

  if (!tabId) {
    return () => undefined
  }

  const visits = visitRecorder(tabId, profile)
  const on = (type: string, run: (detail: Record<string, unknown>) => void) =>
    webview.addEventListener(type, event => run(event as unknown as Record<string, unknown>), { signal: lifetime.signal })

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
    if (isMainFrame !== false) {
      visits.land(String(url ?? ''), webview.getTitle?.())
    }
  })
  on('page-title-updated', ({ title }) => visits.rename(String(title ?? '')))

  return () => lifetime.abort()
}
