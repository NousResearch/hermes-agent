/**
 * Find inside one Browser page (`<webview>`): Electron's own `findInPage` on
 * that guest, so the chat beside it is never counted.
 *
 * The renderer's walker (find-in-page-scope.ts) cannot see into a guest, which
 * is another process. Results arrive as events, so callers hear them through
 * `onResult` instead of a return value.
 */

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'

import type { ScopedFindResult } from './find-in-page-scope'

interface FindWebview extends HTMLElement {
  findInPage: (text: string, options: { findNext: boolean; forward: boolean }) => number
  stopFindInPage: (action: 'clearSelection' | 'keepSelection') => void
}

interface FoundInPageEvent extends Event {
  result?: { activeMatchOrdinal?: number; finalUpdate?: boolean; matches?: number; requestId?: number }
}

export interface GuestFind {
  element: HTMLElement
  find: (query: string) => void
  release: () => void
  step: (forward: boolean) => void
}

/** The page the user is typing in, when it can be searched. */
export function focusedFindGuest(): HTMLElement | null {
  const focused = document.activeElement

  return focused?.tagName === 'WEBVIEW' && typeof (focused as FindWebview).findInPage === 'function'
    ? (focused as FindWebview)
    : null
}

export function startGuestFind(
  element: HTMLElement,
  listener: { onGone: () => void; onResult: (result: ScopedFindResult) => void }
): GuestFind {
  const webview = element as FindWebview
  const lifetime = new AbortController()
  const { signal } = lifetime
  let query = ''
  let request = 0

  // Electron refuses these calls while a guest is being torn down.
  const attempt = (run: () => void) => {
    try {
      run()
    } catch {
      listener.onGone()
    }
  }

  const search = (options: { findNext: boolean; forward: boolean }) =>
    attempt(() => {
      request = webview.findInPage(query, options)
    })

  webview.addEventListener(
    'found-in-page',
    event => {
      const { result } = event as FoundInPageEvent

      // Chromium counts in steps; only the last update of the newest search is the answer.
      if (query && result?.finalUpdate && result.requestId === request) {
        listener.onResult({ activeOrdinal: result.activeMatchOrdinal ?? 0, count: result.matches ?? 0 })
      }
    },
    { signal }
  )

  // Another page, a closed tab or a tab switch ends the search, as in a browser.
  webview.addEventListener('did-navigate', () => listener.onGone(), { signal })

  const observer = new MutationObserver(() => {
    if (!webview.isConnected || isElementInHiddenPane(webview)) {
      listener.onGone()
    }
  })

  observer.observe(document.body, {
    attributeFilter: ['data-pane-hidden'],
    attributes: true,
    childList: true,
    subtree: true
  })

  return {
    element,
    find: next => {
      query = next

      if (query) {
        // Electron's `findNext: true` starts a new search; false steps the current one.
        search({ findNext: true, forward: true })
      } else {
        attempt(() => webview.stopFindInPage('clearSelection'))
      }
    },
    release: () => {
      lifetime.abort()
      observer.disconnect()

      try {
        // Leaves the match selected, so the reader keeps their place.
        webview.stopFindInPage('keepSelection')
      } catch {
        // The page is gone, and its highlights with it.
      }
    },
    step: forward => search({ findNext: false, forward })
  }
}
