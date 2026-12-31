/**
 * A sign-in popup is a bare window: nothing in it can ask for an HTTP password or explain a refused
 * certificate. When the page itself needs either, it moves to a Browser tab, which can do both.
 */

import type { WebContents } from 'electron'

import { isCertificateError } from './preview-certificate-policy'

/** Call `move` with the page's address, once, when the popup cannot go on by itself. */
export function watchPopupHandover(popup: WebContents, move: (url: string) => void): void {
  let moved = false
  let opening = ''

  const handOver = (url: string) => {
    if (!moved) {
      moved = true
      move(url)
    }
  }

  const note = (details: { isMainFrame: boolean; isSameDocument: boolean; url: string }) => {
    if (details.isMainFrame && !details.isSameDocument) {
      opening = details.url
    }
  }

  popup.on('did-start-navigation', note)
  popup.on('did-redirect-navigation', note)
  // A frame's own document counts as a navigation too, and must not move the page around it.
  popup.on('login', (_event, details, { isProxy }) => {
    if (!isProxy && details.isRequestForNavigation && sameAddress(details.url, opening)) {
      handOver(opening)
    }
  })
  popup.on('did-fail-load', (_event, _code, error, url, isMainFrame) => {
    if (isMainFrame && isCertificateError(error)) {
      handOver(url)
    }
  })
}

/** Chromium reports one request with and without its fragment and credentials. */
function sameAddress(a: string, b: string): boolean {
  const [left, right] = [a, b].map(url => URL.parse(url))

  return (
    Boolean(left && right) &&
    left!.origin + left!.pathname + left!.search === right!.origin + right!.pathname + right!.search
  )
}
