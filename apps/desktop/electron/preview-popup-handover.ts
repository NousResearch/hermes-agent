/**
 * What a sign-in popup, a bare window, cannot ask by itself: an HTTP password, or whether to trust a
 * local site's certificate. The tab that opened it asks, while the popup's own request waits, so what a
 * form posted and `window.opener` both survive the answer.
 */

import type { WebContents } from 'electron'

import { isCertificateError } from './preview-certificate-policy'
import { watchPreviewGuestCertificates } from './preview-guest-certificates'
import { watchPreviewGuestSignIn } from './preview-guest-sign-in'

interface PopupHost {
  /** The user refused the page, and the popup has nothing left to show. */
  close: () => void
  /** Open this address in a Browser tab instead: the tab that should ask is hidden, or nobody may accept the
   *  certificate, which only a tab can explain. */
  move: (url: string) => void
  /** The question lies in the window behind the popup, so the popup steps aside while it is open. */
  whileAsking: (asking: boolean) => void
}

export function askInOpener(popup: WebContents, opener: WebContents, { close, move, whileAsking }: PopupHost): void {
  let settled = false
  // The page being opened, as asked for: the challenge itself names it without its fragment.
  let opening = ''

  const once = (run: () => void) => {
    if (!settled) {
      settled = true
      run()
    }
  }

  const note = (details: { isMainFrame: boolean; isSameDocument: boolean; url: string }) => {
    if (details.isMainFrame && !details.isSameDocument) {
      opening = details.url
    }
  }

  popup.on('did-start-navigation', note)
  popup.on('did-redirect-navigation', note)

  const ask = watchPreviewGuestSignIn(popup, opener, { unseen: () => once(() => move(opening)), whileAsking })

  // A certificate the user already accepted, and one the system store trusts, open here without a question.
  // A question that ends without the user's Cancel, as when the popup goes on by itself, leaves it open.
  watchPreviewGuestCertificates(popup, process.platform, (url, answer) => ask(url, answer, () => once(close)))

  popup.on('did-fail-load', (_event, _code, error, url, isMainFrame) => {
    if (isMainFrame && isCertificateError(error)) {
      once(() => move(url))
    }
  })
}
