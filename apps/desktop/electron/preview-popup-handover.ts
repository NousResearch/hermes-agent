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
  /** The popup has nothing left to show. */
  close: () => void
  /** Open this address in a Browser tab instead: only a tab can explain a certificate nobody may accept. */
  move: (url: string) => void
  /** The question lies in the window behind the popup, so the popup steps aside while it is open. */
  whileAsking: (asking: boolean) => void
}

export function askInOpener(popup: WebContents, opener: WebContents, { close, move, whileAsking }: PopupHost): void {
  const ask = watchPreviewGuestSignIn(popup, opener, whileAsking)
  let settled = false

  const once = (run: () => void) => {
    if (!settled) {
      settled = true
      run()
    }
  }

  // A certificate the user already accepted, and one the system store trusts, open here without a question.
  watchPreviewGuestCertificates(popup, process.platform, (url, answer) =>
    ask(url, trusted => {
      answer(trusted)

      if (!trusted) {
        once(close)
      }
    })
  )

  popup.on('did-fail-load', (_event, _code, error, url, isMainFrame) => {
    if (isMainFrame && isCertificateError(error)) {
      once(() => move(url))
    }
  })
}
