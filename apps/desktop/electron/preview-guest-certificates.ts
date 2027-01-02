/**
 * HTTPS certificates Chromium refuses in the in-app Browser.
 *
 * Decided on the guest's own `certificate-error` event, not with
 * `session.setCertificateVerifyProc`: the event only ever speaks for one
 * preview guest, carries the port, and runs after Chromium's verdict, so a
 * certificate Chromium accepts is never touched here and no other window or
 * session can be affected.
 */

import { createHash } from 'node:crypto'
import { isIP } from 'node:net'
import tls from 'node:tls'

import type { Certificate, Session, WebContents } from 'electron'

import { mayOpenUntrustedCertificate } from './preview-certificate-policy'

// "Open anyway" answers: exact host, port and certificate, per profile jar.
// In memory only, so they end with the app.
const exceptions = new WeakMap<Session, Set<string>>()

// The certificate each guest's current page failed on, if the user may accept it.
const offers = new WeakMap<WebContents, string>()

const systemChecks = new Map<string, Promise<boolean>>()

function certificateKey(url: URL, fingerprint: string): string {
  return `${url.hostname}:${url.port || '443'} ${fingerprint}`
}

/**
 * Whether the operating system's certificate store vouches for the certificate
 * `url` serves. Chromium on Linux reads only the user's NSS database, so a CA
 * installed system-wide (update-ca-certificates, `trust anchor`) is unknown to
 * a guest while every other program accepts it. A second handshake lets OpenSSL
 * judge chain, dates and host name against that store; the fingerprint ties its
 * verdict to the certificate Chromium saw.
 */
export function systemStoreTrusts(url: URL, fingerprint: string): Promise<boolean> {
  const host = url.hostname.replace(/^\[|\]$/g, '')

  return new Promise(resolve => {
    const socket = tls.connect({
      ca: tls.getCACertificates('system'),
      host,
      port: Number(url.port) || 443,
      rejectUnauthorized: false,
      // Picks the site on a server that hosts several. TLS allows names only, never an address.
      servername: isIP(host) ? undefined : host,
      timeout: 5_000
    })

    const settle = (trusted: boolean) => {
      socket.destroy()
      resolve(trusted)
    }

    socket.once('secureConnect', () => {
      const served = createHash('sha256').update(socket.getPeerCertificate().raw).digest('base64')
      settle(socket.authorized && fingerprint === `sha256/${served}`)
    })
    socket.once('timeout', () => settle(false))
    socket.once('error', () => settle(false))
  })
}

async function trustedBySystem(session: Session, url: URL, fingerprint: string): Promise<boolean> {
  // The second handshake would go around a proxy the user set up.
  if ((await session.resolveProxy(url.href)) !== 'DIRECT') {
    return false
  }

  const key = certificateKey(url, fingerprint)
  const check = systemChecks.get(key) ?? systemStoreTrusts(url, fingerprint)
  systemChecks.set(key, check)

  let trusted = false

  try {
    trusted = await check

    return trusted
  } finally {
    // Only a yes is kept: a refusal or a failed check is asked again next time.
    if (!trusted) {
      systemChecks.delete(key)
    }
  }
}

/** Without `ask`, a page the user may open anyway fails and its tab's error page offers it. A window
 *  that has no such page passes `ask`: the request waits for the answer, so nothing it carries is lost. */
export function watchPreviewGuestCertificates(
  guest: WebContents,
  platform = process.platform,
  ask?: (url: string, answer: (trusted: boolean) => void) => boolean
): void {
  let navigation = 0

  guest.on('did-start-navigation', details => {
    if (details.isMainFrame && !details.isSameDocument) {
      navigation++
      offers.delete(guest)
    }
  })

  guest.on(
    'certificate-error',
    (event, rawUrl: string, error: string, certificate: Certificate, callback, isMainFrame) => {
      const url = new URL(rawUrl)
      const key = certificateKey(url, certificate.fingerprint)
      const askedBy = navigation

      event.preventDefault()

      if (exceptions.get(guest.session)?.has(key) && mayOpenUntrustedCertificate(rawUrl, error)) {
        callback(true)

        return
      }

      const refuse = () => {
        // A slow check may end after the user went on to another page, whose offer must stand.
        const current = askedBy === navigation && !guest.isDestroyed()

        if (isMainFrame && current && mayOpenUntrustedCertificate(rawUrl, error)) {
          const decide = (trusted: boolean) => {
            if (trusted) {
              trust(guest.session, key)
            }

            callback(trusted)
          }

          if (ask?.(rawUrl, decide)) {
            return
          }

          offers.set(guest, key)
        }

        callback(false)
      }

      if (platform !== 'linux' || error !== 'net::ERR_CERT_AUTHORITY_INVALID') {
        refuse()

        return
      }

      void trustedBySystem(guest.session, url, certificate.fingerprint).then(
        trusted => (trusted ? callback(true) : refuse()),
        refuse
      )
    }
  )
}

function trust(session: Session, key: string): void {
  exceptions.set(session, (exceptions.get(session) ?? new Set()).add(key))
}

/** The user pressed "Open anyway" on the error page `sender` shows for `guest`. */
export function acceptPreviewCertificate(sender: WebContents, guest: undefined | WebContents): boolean {
  const key = guest && !guest.isDestroyed() && guest.hostWebContents === sender ? offers.get(guest) : undefined

  if (!guest || !key) {
    return false
  }

  trust(guest.session, key)
  offers.delete(guest)

  return true
}
