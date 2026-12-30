/**
 * HTTP Basic/Digest sign-in for the in-app Browser.
 *
 * Main holds the server's challenge open while the Browser tab that hit it asks
 * the user; the answer goes straight back to Chromium, which keeps it in the
 * profile jar's memory until the app quits. Nothing here stores or logs it.
 *
 * Only the page in the address bar and its own origin may ask. Everything else
 * gets Electron's default, an unanswered challenge, as browsers do so that an
 * embedded image or frame cannot raise a password prompt over another site.
 */

import type { AuthInfo, Session, WebContents } from 'electron'

import { isPreviewGuestHidden } from './preview-guest-offscreen'

export const PREVIEW_SIGN_IN_CHANNEL = 'hermes:preview-sign-in'

export interface PreviewSignInRequest {
  id: number
  origin: string
  /** The server refused the previous answer. */
  retry: boolean
}

export interface PreviewSignInCredentials {
  password: string
  username: string
}

/** What the owning window hears: a tab's current prompt, or null once it is over. */
export interface PreviewSignInEvent {
  request: null | PreviewSignInRequest
  webContentsId: number
}

type Answer = (username?: string, password?: string) => void

interface Prompt extends PreviewSignInRequest {
  answers: Answer[]
  realm: string
  topLevel: boolean
}

interface GuestRequests {
  /** The user said no on this page; its remaining requests do not ask again. */
  declined: boolean
  /** Same-origin addresses that another site's frame asked for. */
  foreign: Set<string>
  /** The address of the latest top-level request, redirects included. */
  topLevelUrl: string
  /** The first is on screen; the rest wait their turn. */
  prompts: Prompt[]
}

const FOREIGN_LIMIT = 500

const requestsByGuest = new WeakMap<WebContents, GuestRequests>()
const watchedSessions = new WeakSet<Session>()
let nextId = 0

function parseHttp(url: string): null | URL {
  const parsed = URL.parse(url)

  return parsed && /^https?:$/.test(parsed.protocol) ? parsed : null
}

/** Chromium reports one request with and without its fragment and credentials. */
function addressOf(url: string): string {
  const parsed = parseHttp(url)

  return parsed ? parsed.origin + parsed.pathname + parsed.search : url
}

/** The `login` event does not say which frame asked, so note it as requests leave. */
function watchRequestOrigins(session: Session): void {
  if (watchedSessions.has(session)) {
    return
  }

  watchedSessions.add(session)
  session.webRequest.onSendHeaders({ urls: ['http://*/*', 'https://*/*'] }, details => {
    const guest = details.webContents
    const requests = guest && requestsByGuest.get(guest)

    if (!requests) {
      return
    }

    if (details.resourceType === 'mainFrame') {
      requests.topLevelUrl = addressOf(details.url)

      return
    }

    const pageOrigin = parseHttp(guest.getURL())?.origin
    // A frame's own document is asked for by the page around it.
    const asking = details.resourceType === 'subFrame' ? details.frame?.parent : details.frame

    if (asking?.origin !== pageOrigin && parseHttp(details.url)?.origin === pageOrigin) {
      requests.foreign.add(addressOf(details.url))

      if (requests.foreign.size > FOREIGN_LIMIT) {
        requests.foreign.delete(requests.foreign.values().next().value!)
      }
    }
  })
}

function announce(owner: WebContents, webContentsId: number, prompt: Prompt | undefined): void {
  if (owner.isDestroyed()) {
    return
  }

  const request = prompt ? { id: prompt.id, origin: prompt.origin, retry: prompt.retry } : null
  owner.send(PREVIEW_SIGN_IN_CHANNEL, { request, webContentsId } satisfies PreviewSignInEvent)
}

export function watchPreviewGuestSignIn(guest: WebContents): void {
  const { hostWebContents: owner, id, session } = guest
  const requests: GuestRequests = { declined: false, foreign: new Set(), prompts: [], topLevelUrl: '' }

  if (!owner) {
    return
  }

  requestsByGuest.set(guest, requests)
  watchRequestOrigins(session)

  // The page that asked is gone, so nobody waits for the answer any more.
  const release = (gone: (prompt: Prompt) => boolean) => {
    const released = requests.prompts.filter(gone)

    if (!released.length) {
      return
    }

    requests.prompts = requests.prompts.filter(prompt => !released.includes(prompt))
    released.forEach(prompt => prompt.answers.forEach(answer => answer()))
    announce(owner, id, requests.prompts[0])
  }

  guest.on('login', (event, details, authInfo: AuthInfo, callback: Answer) => {
    const origin = parseHttp(details.url)?.origin
    const address = addressOf(details.url)
    const topLevel = details.isRequestForNavigation && address === requests.topLevelUrl

    const ownRequest =
      !requests.declined && origin === parseHttp(guest.getURL())?.origin && !requests.foreign.has(address)

    if (authInfo.isProxy || !origin || isPreviewGuestHidden(guest) || !(topLevel || ownRequest)) {
      return
    }

    event.preventDefault()

    // A page's parallel requests to one protected area share one question.
    const open = requests.prompts.find(prompt => prompt.origin === origin && prompt.realm === authInfo.realm)

    if (open) {
      open.answers.push(callback)

      return
    }

    requests.prompts.push({
      answers: [callback],
      id: ++nextId,
      origin,
      realm: authInfo.realm,
      retry: !details.firstAuthAttempt,
      topLevel
    })

    if (requests.prompts.length === 1) {
      announce(owner, id, requests.prompts[0])
    }
  })

  guest.on('did-start-navigation', details => {
    if (details.isMainFrame && !details.isSameDocument) {
      requests.declined = false
      requests.foreign.clear()
      release(() => true)
    }
  })
  // Stop pressed while the page itself was waiting for the password.
  guest.on('did-stop-loading', () => {
    if (!guest.isLoadingMainFrame()) {
      release(prompt => prompt.topLevel)
    }
  })
  guest.on('render-process-gone', () => release(() => true))
  guest.once('destroyed', () => release(() => true))
}

/** The answer from the window that shows `guest`; null credentials mean Cancel. */
export function answerPreviewSignIn(
  sender: WebContents,
  guest: undefined | WebContents,
  id: unknown,
  credentials: null | PreviewSignInCredentials
): void {
  const requests = guest && guest.hostWebContents === sender ? requestsByGuest.get(guest) : undefined

  if (!guest || !requests || requests.prompts[0]?.id !== id) {
    return
  }

  const prompt = requests.prompts.shift()!
  requests.declined ||= !credentials
  prompt.answers.forEach(answer => (credentials ? answer(credentials.username, credentials.password) : answer()))
  announce(sender, guest.id, requests.prompts[0])
}
