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
  /** The address asking, when it is the page being opened and not a request of the page on screen. */
  address?: string
  /** It belongs to another site than the page on screen, which must not show behind the prompt. */
  coversPage: boolean
  id: number
  origin: string
  /** This site and area refused the answer the user just gave. */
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
}

interface GuestRequests {
  /** The areas the user gave a password for since the page started loading. */
  answered: Set<string>
  /** The user said no, to the page on screen or to the one being opened; that page's requests do not ask again. */
  declined: 'next' | 'shown' | null
  /** Same-origin addresses that another site's frame asked for. */
  foreign: Set<string>
  /** A password was sent for the page being opened, which has not arrived yet. */
  opening: boolean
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

/** The committed page, the one on screen. `getURL()` may already name one that is still loading. */
function shownOrigin(guest: WebContents): string | undefined {
  return parseHttp(guest.mainFrame.url)?.origin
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

    const pageOrigin = shownOrigin(guest)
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

  const request = prompt
    ? {
        address: prompt.address,
        coversPage: prompt.coversPage,
        id: prompt.id,
        origin: prompt.origin,
        retry: prompt.retry
      }
    : null

  owner.send(PREVIEW_SIGN_IN_CHANNEL, { request, webContentsId } satisfies PreviewSignInEvent)
}

/** Chromium remembers a password per site and area (realm), and asks per area. */
const areaOf = (prompt: Pick<Prompt, 'origin' | 'realm'>) => `${prompt.origin} ${prompt.realm}`

export function watchPreviewGuestSignIn(guest: WebContents): void {
  const { hostWebContents: owner, id, session } = guest
  const requests: GuestRequests = {
    answered: new Set(),
    declined: null,
    foreign: new Set(),
    opening: false,
    prompts: [],
    topLevelUrl: ''
  }

  if (!owner) {
    return
  }

  requestsByGuest.set(guest, requests)
  watchRequestOrigins(session)

  // The page the password was for has arrived, or never will.
  const settle = () => {
    if (requests.opening) {
      requests.opening = false
      announce(owner, id, requests.prompts[0])
    }
  }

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

  const drop = () => {
    release(() => true)
    settle()
  }

  guest.on('login', (event, details, authInfo: AuthInfo, callback: Answer) => {
    const origin = parseHttp(details.url)?.origin
    const pageOrigin = shownOrigin(guest)
    const address = addressOf(details.url)
    const topLevel = details.isRequestForNavigation && address === requests.topLevelUrl

    // Once the next page has asked, the one on screen is on its way out.
    const leaving = requests.opening || requests.prompts.some(prompt => prompt.address)

    const ownRequest =
      !requests.declined && !leaving && origin === pageOrigin && !requests.foreign.has(address)

    if (authInfo.isProxy || !origin || isPreviewGuestHidden(guest) || !(topLevel || ownRequest)) {
      return
    }

    event.preventDefault()

    if (topLevel) {
      release(prompt => !prompt.address)
    }

    // A page's parallel requests to one protected area share one question.
    const open = requests.prompts.find(prompt => prompt.origin === origin && prompt.realm === authInfo.realm)

    if (open) {
      open.answers.push(callback)

      return
    }

    requests.prompts.push({
      address: topLevel ? address : undefined,
      answers: [callback],
      coversPage: topLevel && origin !== pageOrigin,
      id: ++nextId,
      origin,
      realm: authInfo.realm,
      retry: requests.answered.has(areaOf({ origin, realm: authInfo.realm }))
    })

    if (requests.prompts.length === 1) {
      requests.opening = false
      announce(owner, id, requests.prompts[0])
    }
  })

  guest.on('did-start-navigation', details => {
    if (details.isMainFrame && !details.isSameDocument) {
      requests.answered.clear()
      requests.declined = null
      requests.foreign.clear()
      // Until the new page's own request leaves, a late challenge can only be the previous one's.
      requests.topLevelUrl = ''
      drop()
    }
  })
  // Stop pressed while the page itself was waiting for the password.
  guest.on('did-stop-loading', () => {
    if (!guest.isLoadingMainFrame()) {
      release(prompt => Boolean(prompt.address))
      settle()
    }
  })

  // The next page is on screen: what the previous one still asked, and a no to it, went with it.
  const arrive = () => {
    requests.declined = requests.declined === 'next' ? 'shown' : null
    drop()
  }

  guest.on('did-navigate', arrive)
  guest.on('did-fail-load', (_event, code, _description, _url, isMainFrame) => {
    // An aborted load (-3) leaves the page on screen where it was.
    if (isMainFrame && code !== -3) {
      arrive()
    }
  })
  guest.on('render-process-gone', drop)
  guest.once('destroyed', drop)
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

  if (credentials) {
    requests.answered.add(areaOf(prompt))
  } else {
    requests.declined = prompt.address ? 'next' : 'shown'
  }

  prompt.answers.forEach(answer => (credentials ? answer(credentials.username, credentials.password) : answer()))

  // The window keeps the new address up until the page behind the password arrives.
  requests.opening = Boolean(credentials && prompt.address && !requests.prompts.length)

  if (!requests.opening) {
    announce(sender, guest.id, requests.prompts[0])
  }
}
