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
  /** The question is whether to trust this site's certificate, not for a password. */
  certificate?: boolean
  /** It belongs to another site than the page on screen, which must not show behind the prompt. */
  coversPage: boolean
  id: number
  origin: string
  /** A window the page opened asks, not the page itself. */
  popup?: boolean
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

/** What the window answers: null is the user's Cancel, `unseen` a tab that is not on screen. */
export type PreviewSignInAnswer = 'unseen' | null | PreviewSignInCredentials

type Answer = (username?: string, password?: string) => void

interface Prompt extends PreviewSignInRequest {
  answers: Answer[]
  /** The user pressed Cancel on this very question. */
  declined?: () => void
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
  /** Set for a window the page opened: its page has a question that nobody can see. */
  unseen?: () => void
  /** Set for a window the page opened: told whether a question of its own is waiting. */
  whileAsking?: (asking: boolean) => void
}

const FOREIGN_LIMIT = 500

const requestsByGuest = new WeakMap<WebContents, GuestRequests>()
const watchedSessions = new WeakSet<Session>()
/** Everyone whose questions a tab shows: its own page and the windows that page opened. */
const askersByTab = new WeakMap<WebContents, Set<GuestRequests>>()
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

/** The question a tab shows: the one that has waited longest. */
function currentAsker(tab: WebContents): GuestRequests | undefined {
  return [...(askersByTab.get(tab) ?? [])]
    .filter(({ prompts }) => prompts.length)
    .sort((a, b) => a.prompts[0].id - b.prompts[0].id)[0]
}

function announce(owner: WebContents, tab: WebContents, webContentsId: number): void {
  if (owner.isDestroyed()) {
    return
  }

  const asker = currentAsker(tab)
  const prompt = asker?.prompts[0]
  const popup = Boolean(asker?.whileAsking)

  // A window the page opened is no part of the tab's own address or page.
  const request = prompt
    ? {
        address: popup ? undefined : prompt.address,
        certificate: prompt.certificate,
        coversPage: prompt.coversPage && !popup,
        id: prompt.id,
        origin: prompt.origin,
        popup,
        retry: prompt.retry
      }
    : null

  owner.send(PREVIEW_SIGN_IN_CHANNEL, { request, webContentsId } satisfies PreviewSignInEvent)
}

/** Chromium remembers a password per site and area (realm), and asks per area. */
const areaOf = (prompt: Pick<Prompt, 'origin' | 'realm'>) => `${prompt.origin} ${prompt.realm}`

/** Asks in `guest`'s own tab, or for a window its page opened in `tab`, the one that opened it. Returns
 *  the question whether to trust a certificate, which waits in the same queue; it answers false at once
 *  where the user could not see it. */
export function watchPreviewGuestSignIn(
  guest: WebContents,
  tab = guest,
  { unseen, whileAsking }: Pick<GuestRequests, 'unseen' | 'whileAsking'> = {}
): (url: string, answer: (trusted: boolean) => void, declined: () => void) => boolean {
  const { session } = guest
  const { hostWebContents: owner, id } = tab
  const requests: GuestRequests = {
    answered: new Set(),
    declined: null,
    foreign: new Set(),
    opening: false,
    prompts: [],
    topLevelUrl: '',
    unseen,
    whileAsking
  }

  if (!owner) {
    return () => false
  }

  requestsByGuest.set(guest, requests)
  const askers = askersByTab.get(tab) ?? new Set()
  askersByTab.set(tab, askers.add(requests))

  const changed = () => {
    whileAsking?.(requests.prompts.length > 0)
    announce(owner, tab, id)
  }
  watchRequestOrigins(session)

  // The page the password was for has arrived, or never will.
  const settle = () => {
    if (requests.opening) {
      requests.opening = false
      changed()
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
    changed()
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

    if (authInfo.isProxy || !origin || !(topLevel || ownRequest)) {
      return
    }

    if (isPreviewGuestHidden(tab)) {
      if (topLevel) {
        unseen?.()
      }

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
      changed()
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
  guest.once('destroyed', () => {
    askers.delete(requests)
    drop()
  })

  return (url, answer, declined) => {
    const origin = parseHttp(url)?.origin

    if (!origin || isPreviewGuestHidden(tab)) {
      return false
    }

    requests.prompts.push({
      address: addressOf(url),
      answers: [username => answer(username !== undefined)],
      certificate: true,
      coversPage: false,
      declined,
      id: ++nextId,
      origin,
      realm: '',
      retry: false
    })

    if (requests.prompts.length === 1) {
      changed()
    }

    return true
  }
}

/** The answer from the window that shows `guest`. */
export function answerPreviewSignIn(
  sender: WebContents,
  guest: undefined | WebContents,
  id: unknown,
  reply: PreviewSignInAnswer
): void {
  const requests = guest && guest.hostWebContents === sender ? currentAsker(guest) : undefined

  if (!guest || !requests || requests.prompts[0]?.id !== id) {
    return
  }

  const prompt = requests.prompts.shift()!
  const credentials = reply === 'unseen' ? null : reply
  // No to one password is no to every one this page load has waiting. A certificate gets its own answer.
  const goesToo = (other: Prompt) => !credentials && (prompt.certificate || !other.certificate)
  const answered = [prompt, ...requests.prompts.filter(goesToo)]
  requests.prompts = requests.prompts.filter(other => !goesToo(other))

  if (reply === null) {
    prompt.declined?.()
  } else if (reply === 'unseen' && prompt.address) {
    requests.unseen?.()
  }

  if (credentials && !prompt.certificate) {
    requests.answered.add(areaOf(prompt))
  } else if (!credentials) {
    requests.declined = prompt.address ? 'next' : 'shown'
  }

  answered
    .flatMap(({ answers }) => answers)
    .forEach(answer => (credentials ? answer(credentials.username, credentials.password) : answer()))

  // The window keeps the new address up until the page behind the password arrives.
  requests.opening = Boolean(credentials && prompt.address && !requests.prompts.length && !requests.whileAsking)

  if (!requests.opening) {
    requests.whileAsking?.(requests.prompts.length > 0)
    announce(sender, guest, guest.id)
  }
}
