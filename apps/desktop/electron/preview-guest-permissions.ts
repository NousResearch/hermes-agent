/**
 * What an in-app Browser page may use of the user's device.
 *
 * The preview pane loads arbitrary remote pages into its own <webview> session.
 * Chromium's default for a session with no permission handler is to grant every
 * request (ElectronPermissionManager::RequestPermissionsWithDetails), so this
 * policy is deny-by-default. Fullscreen stays allowed for <video controls>, and
 * clipboard-sanitized-write keeps a page's own "Copy" buttons working
 * (navigator.clipboard.writeText); neither reaches the user's devices, location,
 * notifications or clipboard contents (clipboard-read stays denied).
 *
 * Camera and microphone are the user's to give: the Browser tab asks, names the
 * site, and main holds the page's request until the answer. Location is refused
 * without a question: Electron ships no location service, so a page gets
 * "position unavailable" even after a yes.
 */

import type { MediaAccessPermissionRequest, Session, WebContents, WebFrameMain } from 'electron'

import { CAPTURE_CHANGED_CHANNEL, CAPTURE_STATE_CHANNEL, type CaptureState } from './preview-guest-capture-status'
import { replaceAndReturn } from './preview-guest-leave'
import { isPreviewGuestShown } from './preview-guest-offscreen'
import { parseHttp, shownOrigin, watchGuestPage } from './preview-guest-page'

export const PREVIEW_PERMISSION_CHANNEL = 'hermes:preview-permission'

const ALLOWED_PREVIEW_PERMISSIONS = new Set(['fullscreen', 'automatic-fullscreen', 'clipboard-sanitized-write'])

export function isPreviewGuestPermissionAllowed(permission: string): boolean {
  return ALLOWED_PREVIEW_PERMISSIONS.has(permission)
}

export type PreviewCapture = 'camera' | 'microphone'

export interface PreviewPermissionRequest {
  id: number
  origin: string
  /** What the user has not allowed this site yet. */
  wants: PreviewCapture[]
}

/** What the owning window hears about one tab, whole each time. */
export interface PreviewPermissionEvent {
  /** What this page was given; it can use it without asking until it is reloaded or left. */
  inUse: PreviewCapture[]
  request: null | PreviewPermissionRequest
  /** Who has what is `inUse`. */
  site: string
  /** The user said yes, and the operating system said no to Hermes. */
  systemRefused?: boolean
  webContentsId: number
}

/** Whether the operating system lets this app use the device; it may ask the user itself. */
export type SystemCaptureAccess = (kind: PreviewCapture) => Promise<boolean>

interface CaptureRequest extends PreviewPermissionRequest {
  answers: ((granted: boolean) => void)[]
  /** The user's part is over; the operating system is being asked. */
  granting: boolean
  kinds: PreviewCapture[]
}

interface GuestPage {
  askSystem: SystemCaptureAccess
  /** Refused by the user; the page does not ask for it again. */
  blocked: Set<PreviewCapture>
  inUse: Set<PreviewCapture>
  /** The machine of the agent whose tab this is. Unset until the window knows it: nothing is given then. */
  machine?: string
  /** The window that shows the page. Kept, because a destroyed guest throws when asked for it. */
  owner: WebContents
  /** The first one not `granting` is on screen; the rest wait their turn. */
  requests: CaptureRequest[]
  site: string
  /** Frames whose page read its permission, and may be waiting to hear of a change. */
  watching: Set<WebFrameMain>
  webContentsId: number
}

const MEDIA_KINDS: Record<string, PreviewCapture> = { audio: 'microphone', video: 'camera' }

const pages = new Map<WebContents, GuestPage>()
/** Per profile jar, then machine and site, in memory only: gone when the app quits. */
const allowed = new WeakMap<Session, Map<string, Set<PreviewCapture>>>()
let nextId = 0

/** The same agent name on two machines is two agents, although they share one jar. */
const siteKey = (guest: WebContents, origin: string) => `${pages.get(guest)?.machine ?? ''} ${origin}`
const allowedFor = (guest: WebContents, origin: string) => allowed.get(guest.session)?.get(siteKey(guest, origin))

/** Chromium's own idea of a page nobody on the way could have changed. */
function isTrustworthy({ hostname, protocol }: URL): boolean {
  return protocol === 'https:' || /^(localhost|.+\.localhost|127(\.\d+){3}|\[::1\])$/.test(hostname)
}

/** The site, when it is the tab's own page that asks and not a frame of another site. */
function askingOrigin(guest: WebContents, requester: string | undefined): string | undefined {
  const site = parseHttp(requester ?? '')

  return site && isTrustworthy(site) && site.origin === shownOrigin(guest) ? site.origin : undefined
}

/** What a page may read. An unseen tab reads the same as when it is seen, though it is refused until then. */
function captureState(guest: WebContents, requester: string | undefined, kind: PreviewCapture): CaptureState {
  const page = pages.get(guest)
  const origin = page && askingOrigin(guest, requester)

  if (!page || !origin || page.blocked.has(kind)) {
    return 'denied'
  }

  return allowedFor(guest, origin)?.has(kind) ? 'granted' : 'prompt'
}

/** One answer counts for every tab of the site, so every page that read its state looks again. */
function tellWatching(): void {
  for (const { watching } of pages.values()) {
    for (const frame of watching) {
      if (frame.isDestroyed() || frame.detached) {
        watching.delete(frame)
      } else {
        frame.send(CAPTURE_CHANGED_CHANNEL)
      }
    }
  }
}

/** Empty means refuse: a page asking for the SCREEN arrives as `media` with no types listed. */
function requestedKinds(details: MediaAccessPermissionRequest): PreviewCapture[] {
  const kinds = (details.mediaTypes ?? []).map(type => MEDIA_KINDS[type])

  return kinds.every(Boolean) ? kinds.sort() : []
}

function announce(page: GuestPage, systemRefused?: boolean): void {
  tellWatching()

  if (page.owner.isDestroyed()) {
    return
  }

  const open = page.requests.find(request => !request.granting)

  page.owner.send(PREVIEW_PERMISSION_CHANNEL, {
    inUse: [...page.inUse],
    request: open ? { id: open.id, origin: open.origin, wants: open.wants } : null,
    site: page.site,
    systemRefused,
    webContentsId: page.webContentsId
  } satisfies PreviewPermissionEvent)
}

function settle(page: GuestPage, request: CaptureRequest, granted: boolean): void {
  page.requests = page.requests.filter(other => other !== request)
  request.answers.forEach(answer => answer(granted))
}

/** The user allowed it: what is left is the operating system, which may take its own question's time. */
async function grant(guest: WebContents, page: GuestPage, request: CaptureRequest): Promise<void> {
  request.granting = true
  const refused: PreviewCapture[] = []

  for (const kind of request.kinds) {
    if (!(await page.askSystem(kind).catch(() => false))) {
      refused.push(kind)
    }
  }

  // The page that asked is gone, and its request was refused then.
  if (!page.requests.includes(request)) {
    return
  }

  // Without one of two devices the page gets neither now, but may come back for the other alone.
  const granted = !refused.length
  const sites = allowed.get(guest.session) ?? new Map<string, Set<PreviewCapture>>()
  const site = siteKey(guest, request.origin)
  const approved = request.kinds.filter(kind => !refused.includes(kind))
  allowed.set(guest.session, sites.set(site, new Set([...(sites.get(site) ?? []), ...approved])))
  refused.forEach(kind => page.blocked.add(kind))

  if (granted) {
    page.site = request.origin
    approved.forEach(kind => page.inUse.add(kind))
  }

  settle(page, request, granted)
  settleWaiting(guest, page)
  announce(page, granted ? undefined : true)
}

/** One answer may cover what else the page is waiting for. */
function settleWaiting(guest: WebContents, page: GuestPage): void {
  for (const waiting of page.requests.filter(request => !request.granting)) {
    waiting.wants = waiting.kinds.filter(kind => !allowedFor(guest, waiting.origin)?.has(kind))

    if (waiting.kinds.some(kind => page.blocked.has(kind))) {
      settle(page, waiting, false)
    } else if (!waiting.wants.length) {
      void grant(guest, page, waiting)
    }
  }
}

function requestCapture(
  guest: WebContents,
  details: MediaAccessPermissionRequest,
  callback: (granted: boolean) => void
): void {
  const page = pages.get(guest)
  const kinds = requestedKinds(details)
  const origin = page && askingOrigin(guest, details.securityOrigin)

  if (
    !page?.machine ||
    !origin ||
    !isPreviewGuestShown(guest) ||
    !kinds.length ||
    kinds.some(kind => page.blocked.has(kind))
  ) {
    callback(false)

    return
  }

  const same = page.requests.find(request => request.kinds.join() === kinds.join())

  if (same) {
    same.answers.push(callback)

    return
  }

  const wants = kinds.filter(kind => !allowedFor(guest, origin)?.has(kind))
  const request = { answers: [callback], granting: false, id: ++nextId, kinds, origin, wants }
  page.requests.push(request)

  if (wants.length) {
    announce(page)
  } else {
    void grant(guest, page, request)
  }
}

function mayCapture(guest: null | WebContents, requester: string, kind: PreviewCapture | undefined): boolean {
  // Chromium also checks without naming a device, right after the request was granted.
  const kinds = kind ? [kind] : Object.values(MEDIA_KINDS)

  return Boolean(
    guest && isPreviewGuestShown(guest) && kinds.some(each => captureState(guest, requester, each) === 'granted')
  )
}

/** Install the preview permission policy on one preview-family session. */
export function installPreviewGuestPermissionPolicy(session: Session): void {
  session.setPermissionRequestHandler((guest, permission, callback, details) => {
    if (permission === 'media') {
      requestCapture(guest, details as MediaAccessPermissionRequest, callback)
    } else {
      callback(isPreviewGuestPermissionAllowed(permission))
    }
  })
  session.setPermissionCheckHandler((guest, permission, origin, details) =>
    permission === 'media'
      ? mayCapture(guest, details.securityOrigin ?? origin, MEDIA_KINDS[details.mediaType ?? ''])
      : isPreviewGuestPermissionAllowed(permission)
  )
}

export function watchPreviewGuestPermissions(guest: WebContents, askSystem: SystemCaptureAccess): void {
  const { hostWebContents: owner, id: webContentsId } = guest

  if (!owner) {
    return
  }

  const page: GuestPage = {
    askSystem,
    blocked: new Set(),
    inUse: new Set(),
    owner,
    requests: [],
    site: '',
    watching: new Set(),
    webContentsId
  }

  pages.set(guest, page)
  guest.once('destroyed', () => pages.delete(guest))
  guest.ipc.handle(CAPTURE_STATE_CHANNEL, ({ senderFrame }, name: unknown): CaptureState => {
    const kind = Object.values(MEDIA_KINDS).find(each => each === name)

    if (!senderFrame || !kind) {
      return 'denied'
    }

    page.watching.add(senderFrame)

    return captureState(guest, senderFrame.origin, kind)
  })

  const refuseAll = () => [...page.requests].forEach(request => settle(page, request, false))

  const forget = () => {
    refuseAll()
    page.blocked.clear()
    page.inUse.clear()
    announce(page)
  }

  watchGuestPage(guest, {
    arrived: forget,
    gone: forget,
    // The page may stay after all (a download, a cancelled load) with what it was given or refused.
    leaving: () => {
      refuseAll()
      announce(page)
    }
  })
}

const pageOf = (sender: WebContents, guest: undefined | WebContents) =>
  guest && guest.hostWebContents === sender ? pages.get(guest) : undefined

/** A tab's machine, for its popped-out window: a chat list to look it up in is only in the main one. */
const machineByTab = new Map<string, string>()

/** The window says which machine's agent `guest`'s tab belongs to; `machine` is empty while it cannot know. */
export function notePreviewGuestMachine(
  sender: WebContents,
  guest: undefined | WebContents,
  machine: unknown,
  tabId: string
): void {
  const page = pageOf(sender, guest)
  const known = (typeof machine === 'string' && machine.trim()) || machineByTab.get(tabId)

  if (page && known && !page.machine) {
    page.machine = known
    machineByTab.set(tabId, known)
    tellWatching()
  }
}

/** The user's answer from the window that shows `guest`; null means the prompt was never seen. */
export function answerPreviewPermission(
  sender: WebContents,
  guest: undefined | WebContents,
  id: unknown,
  allow: boolean | null
): void {
  const page = pageOf(sender, guest)
  const request = page?.requests.find(open => !open.granting)

  if (!guest || !page || !request || request.id !== id) {
    return
  }

  if (allow) {
    void grant(guest, page, request)
  } else {
    if (allow === false) {
      request.wants.forEach(kind => page.blocked.add(kind))
    }

    settle(page, request, false)
  }

  settleWaiting(guest, page)
  announce(page)
}

/** "Stop" in the browser bar. The page's streams end with its document, and it has to ask again afterwards. */
export function stopPreviewCapture(sender: WebContents, guest: undefined | WebContents): void {
  const page = pageOf(sender, guest)
  const origin = guest && shownOrigin(guest)

  if (!guest || !page || !origin) {
    return
  }

  page.inUse.forEach(kind => allowedFor(guest, origin)?.delete(kind))
  tellWatching()

  replaceAndReturn(guest)
}
