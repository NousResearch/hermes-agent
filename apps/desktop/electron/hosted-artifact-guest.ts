/**
 * A hosted artifact drawn inside the app: the Portal's own viewer page in a `<webview>` on a partition
 * of its own. The guest is a top-level page, so the Portal's `frame-ancestors 'none'` holds; nothing of
 * the app is in it, and it has no preload, so Hermes's page tools have no way in.
 *
 * What the guest may do is decided here, not by the tag: it loads the viewer and nothing else, it is
 * granted no permission, it opens no window, and any other link goes to the person's own browser, once,
 * after a press of theirs. The viewer page holds no sign-in: this process adds the viewer's pass to the
 * requests the page's own top frame sends to the Artifacts service. The artifact itself runs one frame
 * down and is never given it.
 *
 * Each connection has its own account, so its own pass, Portal and service. A guest belongs to the
 * connection that opened it: the window that shows it says which, once, and from then on the guest loads
 * that Portal's viewer only and its requests carry that connection's pass and no other.
 */
import type { Event, IpcMain, IpcMainEvent, Session, WebContents, WebPreferences } from 'electron'

import { GESTURE_LIFE_MS } from './preview-guest-gesture'
import { denyAllPermissions, installSessionPermissionPolicy } from './session-permission-policy'

export const HOSTED_ARTIFACT_PARTITION = 'persist:hermes-artifacts'

/** How long a request waits for a fresh pass before it goes out unsigned, to be refused. */
const PASS_WAIT_MS = 10_000
/** A pass this close to its end is renewed before it is used. */
const PASS_MARGIN_MS = 30_000

export interface HostedArtifactPass {
  /** The connection whose account the pass is for. */
  owner: string
  token: string
  /** The Artifacts service the pass is for. */
  apiOrigin: string
  /** The Portal whose viewer page the guest may load. */
  portalOrigin: string
  /** Epoch ms. */
  expiresAt: number
}

function origin(url: string): null | string {
  const parsed = URL.parse(url)
  const local = parsed?.protocol === 'http:' && (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')

  return parsed && (parsed.protocol === 'https:' || local) ? parsed.origin : null
}

/** The one page the guest loads: `/a/<id>` on the Portal, opened for a host app. */
export function isViewerAddress(url: string, portalOrigin: string | undefined): boolean {
  const parsed = URL.parse(url)

  return Boolean(
    parsed &&
    portalOrigin &&
    parsed.origin === portalOrigin &&
    /^\/a\/art_[a-z0-9]+$/.test(parsed.pathname) &&
    parsed.searchParams.get('view') === 'host'
  )
}

interface AttachParams {
  allowpopups?: unknown
  partition?: string
  preload?: unknown
  src?: string
}

/** A guest on the partition, as this process knows it. */
interface ShownGuest {
  embedder: WebContents
  /** The connection that opened it; null until the window that shows it has said. */
  owner: null | string
  /** Its requests that wait for a fresh pass. */
  held: Set<() => void>
}

export interface HostedArtifactGuestDeps {
  /** Ask the window that shows this guest for a fresh pass for it; it answers through `bind` and `sign`. */
  askForPass: (embedder: WebContents, guestId: number) => void
  log: (line: string) => void
  openExternal: (url: string) => void
  session: () => Session
}

export function createHostedArtifactGuests(deps: HostedArtifactGuestDeps) {
  const passes = new Map<string, HostedArtifactPass>()
  const shown = new Map<number, ShownGuest>()
  let prepared = false

  const passOf = (guest: ShownGuest | undefined) => (guest?.owner ? passes.get(guest.owner) : undefined)

  const fresh = (pass: HostedArtifactPass | undefined) =>
    pass !== undefined && pass.expiresAt - Date.now() > PASS_MARGIN_MS

  /** The viewer of the guest's own Portal. A guest not yet named may load the viewer of any Portal the
   *  app holds a pass for; nothing it asks is signed until it is named. */
  const isViewerFor = (guest: ShownGuest | undefined, url: string) =>
    guest?.owner
      ? isViewerAddress(url, passes.get(guest.owner)?.portalOrigin)
      : [...passes.values()].some(pass => isViewerAddress(url, pass.portalOrigin))

  const release = (guest: ShownGuest) => {
    for (const go of [...guest.held]) {
      guest.held.delete(go)
      go()
    }
  }

  function prepare(session: Session): void {
    if (prepared) {
      return
    }

    prepared = true
    installSessionPermissionPolicy(session, denyAllPermissions)
    session.setDevicePermissionHandler(() => false)

    // Unhandled, Electron answers a device chooser with the first device.
    for (const chooser of ['select-hid-device', 'select-serial-port', 'select-usb-device'] as const) {
      session.on(chooser as 'select-hid-device', (event: Event, _details: unknown, callback: (id?: string) => void) => {
        event.preventDefault()
        callback()
      })
    }

    session.webRequest.onBeforeSendHeaders((details, callback) => {
      const guest = details.webContents
      const known = guest ? shown.get(guest.id) : undefined
      const url = URL.parse(details.url)

      // Only the viewer page itself, asking the Artifacts service about artifacts: never the artifact's
      // own frame, and never another address.
      const ours =
        guest && known && details.frame === guest.mainFrame && url?.pathname.startsWith('/v1/artifacts') === true

      const send = () => {
        const headers = { ...details.requestHeaders }
        const pass = passOf(known)

        // The pass of the guest's own connection, to that connection's service, from a page of its Portal.
        if (
          ours &&
          pass &&
          url.origin === pass.apiOrigin &&
          URL.parse(details.frame?.url ?? '')?.origin === pass.portalOrigin
        ) {
          headers.Authorization = `Bearer ${pass.token}`
        }

        callback({ requestHeaders: headers })
      }

      if (!ours || fresh(passOf(known))) {
        return send()
      }

      const timer = setTimeout(() => known.held.delete(go) && send(), PASS_WAIT_MS)

      const go = () => {
        clearTimeout(timer)
        send()
      }

      // One ask covers every request of this guest that waits.
      if (known.held.size === 0) {
        deps.askForPass(known.embedder, guest.id)
      }

      known.held.add(go)
    })
  }

  return {
    /** A connection's pass, from the app's own window: it signs the requests of that connection's viewers. */
    sign(next: HostedArtifactPass): void {
      const apiOrigin = origin(next.apiOrigin)
      const portalOrigin = origin(next.portalOrigin)
      const owner = typeof next.owner === 'string' ? next.owner : ''

      if (!owner || !apiOrigin || !portalOrigin || typeof next.token !== 'string' || !next.token) {
        return
      }

      passes.set(owner, { apiOrigin, expiresAt: Number(next.expiresAt) || 0, owner, portalOrigin, token: next.token })

      for (const guest of shown.values()) {
        if (guest.owner === owner) {
          release(guest)
        }
      }
    },

    /** The connection that opened a guest. Only the window that shows the guest names it, and once: a
     *  guest never changes account. */
    bind(guestId: number, owner: string, by: WebContents): void {
      const guest = shown.get(guestId)

      if (!guest || guest.embedder !== by || guest.owner !== null || typeof owner !== 'string' || !owner) {
        return
      }

      guest.owner = owner

      if (fresh(passOf(guest))) {
        release(guest)
      }
    },

    /** `will-attach-webview`: true when the tag names this partition, whose guests are settled here. */
    attach(event: Event, webPreferences: WebPreferences, params: AttachParams): boolean {
      if (params.partition !== HOSTED_ARTIFACT_PARTITION) {
        return false
      }

      if (!isViewerFor(undefined, params.src ?? '')) {
        deps.log('[hosted-artifact] refused a guest that is not the viewer')
        event.preventDefault()

        return true
      }

      // The tag's own attributes decide nothing.
      delete webPreferences.preload
      delete params.preload
      delete params.allowpopups
      Object.assign(webPreferences, {
        contextIsolation: true,
        navigateOnDragDrop: false,
        nodeIntegration: false,
        nodeIntegrationInSubFrames: false,
        nodeIntegrationInWorker: false,
        sandbox: true,
        webSecurity: true,
        webviewTag: false
      })
      prepare(deps.session())

      return true
    },

    /** `did-attach-webview`: true when the guest is one of ours, now locked. */
    lock(guest: WebContents, embedder: WebContents): boolean {
      if (guest.session !== deps.session()) {
        return false
      }

      const known: ShownGuest = { embedder, held: new Set(), owner: null }

      shown.set(guest.id, known)
      guest.once('destroyed', () => shown.delete(guest.id))

      // One press of the person's admits one link into their own browser.
      let pressedAt = 0

      const openAfterPress = (url: string) => {
        if (Date.now() - pressedAt < GESTURE_LIFE_MS && origin(url)) {
          pressedAt = 0
          deps.openExternal(url)
        }
      }

      guest.on('before-mouse-event', (_event, mouse) => {
        if (mouse.type === 'mouseDown' && (mouse.button === 'left' || mouse.button === 'middle')) {
          pressedAt = Date.now()
        }
      })
      guest.on('before-input-event', (_event, input) => {
        if (input.type === 'keyDown' && (input.key === 'Enter' || input.key === ' ')) {
          pressedAt = Date.now()
        }
      })
      guest.on('input-event', (_event, input) => {
        if (input.type === 'gestureTap') {
          pressedAt = Date.now()
        }
      })

      guest.setWindowOpenHandler(({ url }) => {
        openAfterPress(url)

        return { action: 'deny' }
      })

      const stay = (event: Event, url: string) => {
        if (!isViewerFor(known, url)) {
          event.preventDefault()
          openAfterPress(url)
        }
      }

      guest.on('will-navigate', event => stay(event, event.url))
      guest.on('will-redirect', event => {
        if (event.isMainFrame) {
          stay(event, event.url)
        }
      })
      // A first load and `loadURL` announce no `will-navigate`. Stopped on the next turn: stopping a load from
      // inside its own start notice takes the process down.
      guest.on('did-start-navigation', details => {
        if (details.isMainFrame && !details.isSameDocument && !isViewerFor(known, details.url)) {
          setImmediate(() => !guest.isDestroyed() && guest.stop())
        }
      })
      guest.on('will-attach-webview', event => event.preventDefault())
      guest.on('select-bluetooth-device', (event, _devices, callback) => {
        event.preventDefault()
        callback('')
      })

      return true
    }
  }
}

export type HostedArtifactGuests = ReturnType<typeof createHostedArtifactGuests>

/** This app's hosted artifact guests, signed by the app's own window alone: a guest page or a subframe
 *  has no say. */
export function installHostedArtifactGuests(ipcMain: IpcMain, deps: Omit<HostedArtifactGuestDeps, 'askForPass'>) {
  const guests = createHostedArtifactGuests({
    ...deps,
    askForPass: (embedder, guestId) => {
      if (!embedder.isDestroyed()) {
        embedder.send('hermes:hosted-artifact-pass-needed', guestId)
      }
    }
  })

  const fromAppWindow = (event: IpcMainEvent) =>
    event.sender.getType() === 'window' && event.senderFrame === event.sender.mainFrame

  ipcMain.on('hermes:hosted-artifact-pass', (event, pass) => {
    if (fromAppWindow(event)) {
      guests.sign(pass)
    }
  })
  ipcMain.on('hermes:hosted-artifact-guest', (event, guestId, owner) => {
    if (fromAppWindow(event)) {
      guests.bind(Number(guestId), owner, event.sender)
    }
  })

  return guests
}
