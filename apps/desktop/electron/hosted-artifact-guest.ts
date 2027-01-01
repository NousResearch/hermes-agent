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
 */
import type { Event, IpcMain, Session, WebContents, WebPreferences } from 'electron'

import { GESTURE_LIFE_MS } from './preview-guest-gesture'
import { denyAllPermissions, installSessionPermissionPolicy } from './session-permission-policy'

export const HOSTED_ARTIFACT_PARTITION = 'persist:hermes-artifacts'

/** How long a request waits for a fresh pass before it goes out unsigned, to be refused. */
const PASS_WAIT_MS = 10_000
/** A pass this close to its end is renewed before it is used. */
const PASS_MARGIN_MS = 30_000

export interface HostedArtifactPass {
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

export interface HostedArtifactGuestDeps {
  /** Ask the window that shows the guest for a fresh pass; it answers through `sign`. */
  askForPass: (embedder: WebContents) => void
  log: (line: string) => void
  openExternal: (url: string) => void
  session: () => Session
}

export function createHostedArtifactGuests(deps: HostedArtifactGuestDeps) {
  let pass: HostedArtifactPass | null = null
  let prepared = false
  const embedders = new Map<number, WebContents>()
  const waiting = new Set<() => void>()

  const fresh = () => pass !== null && pass.expiresAt - Date.now() > PASS_MARGIN_MS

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
      const embedder = guest ? embedders.get(guest.id) : undefined
      const url = URL.parse(details.url)

      // Only the viewer page itself, asking the Artifacts service about artifacts: never the artifact's
      // own frame, and never another address.
      const ours =
        guest && embedder && details.frame === guest.mainFrame && url?.pathname.startsWith('/v1/artifacts') === true

      const send = () => {
        const headers = { ...details.requestHeaders }

        if (ours && pass && url.origin === pass.apiOrigin) {
          headers.Authorization = `Bearer ${pass.token}`
        }

        callback({ requestHeaders: headers })
      }

      if (!ours || fresh()) {
        return send()
      }

      const timer = setTimeout(() => waiting.delete(release) && send(), PASS_WAIT_MS)

      const release = () => {
        clearTimeout(timer)
        send()
      }

      waiting.add(release)
      deps.askForPass(embedder)
    })
  }

  return {
    /** The pass the viewer's requests are signed with, from the app's own window. */
    sign(next: HostedArtifactPass): void {
      const apiOrigin = origin(next.apiOrigin)
      const portalOrigin = origin(next.portalOrigin)

      if (!apiOrigin || !portalOrigin || typeof next.token !== 'string' || !next.token) {
        return
      }

      pass = { apiOrigin, expiresAt: Number(next.expiresAt) || 0, portalOrigin, token: next.token }

      for (const release of [...waiting]) {
        waiting.delete(release)
        release()
      }
    },

    /** `will-attach-webview`: true when the tag names this partition, whose guests are settled here. */
    attach(event: Event, webPreferences: WebPreferences, params: AttachParams): boolean {
      if (params.partition !== HOSTED_ARTIFACT_PARTITION) {
        return false
      }

      if (!isViewerAddress(params.src ?? '', pass?.portalOrigin)) {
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

      embedders.set(guest.id, embedder)
      guest.once('destroyed', () => embedders.delete(guest.id))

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
        if (!isViewerAddress(url, pass?.portalOrigin)) {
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
        if (details.isMainFrame && !details.isSameDocument && !isViewerAddress(details.url, pass?.portalOrigin)) {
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
    askForPass: embedder => {
      if (!embedder.isDestroyed()) {
        embedder.send('hermes:hosted-artifact-pass-needed')
      }
    }
  })

  ipcMain.on('hermes:hosted-artifact-pass', (event, pass) => {
    if (event.sender.getType() === 'window' && event.senderFrame === event.sender.mainFrame) {
      guests.sign(pass)
    }
  })

  return guests
}
