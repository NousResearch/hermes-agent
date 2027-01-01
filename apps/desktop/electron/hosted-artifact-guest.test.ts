import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import type { Event, Session, WebContents, WebPreferences } from 'electron'
import { test, vi } from 'vitest'

import { createHostedArtifactGuests, HOSTED_ARTIFACT_PARTITION } from './hosted-artifact-guest'

const PORTAL = 'https://portal.example.test'
const SERVICE = 'https://artifacts.example.test'
const VIEWER = `${PORTAL}/a/art_abc123?view=host`
const OUTSIDE = 'https://elsewhere.example.test/page'
const STAGING_PORTAL = 'https://portal.staging.example.test'
const STAGING_SERVICE = 'https://artifacts.staging.example.test'
const SOON = () => Date.now() + 300_000

type SendHeaders = (
  details: { frame: unknown; requestHeaders: Record<string, string>; url: string; webContents: unknown },
  callback: (answer: { requestHeaders: Record<string, string> }) => void
) => void

/** The partition's session, as far as the guest's rules touch it: it records each handler it is given. */
class FakeSession extends EventEmitter {
  checkPermission!: (contents: unknown, permission: string) => boolean
  deviceAllowed!: () => boolean
  requestPermission!: (contents: unknown, permission: string, callback: (granted: boolean) => void) => void
  sendHeaders!: SendHeaders
  webRequest = { onBeforeSendHeaders: (handler: SendHeaders) => void (this.sendHeaders = handler) }
  setDevicePermissionHandler = (handler: () => boolean) => void (this.deviceAllowed = handler)
  setPermissionCheckHandler = (handler: FakeSession['checkPermission']) => void (this.checkPermission = handler)
  setPermissionRequestHandler = (handler: FakeSession['requestPermission']) => void (this.requestPermission = handler)
}

class FakeGuest extends EventEmitter {
  mainFrame: { name: string; url: string }
  openWindow!: (details: { url: string }) => { action: string }
  stop = vi.fn()
  constructor(
    readonly session: unknown,
    readonly id = 7,
    shows = VIEWER
  ) {
    super()
    this.mainFrame = { name: 'viewer', url: shows }
  }
  isDestroyed = () => false
  setWindowOpenHandler(handler: FakeGuest['openWindow']) {
    this.openWindow = handler
  }
}

const event = () => ({ preventDefault: vi.fn() })
const stopped = (happening: { preventDefault: ReturnType<typeof vi.fn> }) =>
  happening.preventDefault.mock.calls.length > 0

test('a hosted artifact guest loads only the viewer, is granted nothing, opens nothing by itself, and only its own top frame is signed, with the pass of the connection that opened it', () => {
  const session = new FakeSession()
  const openExternal = vi.fn()

  const askForPass = vi.fn()

  const guests = createHostedArtifactGuests({
    askForPass,
    log: vi.fn(),
    openExternal,
    session: () => session as unknown as Session
  })

  guests.sign({ apiOrigin: SERVICE, expiresAt: SOON(), owner: 'home', portalOrigin: PORTAL, token: 'the-pass' })

  // Attaching: another partition is not this guest's business; on this one only the viewer attaches,
  // and the tag's own attributes decide nothing.
  const attach = (partition: string, src: string) => {
    const attaching = event()
    const preferences = { nodeIntegration: true, preload: '/app/preload.js', sandbox: false } as WebPreferences
    const params = { allowpopups: 'true', partition, preload: '/app/preload.js', src }
    const ours = guests.attach(attaching as unknown as Event, preferences, params)

    return { ours, params, preferences, refused: stopped(attaching) }
  }

  assert.equal(attach('persist:hermes-preview', OUTSIDE).ours, false)
  assert.equal(attach(HOSTED_ARTIFACT_PARTITION, OUTSIDE).refused, true)
  assert.equal(attach(HOSTED_ARTIFACT_PARTITION, `${PORTAL}/a/art_abc123?view=account`).refused, true)

  const viewer = attach(HOSTED_ARTIFACT_PARTITION, VIEWER)

  assert.deepEqual([viewer.ours, viewer.refused], [true, false])
  assert.deepEqual(
    [viewer.preferences.preload, viewer.params.preload, viewer.params.allowpopups],
    [undefined, undefined, undefined]
  )
  assert.deepEqual(
    [viewer.preferences.sandbox, viewer.preferences.contextIsolation, viewer.preferences.nodeIntegration],
    [true, true, false]
  )

  // Every permission is refused, asked or checked, and no device is handed over.
  const granted = vi.fn()

  session.requestPermission(null, 'media', granted)
  assert.deepEqual(granted.mock.calls, [[false]])
  assert.equal(session.checkPermission(null, 'clipboard-read'), false)
  assert.equal(session.deviceAllowed(), false)

  const guest = new FakeGuest(session)
  const embedder = new EventEmitter()

  const window = embedder as unknown as WebContents

  assert.equal(guests.lock(guest as unknown as WebContents, window), true)
  guests.bind(guest.id, 'home', window)

  // No window opens. Another address reaches the person's browser only after a press of theirs, once.
  assert.deepEqual(guest.openWindow({ url: OUTSIDE }), { action: 'deny' })
  assert.equal(openExternal.mock.calls.length, 0)
  guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseDown' })
  assert.deepEqual(guest.openWindow({ url: OUTSIDE }), { action: 'deny' })
  guest.openWindow({ url: OUTSIDE })
  assert.deepEqual(openExternal.mock.calls, [[OUTSIDE]])

  // The guest stays on the viewer: it may go to another artifact's viewer and nowhere else.
  const leaving = { ...event(), url: OUTSIDE }
  const staying = { ...event(), url: `${PORTAL}/a/art_other9?view=host` }
  const nesting = event()

  guest.emit('will-navigate', leaving)
  guest.emit('will-navigate', staying)
  guest.emit('will-attach-webview', nesting)
  assert.deepEqual([stopped(leaving), stopped(staying), stopped(nesting)], [true, false, true])

  // The pass goes on the requests of the viewer's own top frame to the Artifacts service, and on no
  // other: not the artifact's frame one level down, not another address, not another path.
  const asks = (from: FakeGuest, frame: unknown, url: string) => {
    const request = { answered: false, authorization: undefined as string | undefined }

    session.sendHeaders({ frame, requestHeaders: {}, url, webContents: from }, answer => {
      request.answered = true
      request.authorization = answer.requestHeaders.Authorization
    })

    return request
  }

  const sent = (frame: unknown, url: string) => asks(guest, frame, url).authorization

  assert.equal(sent(guest.mainFrame, `${SERVICE}/v1/artifacts/art_abc123`), 'Bearer the-pass')
  assert.equal(sent({ name: 'the artifact', url: VIEWER }, `${SERVICE}/v1/artifacts/art_abc123`), undefined)
  assert.equal(sent(guest.mainFrame, 'https://elsewhere.example.test/v1/artifacts'), undefined)
  assert.equal(sent(guest.mainFrame, `${SERVICE}/internal/policy`), undefined)

  // A second connection, signed in to another account on the same Portal: its viewer's requests carry its
  // own pass, and the first viewer's keep theirs.
  const shown = (id: number, owner: null | string, page = VIEWER) => {
    const other = new FakeGuest(session, id, page)

    guests.lock(other as unknown as WebContents, window)

    if (owner) {
      guests.bind(id, owner, window)
    }

    return other
  }

  const listing = `${SERVICE}/v1/artifacts`

  guests.sign({ apiOrigin: SERVICE, expiresAt: SOON(), owner: 'work', portalOrigin: PORTAL, token: 'work-pass' })

  const work = shown(8, 'work')

  assert.equal(asks(work, work.mainFrame, listing).authorization, 'Bearer work-pass')
  assert.equal(sent(guest.mainFrame, listing), 'Bearer the-pass')

  // A guest is named once: it never changes account.
  guests.bind(guest.id, 'work', window)
  assert.equal(sent(guest.mainFrame, listing), 'Bearer the-pass')

  // A third connection lives on another Portal and service. Its viewer attaches; a viewer of the first
  // connection neither goes there nor has its pass put on a request to that service, or sent from that page.
  guests.sign({
    apiOrigin: STAGING_SERVICE,
    expiresAt: SOON(),
    owner: 'staging',
    portalOrigin: STAGING_PORTAL,
    token: 'staging-pass'
  })

  const stagingViewer = `${STAGING_PORTAL}/a/art_abc123?view=host`
  const crossing = { ...event(), url: stagingViewer }

  assert.equal(attach(HOSTED_ARTIFACT_PARTITION, stagingViewer).refused, false)
  guest.emit('will-navigate', crossing)
  assert.equal(stopped(crossing), true)
  assert.equal(sent(guest.mainFrame, `${STAGING_SERVICE}/v1/artifacts`), undefined)

  const staging = shown(9, 'staging', stagingViewer)

  assert.equal(asks(staging, staging.mainFrame, `${STAGING_SERVICE}/v1/artifacts`).authorization, 'Bearer staging-pass')
  assert.equal(asks(staging, staging.mainFrame, listing).authorization, undefined)

  const astray = shown(10, 'home', stagingViewer)

  assert.equal(asks(astray, astray.mainFrame, listing).authorization, undefined)

  // A pass that has run out: the request waits, only that guest's viewer is asked, and another
  // connection's answer does not let it go.
  askForPass.mockClear()
  guests.sign({ apiOrigin: SERVICE, expiresAt: Date.now() - 1, owner: 'work', portalOrigin: PORTAL, token: 'old' })

  const waiting = asks(work, work.mainFrame, listing)

  assert.deepEqual([waiting.answered, askForPass.mock.calls], [false, [[window, work.id]]])
  assert.equal(sent(guest.mainFrame, listing), 'Bearer the-pass')
  guests.sign({ apiOrigin: SERVICE, expiresAt: SOON(), owner: 'home', portalOrigin: PORTAL, token: 'the-pass' })
  assert.equal(waiting.answered, false)
  guests.sign({ apiOrigin: SERVICE, expiresAt: SOON(), owner: 'work', portalOrigin: PORTAL, token: 'work-pass-2' })
  assert.equal(waiting.authorization, 'Bearer work-pass-2')

  // A guest not yet named waits the same way, unsigned, until the window that shows it names it: no
  // other window can.
  askForPass.mockClear()

  const unnamed = shown(11, null)
  const early = asks(unnamed, unnamed.mainFrame, listing)

  assert.deepEqual([early.answered, askForPass.mock.calls], [false, [[window, unnamed.id]]])
  guests.bind(unnamed.id, 'work', new EventEmitter() as unknown as WebContents)
  assert.equal(early.answered, false)
  guests.bind(unnamed.id, 'work', window)
  assert.equal(early.authorization, 'Bearer work-pass-2')
})
