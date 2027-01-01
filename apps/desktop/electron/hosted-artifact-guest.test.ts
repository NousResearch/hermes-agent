import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import type { Event, Session, WebContents, WebPreferences } from 'electron'
import { test, vi } from 'vitest'

import { createHostedArtifactGuests, HOSTED_ARTIFACT_PARTITION } from './hosted-artifact-guest'

const PORTAL = 'https://portal.example.test'
const SERVICE = 'https://artifacts.example.test'
const VIEWER = `${PORTAL}/a/art_abc123?view=host`
const OUTSIDE = 'https://elsewhere.example.test/page'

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
  id = 7
  mainFrame = { name: 'viewer' }
  openWindow!: (details: { url: string }) => { action: string }
  stop = vi.fn()
  constructor(readonly session: unknown) {
    super()
  }
  isDestroyed = () => false
  setWindowOpenHandler(handler: FakeGuest['openWindow']) {
    this.openWindow = handler
  }
}

const event = () => ({ preventDefault: vi.fn() })
const stopped = (happening: { preventDefault: ReturnType<typeof vi.fn> }) =>
  happening.preventDefault.mock.calls.length > 0

test('a hosted artifact guest loads only the viewer, is granted nothing, opens nothing by itself, and only its own top frame is signed', () => {
  const session = new FakeSession()
  const openExternal = vi.fn()

  const guests = createHostedArtifactGuests({
    askForPass: vi.fn(),
    log: vi.fn(),
    openExternal,
    session: () => session as unknown as Session
  })

  guests.sign({ apiOrigin: SERVICE, expiresAt: Date.now() + 300_000, portalOrigin: PORTAL, token: 'the-pass' })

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

  assert.equal(guests.lock(guest as unknown as WebContents, embedder as unknown as WebContents), true)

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
  const sent = (frame: unknown, url: string) => {
    let headers: Record<string, string> = {}

    session.sendHeaders({ frame, requestHeaders: {}, url, webContents: guest }, answer => {
      headers = answer.requestHeaders
    })

    return headers.Authorization
  }

  assert.equal(sent(guest.mainFrame, `${SERVICE}/v1/artifacts/art_abc123`), 'Bearer the-pass')
  assert.equal(sent({ name: 'the artifact' }, `${SERVICE}/v1/artifacts/art_abc123`), undefined)
  assert.equal(sent(guest.mainFrame, 'https://elsewhere.example.test/v1/artifacts'), undefined)
  assert.equal(sent(guest.mainFrame, `${SERVICE}/internal/policy`), undefined)
})
