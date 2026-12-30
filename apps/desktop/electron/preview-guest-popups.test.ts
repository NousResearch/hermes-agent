import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import type { Session, WebContents } from 'electron'
import { beforeEach, describe, test, vi } from 'vitest'

const windows: FakeWindow[] = []

interface Frame {
  frameTreeNodeId: number
  framesInSubtree: Frame[]
  origin: string
  parent: Frame | null
  processId: number
  routingId: number
}

let frames = 0

function frame(origin: string, parent: Frame | null = null): Frame {
  const id = ++frames
  const made: Frame = { frameTreeNodeId: id, framesInSubtree: [], origin, parent, processId: 1, routingId: id }

  for (let at: Frame | null = made; at; at = at.parent) {
    at.framesInSubtree.push(made)
  }

  return made
}

const SHOP = 'https://shop.example'

class FakeContents extends EventEmitter {
  static next = 1
  handler!: (details: Record<string, unknown>) => { action: string; createWindow?: (options: object) => unknown }
  id = FakeContents.next++
  ipc = new EventEmitter()
  mainFrame = frame(SHOP)
  sent: unknown[] = []
  constructor(readonly session?: Session) {
    super()
  }
  isDestroyed = () => false
  send = (channel: string, payload: unknown) => this.sent.push([channel, payload])
  setWindowOpenHandler(handler: FakeContents['handler']) {
    this.handler = handler
  }
}

class FakeWindow extends EventEmitter {
  static fromWebContents = () => null
  destroyed = false
  setMenu = vi.fn()
  show = vi.fn()
  showInactive = vi.fn()
  title = ''
  webContents: FakeContents
  constructor(readonly options: Record<string, unknown>) {
    super()
    this.webContents = options.webContents as FakeContents
    windows.push(this)
  }
  destroy() {
    this.destroyed = true
    this.emit('closed')
  }
  setTitle(title: string) {
    this.title = title
  }
}

const workArea = { height: 1000, width: 1600, x: 0, y: 0 }
vi.mock('electron', () => ({
  BrowserWindow: FakeWindow,
  screen: { getDisplayMatching: () => ({ workArea }), getPrimaryDisplay: () => ({ workArea }) }
}))

const { installPreviewGuestPopups, PREVIEW_GUEST_TAB_CHANNEL } = await import('./preview-guest-popups')
const { GESTURE_LIFE_MS, GUEST_PRESS_CHANNEL, GUEST_SPEND_CHANNEL } = await import('./preview-guest-gesture')
const { applyPreviewGuestAttachPrefs, PREVIEW_GUEST_PARTITION } = await import('./preview-guest-throttle')

const LINK = { disposition: 'foreground-tab', features: '', url: 'https://shop.example/item' }
const POPUP = { disposition: 'new-window', features: 'width=500,height=600', url: 'https://accounts.example/auth' }

function rig({ preview = true } = {}) {
  const session = { setPermissionCheckHandler() {}, setPermissionRequestHandler() {}, setDevicePermissionHandler() {} }

  if (preview) {
    applyPreviewGuestAttachPrefs({}, PREVIEW_GUEST_PARTITION, '/p.js', () => session as unknown as Session)
  }

  const guest = new FakeContents(session as unknown as Session)
  const embedder = new FakeContents()
  const openExternal = vi.fn()
  installPreviewGuestPopups(guest as unknown as WebContents, embedder as unknown as WebContents, {
    log: () => {},
    openExternal
  })

  return { embedder, guest, openExternal }
}

function click(contents: FakeContents, button = 'left') {
  contents.emit('before-mouse-event', {}, { button, type: 'mouseDown' })
  contents.emit('before-mouse-event', {}, { button, type: 'mouseUp' })
}

const key = (contents: FakeContents, input: object) => contents.emit('before-input-event', {}, { type: 'keyDown', ...input })

describe('installPreviewGuestPopups', () => {
  beforeEach(() => {
    vi.useRealTimers()
    windows.length = 0
  })

  test('nothing opens without a press, twice for one, after it expired, or on the page it led to', () => {
    vi.useFakeTimers()
    const { embedder, guest } = rig()
    const opens = () => guest.handler(POPUP).action === 'allow'

    assert.equal(opens(), false, 'on load')

    click(guest)
    assert.equal(opens(), true, 'the click itself')
    assert.equal(opens(), false, 'a second window from the same click')
    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseUp' })
    assert.equal(opens(), false, 'the release of a spent press')

    click(guest)
    vi.advanceTimersByTime(GESTURE_LIFE_MS)
    assert.equal(opens(), false, 'a timer long after the click')

    click(guest)
    guest.emit('did-navigate')
    assert.equal(opens(), false, 'the next page')

    guest.emit('before-mouse-event', {}, { type: 'mouseMove' })
    key(guest, { control: true, key: 'c' })
    key(guest, { isAutoRepeat: true, key: 'Enter' })
    assert.equal(guest.handler(LINK).action, 'deny')
    assert.deepEqual(embedder.sent, [])
  })

  // Real presses reach main first; the isolated preload in the pressed frame reports next.
  function pressIn(guest: FakeContents, senderFrame: Frame, link?: string) {
    click(guest)
    guest.ipc.emit(GUEST_PRESS_CHANNEL, { senderFrame }, 'pointerdown', link)
  }

  const from = (origin: string) => ({ ...POPUP, referrer: { url: origin && `${origin}/` } })

  test('an ad frame can neither use nor use up a click on the page', () => {
    const { guest } = rig()
    frame('https://ads.example', guest.mainFrame)
    const opens = (details: object) => guest.handler({ ...POPUP, ...details }).action === 'allow'

    pressIn(guest, guest.mainFrame)
    assert.equal(opens(from('https://ads.example')), false, 'the ad')
    assert.equal(opens(from('')), false, 'a frame that hides who it is')
    assert.equal(opens(from(SHOP)), true, 'the page, after both')

    // No report: nobody knows which frame was pressed, and this page has two parties.
    click(guest)
    assert.equal(opens(from(SHOP)), false)
    // A report with no press behind it is worth nothing.
    guest.emit('did-navigate')
    guest.ipc.emit(GUEST_PRESS_CHANNEL, { senderFrame: guest.mainFrame }, 'click')
    assert.equal(opens(from(SHOP)), false)
  })

  test('a press inside a frame counts for it, the page around it and its origin, not for its neighbours', () => {
    const { guest } = rig()
    const signIn = frame('https://accounts.example', guest.mainFrame)
    frame('https://ads.example', guest.mainFrame)
    const opens = (origin: string) => guest.handler(from(origin)).action === 'allow'

    pressIn(guest, signIn)
    assert.equal(opens('https://ads.example'), false)
    assert.equal(opens('https://accounts.example'), true)
    pressIn(guest, signIn)
    assert.equal(opens(SHOP), true)

    pressIn(guest, signIn)
    guest.emit('did-frame-navigate', {}, 'https://accounts.example/2', 200, '', false, 1, signIn.routingId)
    assert.equal(opens('https://accounts.example'), false, 'what that frame loaded next')
  })

  test('a blank referrer passes when one party fills the page, or for the very link that was clicked', () => {
    const { embedder, guest } = rig()

    pressIn(guest, guest.mainFrame)
    assert.equal(guest.handler(from('')).action, 'allow')

    // A sandboxed frame is another party, whatever address it came from.
    frame('null', guest.mainFrame)
    pressIn(guest, guest.mainFrame, LINK.url)
    guest.handler({ ...LINK, referrer: { url: '' }, url: 'https://ads.example/' })
    assert.deepEqual(embedder.sent, [])
    guest.handler({ ...LINK, referrer: { url: '' } })
    assert.equal(embedder.sent.length, 1)
  })

  test('the link the preload hands over spends the press, and gets nothing once it is spent', () => {
    const { guest } = rig()
    const ad = frame('https://ads.example', guest.mainFrame)

    const spend = (senderFrame: Frame) => {
      const event = { returnValue: undefined, senderFrame }
      guest.ipc.emit(GUEST_SPEND_CHANNEL, event)

      return event.returnValue
    }

    pressIn(guest, guest.mainFrame)
    assert.equal(spend(ad), false)
    assert.equal(spend(guest.mainFrame), true)
    assert.equal(guest.handler(from(SHOP)).action, 'deny')
    assert.equal(spend(guest.mainFrame), false)
  })

  test('a link becomes a tab, Ctrl or middle click the system browser, other schemes nothing', () => {
    const { embedder, guest, openExternal } = rig()

    key(guest, { key: 'Enter' })
    assert.deepEqual(guest.handler(LINK), { action: 'deny' })
    // Shift+click asks for a window but names no popup features.
    click(guest)
    guest.handler({ ...LINK, disposition: 'new-window' })
    const request = [PREVIEW_GUEST_TAB_CHANNEL, { guestId: guest.id, url: LINK.url }]
    assert.deepEqual(embedder.sent, [request, request])

    click(guest, 'middle')
    guest.handler({ ...LINK, disposition: 'background-tab' })
    assert.deepEqual(openExternal.mock.calls, [[LINK.url]])

    for (const url of ['mailto:a@b.example', 'file:///etc/passwd', 'javascript:alert(1)', 'data:text/html,x']) {
      click(guest)
      assert.deepEqual(guest.handler({ ...POPUP, url }), { action: 'deny' }, url)
    }

    assert.equal(embedder.sent.length, 2)
    assert.equal(openExternal.mock.calls.length, 1)
  })

  test('a popup is our own framed window that shows its origin, cannot stack, and closes with its page', () => {
    const { embedder, guest } = rig()

    // A blank popup is driven by its opener, and a form carries a body: both need the real window.
    click(guest)
    assert.equal(guest.handler({ ...LINK, url: 'about:blank' }).action, 'allow')
    click(guest)
    assert.equal(guest.handler({ ...LINK, postBody: {} }).action, 'allow')

    click(guest)
    const child = new FakeContents()
    const opened = guest.handler(POPUP)
    assert.equal(opened.createWindow?.({ frame: false, height: 1, kiosk: true, webContents: child, width: 9999 }), child)

    const [popup] = windows
    assert.equal(popup.options.frame, undefined)
    assert.equal(popup.options.kiosk, undefined)
    assert.deepEqual([popup.options.width, popup.options.height], [1100, 360])

    child.emit('did-navigate', {}, 'https://accounts.example/auth?x=1')
    assert.equal(popup.title, 'https://accounts.example')

    const preventDefault = vi.fn()
    popup.emit('page-title-updated', { preventDefault })
    child.emit('will-navigate', { preventDefault, url: 'file:///etc/passwd' })
    child.emit('will-navigate', { preventDefault, url: 'https://accounts.example/done' })
    assert.equal(preventDefault.mock.calls.length, 2)

    click(child)
    assert.deepEqual(child.handler(POPUP), { action: 'deny' })
    click(child)
    child.handler(LINK)
    assert.equal(embedder.sent.length, 1)

    guest.emit('destroyed')
    assert.equal(popup.destroyed, true)
  })

  test('a guest outside the preview family opens nothing, click or not', () => {
    const { embedder, guest } = rig({ preview: false })

    click(guest)
    assert.deepEqual(guest.handler(POPUP), { action: 'deny' })
    assert.deepEqual(guest.handler(LINK), { action: 'deny' })
    assert.deepEqual(embedder.sent, [])
  })
})
