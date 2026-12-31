import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import type { Session, WebContents } from 'electron'
import { beforeEach, describe, test, vi } from 'vitest'

import type { PreviewSignInAnswer, PreviewSignInEvent } from './preview-guest-sign-in'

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
  static focused: FakeWindow | null = null
  static fromWebContents = (): FakeWindow | null => null
  static getFocusedWindow = () => FakeWindow.focused
  destroyed = false
  focus = vi.fn()
  hide = vi.fn(() => {
    this.visible = false
  })
  isDestroyed = () => this.destroyed
  isFocused = () => FakeWindow.focused === this
  visible = false
  isVisible = () => this.visible
  getParentWindow = () => this.options.parent
  setMenu = vi.fn()
  show = vi.fn(() => {
    this.visible = true
  })
  showInactive = vi.fn(() => {
    this.visible = true
  })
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
const blockNativePrint = vi.hoisted(() => vi.fn())
vi.mock('./preview-guest-print-block', async original => ({ ...(await original<object>()), blockNativePrint }))

vi.mock('electron', () => ({
  BrowserWindow: FakeWindow,
  screen: { getDisplayMatching: () => ({ workArea }), getPrimaryDisplay: () => ({ workArea }) }
}))

const { acceptPreviewCertificate, watchPreviewGuestCertificates } = await import('./preview-guest-certificates')
const { focusedAppWindow, installPreviewGuestPopups, PREVIEW_GUEST_POPUP_CHANNEL, PREVIEW_GUEST_TAB_CHANNEL } =
  await import('./preview-guest-popups')
const { notePreviewGuestHidden } = await import('./preview-guest-offscreen')
const { answerPreviewSignIn, PREVIEW_SIGN_IN_CHANNEL } = await import('./preview-guest-sign-in')
const { GESTURE_LIFE_MS, GUEST_PRESS_CHANNEL, GUEST_SPEND_CHANNEL } = await import('./preview-guest-gesture')
const { applyPreviewGuestAttachPrefs, PREVIEW_GUEST_PARTITION } = await import('./preview-guest-throttle')

const LINK = { disposition: 'foreground-tab', features: '', url: 'https://shop.example/item' }
const POPUP = { disposition: 'new-window', features: 'width=500,height=600', url: 'https://accounts.example/auth' }

function rig({ preview = true } = {}) {
  const session = {
    getUserAgent: () => '',
    setDevicePermissionHandler() {},
    setPermissionCheckHandler() {},
    setPermissionRequestHandler() {},
    webRequest: { onSendHeaders() {} }
  }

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
    vi.useFakeTimers()
    windows.length = 0
  })

  test('nothing opens without a press, twice for one, after it expired, or on the page it led to', () => {
    const { embedder, guest } = rig()
    const opens = () => guest.handler(POPUP).action === 'allow'

    assert.equal(opens(), false, 'on load')

    click(guest)
    assert.equal(opens(), true, 'the click itself')
    assert.equal(opens(), false, 'a second window from the same click')
    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseUp' })
    assert.equal(opens(), false, 'the release of a spent press')

    // Shift goes down, the click opens nothing, and Shift comes up after the click ran out.
    key(guest, { code: 'ShiftLeft', key: 'Shift' })
    click(guest)
    vi.advanceTimersByTime(GESTURE_LIFE_MS - 1)
    key(guest, { code: 'ShiftLeft', key: 'Shift', type: 'keyUp' })
    vi.advanceTimersByTime(1)
    assert.equal(opens(), false, 'another key coming up')
    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseUp' })
    assert.equal(opens(), false, 'its own button coming up after it expired')

    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseDown' })
    vi.advanceTimersByTime(GESTURE_LIFE_MS - 1)
    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseUp' })
    vi.advanceTimersByTime(GESTURE_LIFE_MS - 1)
    assert.equal(opens(), true, 'a long press, from its release')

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
    vi.advanceTimersByTime(100)
    click(guest)
    report(guest, senderFrame, 'mouse', Date.now(), link)
  }

  const report = (guest: FakeContents, senderFrame: Frame, kind: string, at: number, link?: string) =>
    guest.ipc.emit(GUEST_PRESS_CHANNEL, { senderFrame }, kind, at, link)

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
    report(guest, guest.mainFrame, 'mouse', Date.now())
    assert.equal(opens(from(SHOP)), false)
  })

  // The ad was pressed first and stalls, so its report arrives during the page's own press.
  test.each(['mouse', 'key'])('a late %s report from a stalled ad cannot claim a newer press', kind => {
    const { guest } = rig()
    const ad = frame('https://ads.example', guest.mainFrame)
    const opens = (origin: string) => guest.handler(from(origin)).action === 'allow'

    const pressAdThenPage = () => {
      vi.advanceTimersByTime(100)
      const at = Date.now()
      kind === 'key' ? key(guest, { code: 'KeyA', key: 'a' }) : click(guest)
      vi.advanceTimersByTime(100)
      click(guest)

      return () => report(guest, ad, kind, at)
    }

    const lateAfterPage = pressAdThenPage()
    report(guest, guest.mainFrame, 'mouse', Date.now())
    lateAfterPage()
    assert.equal(opens('https://ads.example'), false)
    assert.equal(opens(SHOP), true)

    pressAdThenPage()()
    assert.equal(opens('https://ads.example'), false, 'before the page has reported')
    report(guest, guest.mainFrame, 'mouse', Date.now())
    assert.equal(opens(SHOP), true)
  })

  test('main being busy does not cost the page its press, and a tap in another process is not the one main saw', () => {
    const { guest } = rig()
    const ad = { ...frame('https://ads.example', guest.mainFrame), processId: 2 }
    const opens = () => guest.handler(from(SHOP)).action === 'allow'

    vi.advanceTimersByTime(1000)
    const pressedAt = Date.now()
    vi.advanceTimersByTime(300)
    click(guest)
    report(guest, guest.mainFrame, 'mouse', pressedAt)
    assert.equal(opens(), true)

    vi.advanceTimersByTime(100)
    guest.emit('input-event', {}, { type: 'gestureTap' })
    report(guest, ad, 'touch', Date.now())
    assert.equal(opens(), false)
    report(guest, guest.mainFrame, 'touch', Date.now())
    assert.equal(opens(), true)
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

    // Its page cannot reach the system's print panel either.
    assert.deepEqual(blockNativePrint.mock.calls.at(-1), [child])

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
    assert.deepEqual(embedder.sent, [
      [PREVIEW_GUEST_POPUP_CHANNEL, guest.id],
      [PREVIEW_GUEST_TAB_CHANNEL, { guestId: guest.id, url: LINK.url }]
    ])

    guest.emit('destroyed')
    assert.equal(popup.destroyed, true)
  })

  test('a popup takes the focus only when its page is in front, and never stands in for a Hermes window', () => {
    const { embedder, guest } = rig()
    const app = Object.assign(new FakeWindow({ webContents: embedder }), {
      getBounds: () => workArea,
      isFocused: () => true
    })
    vi.spyOn(FakeWindow, 'fromWebContents').mockReturnValue(app)
    const child = new FakeContents()

    click(guest)
    guest.handler(POPUP).createWindow?.({ webContents: child })
    const popup = windows[1]
    assert.equal(popup.show.mock.calls.length, 0)
    assert.equal(popup.showInactive.mock.calls.length, 1)

    // The renderer answers for the page's own chat (src/store/preview-page-tab.ts).
    embedder.ipc.emit(PREVIEW_GUEST_POPUP_CHANNEL, {}, guest.id + 1)
    assert.equal(popup.focus.mock.calls.length, 0)
    embedder.ipc.emit(PREVIEW_GUEST_POPUP_CHANNEL, {}, guest.id)
    assert.equal(popup.focus.mock.calls.length, 1)

    FakeWindow.focused = popup
    assert.equal(focusedAppWindow(), app)
    FakeWindow.focused = app
    assert.equal(focusedAppWindow(), app)

    child.send('hermes:anything', {})
    assert.deepEqual(child.sent, [])

    popup.destroy()
    assert.equal(embedder.ipc.listenerCount(PREVIEW_GUEST_POPUP_CHANNEL), 0)
  })

  test('a popup opens the local site whose certificate the user accepted in the tab, and no other', () => {
    const { embedder, guest } = rig()
    const local = 'https://localhost:8443/'

    const opens = (contents: FakeContents, url: string) => {
      const answer = vi.fn()
      const error = 'net::ERR_CERT_COMMON_NAME_INVALID'
      contents.emit('certificate-error', { preventDefault() {} }, url, error, { fingerprint: 'one' }, answer, true)

      return answer.mock.lastCall?.[0]
    }

    Object.assign(guest, { hostWebContents: embedder })
    watchPreviewGuestCertificates(guest as unknown as WebContents)
    assert.equal(opens(guest, local), false)
    assert.equal(acceptPreviewCertificate(embedder as unknown as WebContents, guest as unknown as WebContents), true)

    click(guest)
    const child = new FakeContents(guest.session)
    guest.handler(POPUP).createWindow!({ webContents: child })

    assert.equal(opens(child, local), true)
    assert.equal(opens(child, 'https://localhost:9443/'), undefined)
    assert.equal(opens(child, 'https://shop.example:9443/'), false)
  })

  describe('a page no window may show moves to a tab beside its opener, once', () => {
    function popupAt(url: string) {
      const { embedder, guest } = rig()
      click(guest)
      const child = new FakeContents(guest.session)
      guest.handler(POPUP).createWindow!({ webContents: child })
      child.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false, url })

      return { child, popup: windows[0], tabs: () => embedder.sent.slice(1), wanted: [[PREVIEW_GUEST_TAB_CHANNEL, { guestId: guest.id, url }]] }
    }

    test('for a refused certificate of the page, not of a frame or for another failure', () => {
      const url = 'https://localhost:8443/auth'
      const { child, popup, tabs, wanted } = popupAt(url)
      child.emit('did-fail-load', {}, -202, 'ERR_CERT_AUTHORITY_INVALID', 'https://ads.example/', false)
      child.emit('did-fail-load', {}, -102, 'ERR_CONNECTION_REFUSED', url, true)
      assert.deepEqual(tabs(), [])

      child.emit('did-fail-load', {}, -202, 'ERR_CERT_AUTHORITY_INVALID', url, true)
      assert.deepEqual(tabs(), wanted)
      vi.runAllTimers()
      assert.equal(popup.destroyed, true)
    })
  })

  function askingPopup() {
    const { embedder, guest } = rig()
    const headers: { sent?: (details: unknown) => void } = {}
    const webRequest = { onSendHeaders: (_filter: unknown, listener: (details: unknown) => void) => (headers.sent = listener) }
    Object.assign(guest, { getType: () => 'webview', hostWebContents: embedder })
    Object.assign(guest.session!, { webRequest })
    click(guest)
    const child = new FakeContents(guest.session)
    Object.assign(child, { isLoadingMainFrame: () => true, mainFrame: { ...child.mainFrame, url: 'about:blank' } })
    guest.handler(POPUP).createWindow!({ webContents: child })
    const [popup] = windows

    const asked = () =>
      (embedder.sent.findLast(([channel]: any) => channel === PREVIEW_SIGN_IN_CHANNEL) as any)?.[1] as PreviewSignInEvent

    const answer = (credentials: PreviewSignInAnswer) =>
      answerPreviewSignIn(
        embedder as unknown as WebContents,
        guest as unknown as WebContents,
        asked().request!.id,
        credentials
      )

    const sent = (details: object) => headers.sent!({ webContents: child, ...details })

    const open = (to: string) => {
      child.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false, url: to })
      sent({ resourceType: 'mainFrame', url: to })
    }

    const challenge = (to: string, isProxy = false) => {
      const callback = vi.fn()
      child.emit('login', { preventDefault() {} }, { isRequestForNavigation: true, url: to }, { isProxy, realm: 'r' }, callback)

      return callback
    }

    const refuseCertificate = (to: string) => {
      const callback = vi.fn()
      const error = 'net::ERR_CERT_COMMON_NAME_INVALID'
      child.emit('certificate-error', { preventDefault() {} }, to, error, { fingerprint: to }, callback, true)

      return callback
    }

    const hideOpener = () =>
      notePreviewGuestHidden(embedder as unknown as WebContents, guest as unknown as WebContents, true)

    const moved = () => embedder.sent.filter(([channel]: any) => channel === PREVIEW_GUEST_TAB_CHANNEL).map((call: any) => call[1].url)

    return { answer, asked, challenge, child, embedder, guest, hideOpener, moved, open, popup, refuseCertificate, sent }
  }

  describe('what a popup cannot ask is asked in the tab that opened it', () => {
    const url = 'https://accounts.example/auth?x=1'

    test('an HTTP password goes to the request that waits for it, in the popup', () => {
      const { answer, asked, child, embedder, guest, popup, sent } = askingPopup()
      const callback = vi.fn()
      const preventDefault = vi.fn()
      sent({ resourceType: 'mainFrame', url })
      child.emit('login', { preventDefault }, { isRequestForNavigation: true, url }, { isProxy: false, realm: 'r' }, callback)

      assert.equal(preventDefault.mock.calls.length, 1)
      assert.deepEqual([asked().webContentsId, asked().request?.origin, asked().request?.popup], [guest.id, 'https://accounts.example', true])
      // It is not the page the tab's address bar names.
      assert.equal(asked().request?.address, undefined)
      assert.equal(popup.isVisible(), false)

      answer({ password: 'p', username: 'u' })
      assert.deepEqual(callback.mock.calls, [['u', 'p']])
      assert.equal(asked().request, null)
      assert.equal(popup.isVisible(), true)
      assert.equal(popup.destroyed, false)
      assert.equal(embedder.sent.some(([channel]: any) => channel === PREVIEW_GUEST_TAB_CHANNEL), false)
    })

    test.each([
      [true, { password: '', username: '' }],
      [false, null]
    ])('a local certificate waits for the user: %s', (trusted, credentials) => {
      const { answer, asked, child, popup } = askingPopup()
      const callback = vi.fn()
      const local = 'https://localhost:8443/auth'
      const error = 'net::ERR_CERT_COMMON_NAME_INVALID'
      child.emit('certificate-error', { preventDefault() {} }, local, error, { fingerprint: 'one' }, callback, true)

      assert.deepEqual([asked().request?.certificate, asked().request?.origin], [true, 'https://localhost:8443'])
      assert.equal(callback.mock.calls.length, 0)
      answer(credentials)
      assert.deepEqual(callback.mock.calls, [[trusted]])
      vi.runAllTimers()
      assert.equal(popup.destroyed, !trusted)
    })
  })

  describe('while the tab that opened a popup is hidden', () => {
    const url = 'https://accounts.example/auth?x=1#start'

    test('its password question moves to a tab, but not one of a frame or a proxy', () => {
      const { challenge, hideOpener, moved, open, popup } = askingPopup()
      hideOpener()
      open(url)
      challenge('https://ads.example/frame')
      challenge('https://accounts.example/auth?x=1', true)
      assert.deepEqual(moved(), [])

      challenge('https://accounts.example/auth?x=1')
      assert.deepEqual(moved(), [url])
      vi.runAllTimers()
      assert.equal(popup.destroyed, true)
    })

    test.each(['password', 'certificate'])('a %s question that comes just before main hears of it moves too', kind => {
      const { answer, challenge, moved, open, popup, refuseCertificate } = askingPopup()
      const local = 'https://localhost:9444/auth'
      open(local)
      const callback = kind === 'password' ? challenge(local) : refuseCertificate(local)

      // The pane is not on screen and says so by itself.
      answer('unseen')
      assert.deepEqual(callback.mock.calls, [kind === 'password' ? [] : [false]])
      assert.deepEqual(moved(), [local])
      vi.runAllTimers()
      assert.equal(popup.destroyed, true)
    })
  })

  describe('a certificate question that ends without the user refusing it leaves the popup open', () => {
    const local = 'https://localhost:9445/auth'

    test.each<[string, (tab: ReturnType<typeof askingPopup>) => void]>([
      ['the page goes on by itself', ({ open }) => open('https://next.example/')],
      ['loading is stopped', ({ child }) => {
        Object.assign(child, { isLoadingMainFrame: () => false })
        child.emit('did-stop-loading')
      }],
      ['the page crashes', ({ child }) => child.emit('render-process-gone')]
    ])('when %s', (_name, happens) => {
      const tab = askingPopup()
      tab.open(local)
      const callback = tab.refuseCertificate(local)
      happens(tab)

      assert.deepEqual(callback.mock.calls, [[false]])
      vi.runAllTimers()
      assert.equal(tab.popup.destroyed, false)
      assert.equal(tab.popup.isVisible(), true)
    })

    test('and Cancel on a password before it brings it up instead of answering it', () => {
      const { answer, asked, challenge, open, popup, refuseCertificate } = askingPopup()
      open('https://accounts.example/auth')
      challenge('https://accounts.example/auth')
      const callback = refuseCertificate(local)

      answer(null)
      assert.equal(callback.mock.calls.length, 0)
      assert.equal(asked().request?.certificate, true)
      answer(null)
      vi.runAllTimers()
      assert.equal(popup.destroyed, true)
    })
  })

  test('a guest outside the preview family opens nothing, click or not', () => {
    const { embedder, guest } = rig({ preview: false })

    click(guest)
    assert.deepEqual(guest.handler(POPUP), { action: 'deny' })
    assert.deepEqual(guest.handler(LINK), { action: 'deny' })
    assert.deepEqual(embedder.sent, [])
  })
})
