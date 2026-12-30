import { EventEmitter } from 'node:events'

import type { Session, WebContents } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { notePreviewGuestHidden } from './preview-guest-offscreen'
import {
  answerPreviewPermission,
  installPreviewGuestPermissionPolicy,
  isPreviewGuestPermissionAllowed,
  notePreviewGuestMachine,
  type PreviewPermissionEvent,
  stopPreviewCapture,
  watchPreviewGuestPermissions
} from './preview-guest-permissions'

type RequestHandler = (
  webContents: unknown,
  permission: string,
  callback: (granted: boolean) => void,
  details: unknown
) => void
type CheckHandler = (webContents: unknown, permission: string, origin: string, details: unknown) => boolean

function fakeSession() {
  let requestHandler: RequestHandler | undefined
  let checkHandler: CheckHandler | undefined

  const session = {
    setPermissionRequestHandler: vi.fn((handler: RequestHandler) => {
      requestHandler = handler
    }),
    setPermissionCheckHandler: vi.fn((handler: CheckHandler) => {
      checkHandler = handler
    })
  } as unknown as Session

  return { session, request: () => requestHandler!, check: () => checkHandler! }
}

describe('isPreviewGuestPermissionAllowed', () => {
  it('allows fullscreen and clipboard writes so media and Copy buttons keep working', () => {
    expect(isPreviewGuestPermissionAllowed('fullscreen')).toBe(true)
    expect(isPreviewGuestPermissionAllowed('automatic-fullscreen')).toBe(true)
    expect(isPreviewGuestPermissionAllowed('clipboard-sanitized-write')).toBe(true)
  })

  it('denies capture, location, notifications and clipboard reads', () => {
    for (const permission of [
      'media',
      'audioCapture',
      'videoCapture',
      'geolocation',
      'notifications',
      'clipboard-read',
      'openExternal'
    ]) {
      expect(isPreviewGuestPermissionAllowed(permission)).toBe(false)
    }
  })
})

describe('installPreviewGuestPermissionPolicy', () => {
  it('grants fullscreen and refuses capture through the request handler', () => {
    const { session, request } = fakeSession()
    installPreviewGuestPermissionPolicy(session)

    const capture = vi.fn()
    request()({}, 'media', capture, {})
    expect(capture).toHaveBeenLastCalledWith(false)

    const fullscreen = vi.fn()
    request()({}, 'fullscreen', fullscreen, {})
    expect(fullscreen).toHaveBeenLastCalledWith(true)
  })

  it('answers the check handler with the same policy', () => {
    const { session, check } = fakeSession()
    installPreviewGuestPermissionPolicy(session)

    expect(check()({}, 'geolocation', 'https://preview.test', {})).toBe(false)
    expect(check()({}, 'automatic-fullscreen', 'https://preview.test', {})).toBe(true)
  })
})

const SITE = 'https://meet.test'
let nextGuestId = 500

function openTab({ jar = fakeSession(), page = `${SITE}/room`, shown = true, system = vi.fn(async () => true) } = {}) {
  let read!: (event: unknown, name: string) => string
  const owner = { isDestroyed: () => false, send: vi.fn() }
  const sender = owner as unknown as WebContents
  const guest = Object.assign(new EventEmitter(), {
    getType: () => 'webview',
    hostWebContents: owner,
    id: ++nextGuestId,
    ipc: { handle: (_channel: string, handler: typeof read) => (read = handler) },
    isDestroyed: () => false,
    mainFrame: { url: page },
    reload: vi.fn(),
    session: jar.session
  }) as unknown as EventEmitter & WebContents

  installPreviewGuestPermissionPolicy(jar.session)
  watchPreviewGuestPermissions(guest, system)

  if (shown) {
    notePreviewGuestHidden(sender, guest, false)
  }

  const last = () => owner.send.mock.lastCall?.[1] as PreviewPermissionEvent | undefined

  /** getUserMedia, from the page itself unless `from` names another frame's site. */
  const ask = (mediaTypes: string[], from = new URL(page).origin) => {
    const callback = vi.fn()
    jar.request()(guest, 'media', callback, { mediaTypes, securityOrigin: `${from}/` })

    return callback
  }

  const answer = async (allow: boolean | null, id = last()?.request?.id) => {
    answerPreviewPermission(sender, guest, id, allow)
    await new Promise(resolve => setImmediate(resolve))
  }

  const check = (mediaType: string, from = SITE) =>
    jar.check()(guest, 'media', `${from}/`, { mediaType, securityOrigin: `${from}/` })

  const navigate = (url = page) => {
    guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
    Object.assign(guest.mainFrame, { url })
    guest.emit('did-navigate')
  }

  /** A frame's own page, as its preload talks to main. */
  const frame = (origin = new URL(page).origin) => {
    const senderFrame = { detached: false, isDestroyed: () => false, origin, send: vi.fn() }

    return { reads: (name = 'camera') => read({ senderFrame }, name), told: senderFrame.send }
  }

  return { answer, ask, check, frame, guest, last, navigate, sender }
}

describe('camera and microphone', () => {
  it('holds the request until the user allows it, then keeps the answer for the site in that jar only', async () => {
    const jar = fakeSession()
    const tab = openTab({ jar })
    const callback = tab.ask(['audio', 'video'])

    expect(callback).not.toHaveBeenCalled()
    expect(tab.last()?.request).toMatchObject({ origin: SITE, wants: ['camera', 'microphone'] })
    expect(tab.check('video')).toBe(false)

    await tab.answer(true)
    expect(callback).toHaveBeenCalledExactlyOnceWith(true)
    expect(tab.last()).toMatchObject({ inUse: ['camera', 'microphone'], request: null })
    expect(tab.check('video')).toBe(true)

    const again = openTab({ jar }).ask(['video'])
    await vi.waitFor(() => expect(again).toHaveBeenCalledExactlyOnceWith(true))

    const otherJar = openTab()
    expect(otherJar.ask(['video'])).not.toHaveBeenCalled()
    expect(otherJar.check('video')).toBe(false)
  })

  it('refuses after Block without asking again, until the page is navigated', async () => {
    const tab = openTab()
    const callback = tab.ask(['audio'])
    await tab.answer(false)
    expect(callback).toHaveBeenCalledExactlyOnceWith(false)

    expect(tab.ask(['audio'])).toHaveBeenCalledExactlyOnceWith(false)
    // A load that never replaces the page is no way around the answer.
    tab.guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
    expect(tab.ask(['audio'])).toHaveBeenCalledExactlyOnceWith(false)

    tab.navigate()
    expect(tab.ask(['audio'])).not.toHaveBeenCalled()
    expect(tab.last()?.request).not.toBeNull()
  })

  it.each([
    ['a frame of another site', {}, ['audio'], 'https://ads.test'],
    ['a sandboxed frame', {}, ['audio'], 'null'],
    ['an insecure page', { page: 'http://meet.test/' }, ['audio'], undefined],
    ['a tab nobody has seen yet', { shown: false }, ['audio'], undefined],
    ['the screen, which arrives with no types', {}, [], undefined],
    ['an unknown type beside a known one', {}, ['audio', 'display'], undefined]
  ])('refuses %s without a question', (_name, options, types, from) => {
    const tab = openTab(options)

    expect(tab.ask(types, from)).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.last()?.request ?? null).toBeNull()
  })

  it('refuses a hidden tab even for a site that was allowed', async () => {
    const tab = openTab()
    tab.ask(['video'])
    await tab.answer(true)
    notePreviewGuestHidden(tab.sender, tab.guest, true)

    expect(tab.ask(['video'])).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.check('video')).toBe(false)
  })

  it('asks localhost, and one question at a time', async () => {
    const tab = openTab({ page: 'http://localhost:3000/' })
    const camera = tab.ask(['video'])
    const same = tab.ask(['video'])
    const both = tab.ask(['audio', 'video'])
    expect(tab.last()?.request).toMatchObject({ wants: ['camera'] })

    await tab.answer(true)
    expect(camera).toHaveBeenCalledExactlyOnceWith(true)
    expect(same).toHaveBeenCalledExactlyOnceWith(true)
    expect(both).not.toHaveBeenCalled()
    expect(tab.last()?.request).toMatchObject({ wants: ['microphone'] })
  })

  it.each([
    ['the page is left', 'did-start-navigation', { isMainFrame: true, isSameDocument: false }],
    ['the tab closes', 'destroyed', undefined]
  ])('ends the question as a refusal when %s, and a late answer reaches nothing', async (_name, event, payload) => {
    const tab = openTab()
    const callback = tab.ask(['video'])
    const id = tab.last()!.request!.id

    if (event === 'destroyed') {
      // Electron throws from every getter of a destroyed guest.
      Object.defineProperty(tab.guest, 'hostWebContents', { get: () => { throw new TypeError('Object has been destroyed') } })
    }

    tab.guest.emit(event, payload)

    expect(callback).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.last()?.request).toBeNull()

    if (event !== 'destroyed') {
      await tab.answer(true, id)
      expect(callback).toHaveBeenCalledOnce()
      expect(tab.check('video')).toBe(false)
    }
  })

  it("drops the user's yes when the page leaves while the operating system still asks", async () => {
    let allow!: (granted: boolean) => void
    const tab = openTab({ system: vi.fn(() => new Promise<boolean>(resolve => (allow = resolve))) })
    const callback = tab.ask(['video'])
    await tab.answer(true)
    expect(callback).not.toHaveBeenCalled()

    tab.navigate()
    allow(true)
    await new Promise(resolve => setImmediate(resolve))

    expect(callback).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.last()).toMatchObject({ inUse: [] })
    expect(tab.check('video')).toBe(false)
  })

  it('says so when the operating system refuses', async () => {
    const tab = openTab({ system: vi.fn(async () => false) })
    const callback = tab.ask(['audio'])
    await tab.answer(true)

    expect(callback).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.last()).toMatchObject({ inUse: [], systemRefused: true })
    expect(tab.check('audio')).toBe(false)
  })

  it('takes answers only from the window that shows the tab', async () => {
    const tab = openTab()
    const callback = tab.ask(['audio'])
    answerPreviewPermission(openTab().sender, tab.guest, tab.last()!.request!.id, true)
    await new Promise(resolve => setImmediate(resolve))

    expect(callback).not.toHaveBeenCalled()
  })

  it('stops by reloading past the page, which has to ask again', async () => {
    const tab = openTab()
    tab.ask(['video'])
    await tab.answer(true)
    stopPreviewCapture(tab.sender, tab.guest)

    const preventDefault = vi.fn()
    tab.guest.emit('will-prevent-unload', { preventDefault })
    expect(preventDefault).toHaveBeenCalled()
    expect(tab.guest.reload).toHaveBeenCalledOnce()

    tab.navigate()
    expect(tab.last()).toMatchObject({ inUse: [] })
    expect(tab.ask(['video'])).not.toHaveBeenCalled()
  })

  it('tells a page it could still ask, what the user answered, and when that changed', async () => {
    const jar = fakeSession()
    const tab = openTab({ jar })
    const secondTab = openTab({ jar, shown: false }).frame()
    const page = tab.frame()
    expect(page.reads()).toBe('prompt')
    expect(secondTab.reads()).toBe('prompt')
    expect(page.reads('geolocation')).toBe('denied')
    expect(tab.frame('https://ads.test').reads()).toBe('denied')
    expect(tab.frame('null').reads()).toBe('denied')
    expect(openTab({ page: 'http://meet.test/' }).frame().reads()).toBe('denied')

    tab.ask(['video'])
    await tab.answer(true)
    expect(page.told).toHaveBeenCalled()
    expect(secondTab.told).toHaveBeenCalled()
    expect([page.reads(), secondTab.reads(), page.reads('microphone')]).toEqual(['granted', 'granted', 'prompt'])

    tab.ask(['audio'])
    await tab.answer(false)
    expect(page.reads('microphone')).toBe('denied')
    tab.navigate()
    expect(page.reads('microphone')).toBe('prompt')

    tab.ask(['video'])
    await vi.waitFor(() => expect(tab.last()?.inUse).toEqual(['camera']))
    stopPreviewCapture(tab.sender, tab.guest)
    expect(page.reads()).toBe('prompt')
  })

  it('keeps a no on this page when another tab of the site gets a yes', async () => {
    const jar = fakeSession()
    const [tab, other] = [openTab({ jar }), openTab({ jar })]
    tab.ask(['video'])
    await tab.answer(false)
    other.ask(['video'])
    await other.answer(true)

    expect(tab.ask(['video'])).toHaveBeenCalledExactlyOnceWith(false)
    expect(tab.check('video')).toBe(false)
    expect(tab.frame().reads()).toBe('denied')
  })

  it('asks again for the same agent name on another machine, which shares the jar', async () => {
    const jar = fakeSession()
    const [here, there, alsoHere] = [openTab({ jar }), openTab({ jar }), openTab({ jar })]
    notePreviewGuestMachine(here.sender, here.guest, 'local')
    notePreviewGuestMachine(there.sender, there.guest, 'server')
    notePreviewGuestMachine(alsoHere.sender, alsoHere.guest, 'local')
    here.ask(['video'])
    await here.answer(true)

    expect(alsoHere.check('video')).toBe(true)
    expect(there.check('video')).toBe(false)
    expect(there.ask(['video'])).not.toHaveBeenCalled()
    expect(there.last()?.request).toMatchObject({ origin: SITE, wants: ['camera'] })
  })
})
