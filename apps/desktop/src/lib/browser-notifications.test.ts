// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as BrowserNotificationsModule from './browser-notifications'

type BrowserNotifications = typeof BrowserNotificationsModule

const created: { onclick: (() => void) | null; options?: NotificationOptions; title: string }[] = []

/** Chrome for Android's refusal, word for word. */
const MOBILE_REFUSAL =
  "Failed to construct 'Notification': Illegal constructor. Use ServiceWorkerRegistration.showNotification() instead."

class FakeNotification {
  static permission: NotificationPermission = 'default'
  static requestPermission = vi.fn(async () => FakeNotification.permission)
  /** Mobile browsers throw from the constructor. */
  static refuses = false
  onclick: (() => void) | null = null
  constructor(
    public title: string,
    public options?: NotificationOptions
  ) {
    if (FakeNotification.refuses) {
      throw new TypeError(MOBILE_REFUSAL)
    }

    created.push(this)
  }
  close() {}
}

class FakeWorker extends EventTarget {
  /** How many `statechange` listeners the page attached. */
  watchers = 0

  constructor(public state: ServiceWorkerState) {
    super()
  }

  override addEventListener(...args: Parameters<EventTarget['addEventListener']>) {
    this.watchers += args[0] === 'statechange' ? 1 : 0
    super.addEventListener(...args)
  }

  moveTo(state: ServiceWorkerState) {
    this.state = state
    this.dispatchEvent(new Event('statechange'))
  }
}

class FakeRegistration extends EventTarget {
  active: FakeWorker | null = new FakeWorker('activated')
  installing: FakeWorker | null = null
  waiting: FakeWorker | null = null
  shown: { options?: NotificationOptions; title: string }[] = []

  async showNotification(title: string, options?: NotificationOptions) {
    // The browser's own rule: a registration shows nothing until a worker of it is active.
    if (!this.active) {
      throw new TypeError('No active registration available on the ServiceWorkerRegistration.')
    }

    this.shown.push({ options, title })
  }
}

/** A browser's `navigator.serviceWorker`, whose `register` answers with *registration*. */
function stubServiceWorker(registration: FakeRegistration) {
  const container = Object.assign(new EventTarget(), { register: vi.fn(async () => registration) })
  Object.defineProperty(window.navigator, 'serviceWorker', { configurable: true, value: container })

  return container
}

let notifications: BrowserNotifications

async function freshModule() {
  FakeNotification.permission = 'default'
  FakeNotification.refuses = false
  FakeNotification.requestPermission.mockClear()
  created.length = 0
  vi.stubGlobal('Notification', FakeNotification)
  vi.stubGlobal('isSecureContext', true)
  vi.resetModules()
  notifications = await import('./browser-notifications')
}

function restoreGlobals() {
  vi.unstubAllGlobals()
  window.sessionStorage.clear()
  Reflect.deleteProperty(window.navigator, 'serviceWorker')
  Reflect.deleteProperty(window, '__HERMES_DASHBOARD_PROFILE__')
}

describe('showBrowserNotification', () => {
  beforeEach(freshModule)
  afterEach(restoreGlobals)

  it('never asks for permission from an event (only a click in Settings may)', async () => {
    const container = stubServiceWorker(new FakeRegistration())

    expect(
      await notifications.showBrowserNotification({ kind: 'approval', sessionId: 's1', title: 'Approval needed' })
    ).toBe(false)
    expect(FakeNotification.requestPermission).not.toHaveBeenCalled()
    expect(container.register).not.toHaveBeenCalled()
    expect(created).toHaveLength(0)
  })

  it('shows the notification through the service worker where the constructor throws, as on mobile', async () => {
    FakeNotification.permission = 'granted'
    FakeNotification.refuses = true
    const registration = new FakeRegistration()
    const container = stubServiceWorker(registration)

    expect(
      await notifications.showBrowserNotification({
        body: 'rm -rf build',
        focusSessionId: 'stored-1',
        kind: 'approval',
        sessionId: 'rt-1',
        title: 'Approval needed'
      })
    ).toBe(true)

    expect(container.register).toHaveBeenCalledWith('/notification-worker.js', { scope: '/' })
    expect(registration.shown).toEqual([
      {
        options: {
          body: 'rm -rf build',
          data: { focusSessionId: 'stored-1', profile: 'default', tab: expect.any(String) },
          tag: 'hermes:approval:["local","default","stored-1"]'
        },
        title: 'Approval needed'
      }
    ])
  })

  it("names this tab, and the profile it is on now or else the server's own, for the click", async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    stubServiceWorker(registration)
    Reflect.set(window, '__HERMES_DASHBOARD_PROFILE__', 'work')
    let profile: null | string = null
    notifications.installBrowserNotifications('', () => profile)

    await notifications.showBrowserNotification({ focusSessionId: 'stored-1', kind: 'approval', title: 'A' })
    profile = 'research'
    await notifications.showBrowserNotification({ focusSessionId: 'stored-2', kind: 'approval', title: 'B' })

    const [first, second] = registration.shown.map(entry => entry.options?.data)
    expect(first).toEqual({ focusSessionId: 'stored-1', profile: 'work', tab: expect.any(String) })
    expect(second).toEqual({ focusSessionId: 'stored-2', profile: 'research', tab: first.tab })
  })

  it('reports false, and never throws, where neither a worker nor the constructor can show it', async () => {
    FakeNotification.permission = 'granted'
    FakeNotification.refuses = true

    expect(await notifications.showBrowserNotification({ kind: 'turnDone', title: 'Done' })).toBe(false)
  })

  it('waits for a just-registered worker to activate before showing', async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    const installing = new FakeWorker('installing')
    registration.active = null
    registration.installing = installing
    stubServiceWorker(registration)

    const shown = notifications.showBrowserNotification({ kind: 'turnDone', sessionId: 's1', title: 'Done' })
    await vi.waitFor(() => expect(installing.watchers).toBe(1))
    installing.moveTo('installed')
    registration.active = installing
    registration.installing = null
    installing.moveTo('activating')
    installing.moveTo('activated')

    expect(await shown).toBe(true)
    expect(registration.shown.map(entry => entry.options?.tag)).toEqual(['hermes:turnDone:["local","default","s1"]'])
  })

  it('registers the worker again on the next event after a failed registration', async () => {
    FakeNotification.permission = 'granted'
    FakeNotification.refuses = true
    const registration = new FakeRegistration()
    const container = stubServiceWorker(registration)
    container.register.mockRejectedValueOnce(new TypeError('Failed to register a ServiceWorker: network error'))

    expect(await notifications.showBrowserNotification({ kind: 'turnDone', title: 'First' })).toBe(false)
    expect(await notifications.showBrowserNotification({ kind: 'turnDone', title: 'Second' })).toBe(true)
    expect(container.register).toHaveBeenCalledTimes(2)
    expect(registration.shown.map(entry => entry.title)).toEqual(['Second'])
  })

  it('falls back to the Notification constructor in a browser that runs no service worker', async () => {
    FakeNotification.permission = 'granted'
    const opened: string[] = []
    const off = notifications.onBrowserFocusSession(id => opened.push(id))
    const focus = vi.spyOn(window, 'focus').mockImplementation(() => undefined)

    expect(
      await notifications.showBrowserNotification({
        focusSessionId: 'stored-1',
        kind: 'approval',
        sessionId: 'rt-1',
        title: 'Approval needed'
      })
    ).toBe(true)
    expect(created[0].options?.tag).toBe('hermes:approval:["local","default","stored-1"]')
    created[0].onclick?.()

    expect(focus).toHaveBeenCalled()
    expect(opened).toEqual(['stored-1'])
    off()
  })

  it('keys notification tags by (connectionId, profile, sessionId) so local and relayed sessions never collide', async () => {
    FakeNotification.permission = 'granted'

    await notifications.showBrowserNotification({
      connectionId: 'local',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'default',
      title: 'Local done'
    })

    await notifications.showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'default',
      title: 'Mini default done'
    })

    await notifications.showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini research done'
    })

    await notifications.showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini research replay'
    })

    const tags = created.map(entry => entry.options?.tag)
    expect(new Set(tags.slice(0, 3)).size).toBe(3)
    expect(tags[2]).toBe(tags[3])
  })

  it('tags a coalesced alert with its coalesceKey so repeats replace one OS entry', async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    stubServiceWorker(registration)

    // Repeated terminal failures on one full disk (each names the same key) land on
    // one entry: the tag, not the session, is what the OS replaces in place.
    await notifications.showBrowserNotification({
      coalesceKey: 'disk-full:homelab:work',
      kind: 'turnError',
      sessionId: 's1',
      title: 'Disk full'
    })
    await notifications.showBrowserNotification({
      coalesceKey: 'disk-full:homelab:work',
      kind: 'turnError',
      sessionId: 's2',
      title: 'Disk full'
    })

    expect(registration.shown.map(entry => entry.options?.tag)).toEqual([
      'hermes:disk-full:homelab:work',
      'hermes:disk-full:homelab:work'
    ])
  })

  it('passes captured (connectionId, profile) through onBrowserFocusSession on click', async () => {
    FakeNotification.permission = 'granted'
    const events: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const off = notifications.onBrowserFocusSession((id, owner) => {
      events.push({ id, owner })
    })
    vi.spyOn(window, 'focus').mockImplementation(() => undefined)

    await notifications.showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini done'
    })
    created[0].onclick?.()

    expect(events).toEqual([{ id: 'same-id', owner: { connectionId: 'mini', profile: 'research' } }])
    off()
  })

  it('has the notification up when the call returns, in a browser that runs no service worker', () => {
    // A caller that predicted the notification can check it against what was shown right away.
    FakeNotification.permission = 'granted'

    void notifications.showBrowserNotification({ kind: 'turnDone', sessionId: 's1', title: 'Done' })

    expect(created.map(entry => entry.title)).toEqual(['Done'])
  })
})

describe('installBrowserNotifications', () => {
  beforeEach(freshModule)
  afterEach(restoreGlobals)

  it('registers the worker at the Webapp base path once notifications are allowed, not before', async () => {
    const container = stubServiceWorker(new FakeRegistration())

    notifications.installBrowserNotifications('/hermes')
    expect(container.register).not.toHaveBeenCalled()

    FakeNotification.permission = 'granted'
    expect(await notifications.requestBrowserNotificationPermission()).toBe('granted')
    expect(container.register).toHaveBeenCalledWith('/hermes/notification-worker.js', { scope: '/hermes/' })
  })

  it('registers the worker at boot when the user allowed notifications earlier', () => {
    FakeNotification.permission = 'granted'
    const container = stubServiceWorker(new FakeRegistration())

    notifications.installBrowserNotifications('')

    expect(container.register).toHaveBeenCalledWith('/notification-worker.js', { scope: '/' })
  })

  it("answers the worker's question with the id this tab's notifications carry", async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    const container = stubServiceWorker(registration)
    const opened: string[] = []
    const off = notifications.onBrowserFocusSession(id => opened.push(id))
    const port = { postMessage: vi.fn() }
    notifications.installBrowserNotifications('')
    await notifications.showBrowserNotification({ focusSessionId: 'stored-1', kind: 'approval', title: 'A' })

    const event = new Event('message')
    Object.defineProperties(event, { data: { value: { type: 'hermes:tab-query' } }, ports: { value: [port] } })
    container.dispatchEvent(event)

    const shownData = registration.shown[0].options?.data as { tab: string } | undefined
    expect(port.postMessage.mock.calls).toEqual([[shownData?.tab]])
    expect(opened).toEqual([])
    off()
  })

  it('opens the session and captured owner a notification click routes back through the worker', () => {
    const container = stubServiceWorker(new FakeRegistration())
    const opened: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const off = notifications.onBrowserFocusSession((id, owner) => opened.push({ id, owner }))

    notifications.installBrowserNotifications('')
    container.dispatchEvent(
      new MessageEvent('message', { data: { sessionId: 'stored-1', type: 'hermes:focus-session' } })
    )
    container.dispatchEvent(
      new MessageEvent('message', {
        data: {
          owner: { connectionId: 'mini', profile: 'research' },
          sessionId: 'stored-relayed',
          type: 'hermes:focus-session'
        }
      })
    )
    container.dispatchEvent(new MessageEvent('message', { data: { sessionId: 'stored-2', type: 'other' } }))
    container.dispatchEvent(new MessageEvent('message', { data: { type: 'hermes:focus-session' } }))

    expect(opened).toEqual([
      { id: 'stored-1', owner: undefined },
      { id: 'stored-relayed', owner: { connectionId: 'mini', profile: 'research' } }
    ])
    off()
  })

  it('delivers a worker notification click that arrived before onBrowserFocusSession subscribed, latest wins, once only', () => {
    const container = stubServiceWorker(new FakeRegistration())
    notifications.installBrowserNotifications('')

    container.dispatchEvent(
      new MessageEvent('message', {
        data: { sessionId: 'earlier-click', type: 'hermes:focus-session' }
      })
    )
    container.dispatchEvent(
      new MessageEvent('message', {
        data: {
          owner: { connectionId: 'mini', profile: 'research' },
          sessionId: 'startup-click',
          type: 'hermes:focus-session'
        }
      })
    )

    const first: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const offFirst = notifications.onBrowserFocusSession((id, owner) => first.push({ id, owner }))

    expect(first).toEqual([{ id: 'startup-click', owner: { connectionId: 'mini', profile: 'research' } }])
    offFirst()

    // Re-subscribing after delivery (e.g. a React effect re-run) does not replay the consumed click.
    const second: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const offSecond = notifications.onBrowserFocusSession((id, owner) => second.push({ id, owner }))

    expect(second).toEqual([])
    offSecond()
  })

  it('retries WindowClient.id capture on a later notification after a synchronous active.postMessage throw', async () => {
    const registration = new FakeRegistration()
    let calls = 0

    Object.assign(registration.active!, {
      postMessage: (_data: unknown, ports: readonly MessagePort[] = []) => {
        calls += 1

        if (calls === 1) {
          throw new Error('worker restarting')
        }

        ports[0]?.postMessage('client-recovered')
      }
    })

    stubServiceWorker(registration)
    notifications.installBrowserNotifications('')
    FakeNotification.permission = 'granted'

    await notifications.showBrowserNotification({ focusSessionId: 's1', kind: 'approval', title: 'First' })
    await notifications.showBrowserNotification({ focusSessionId: 's2', kind: 'approval', title: 'Second' })

    expect((registration.shown[0].options?.data as { clientId?: string } | undefined)?.clientId).toBeUndefined()
    expect((registration.shown[1].options?.data as { clientId?: string } | undefined)?.clientId).toBe(
      'client-recovered'
    )
    expect(calls).toBe(2)
  })

  it('announces its sessionStorage notifier id to the active worker on boot when notifications are already granted', async () => {
    window.sessionStorage.setItem('hermes.webapp.notification-tab.v1', 'tab-reloaded-1')
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    const posted: unknown[] = []

    Object.assign(registration.active!, {
      postMessage: (data: unknown, ports: readonly MessagePort[] = []) => {
        posted.push(data)
        ports[0]?.postMessage('client-reloaded-1')
      }
    })

    stubServiceWorker(registration)
    notifications.installBrowserNotifications('')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(posted).toEqual([{ tab: 'tab-reloaded-1', type: 'hermes:client-id' }])
  })

  it('re-announces its sessionStorage notifier id when a newer worker activates after cachedClientId was set', async () => {
    window.sessionStorage.setItem('hermes.webapp.notification-tab.v1', 'tab-upgrade-1')
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    const oldPosted: unknown[] = []
    const newPosted: unknown[] = []

    Object.assign(registration.active!, {
      postMessage: (data: unknown, ports: readonly MessagePort[] = []) => {
        oldPosted.push(data)
        ports[0]?.postMessage('client-upgrade-1')
      }
    })

    const container = stubServiceWorker(registration)
    notifications.installBrowserNotifications('')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(oldPosted).toEqual([{ tab: 'tab-upgrade-1', type: 'hermes:client-id' }])

    // Simulate a Service Worker update activating a replacement worker while the tab stays open.
    const replacement = new FakeWorker('installing')
    Object.assign(replacement, {
      postMessage: (data: unknown, ports: readonly MessagePort[] = []) => {
        newPosted.push(data)
        ports[0]?.postMessage('client-upgrade-1')
      }
    })
    registration.installing = replacement
    registration.dispatchEvent(new Event('updatefound'))
    registration.installing = null
    registration.active = replacement
    replacement.moveTo('activated')
    container.dispatchEvent(new Event('controllerchange'))
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(newPosted).toEqual([{ tab: 'tab-upgrade-1', type: 'hermes:client-id' }])
  })

  it('waits for an activating worker to reach activated before showing a notification', async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    const activating = new FakeWorker('activating')
    registration.active = activating
    stubServiceWorker(registration)

    const shown = notifications.showBrowserNotification({ body: 'hi', kind: 'test', title: 'Hermes' })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(registration.shown).toEqual([])

    activating.moveTo('activated')
    expect(await shown).toBe(true)
    expect(registration.shown).toHaveLength(1)
  })

  it('retains the tab notifier id in sessionStorage across a page reload', async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    stubServiceWorker(registration)
    notifications.installBrowserNotifications('')
    await notifications.showBrowserNotification({ focusSessionId: 's1', kind: 'approval', title: 'Before reload' })
    const beforeTab = (registration.shown[0].options?.data as { tab?: string } | undefined)?.tab
    expect(beforeTab).toBeTruthy()

    // Simulate a same-tab reload: fresh JS module state, preserved sessionStorage.
    vi.resetModules()
    const reloaded = await import('./browser-notifications')
    const port = { postMessage: vi.fn() }
    const container = stubServiceWorker(new FakeRegistration())
    reloaded.installBrowserNotifications('')

    const event = new Event('message')
    Object.defineProperties(event, { data: { value: { type: 'hermes:tab-query' } }, ports: { value: [port] } })
    container.dispatchEvent(event)

    expect(port.postMessage).toHaveBeenCalledWith(beforeTab)
  })

  it('uses a distinct OS tag for each submitted turnDone response in the same conversation', async () => {
    FakeNotification.permission = 'granted'
    const registration = new FakeRegistration()
    stubServiceWorker(registration)
    const payload = { focusSessionId: 'stored-chat', kind: 'turnDone', sessionId: 'running-chat', silent: true }

    expect(await notifications.showBrowserNotification({ ...payload, tag: 'first-turn' })).toBe(true)
    expect(await notifications.showBrowserNotification({ ...payload, tag: 'second-turn' })).toBe(true)

    expect(registration.shown[0].options).toMatchObject({
      silent: true,
      tag: 'hermes:turnDone:turn:first-turn'
    })
    expect(registration.shown[1].options).toMatchObject({
      silent: true,
      tag: 'hermes:turnDone:turn:second-turn'
    })
  })
})
