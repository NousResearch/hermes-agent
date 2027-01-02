// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { secondaryWindowOwnerRoute } from '@/store/windows'

/**
 * The notification worker ships as a classic script at the root of the Webapp's dist
 * (apps/desktop/public). These tests run it the way a browser does, against a stand-in for its
 * ServiceWorkerGlobalScope, and click the notifications it shows.
 */
const WORKER_SCRIPT = '../../public/notification-worker.js'
const SCOPE = 'https://hermes.example/hermes/'
const TAB_QUERY = 'hermes:tab-query'

class FakeWindowClient {
  focusError: Error | null = null
  focused = 0
  /** WindowClient.id: one per client, as the browser reports it. */
  id: string
  messages: unknown[] = []
  /** The notifier id this tab answers when the worker asks for the id its notifications carry; null never answers. */
  notifierId: null | string
  queries: number
  url: string

  constructor(url: string, notifierId: null | string = null, id = '') {
    this.queries = 0
    this.url = url
    this.notifierId = notifierId
    this.id = id
  }

  async focus() {
    if (this.focusError) {
      throw this.focusError
    }

    this.focused += 1

    return this
  }

  postMessage(message: unknown, ports: readonly MessagePort[] = []) {
    if ((message as { type?: unknown }).type === TAB_QUERY) {
      this.queries += 1

      if (this.notifierId !== null) {
        ports[0]?.postMessage(this.notifierId)
      }

      return
    }

    this.messages.push(message)
  }
}

/** A message from the worker as the page's container receives it, transferred ports included. */
function workerMessage(data: unknown, ports: readonly MessagePort[] = []): Event {
  const event = new Event('message')
  Object.defineProperties(event, { data: { value: data }, ports: { value: ports } })

  return event
}

type Listener = (event: unknown) => void

/** Minimal in-memory IDBFactory stand-in that survives simulated Service Worker cold restarts. */
function createFakeIndexedDB() {
  const stores = new Map<string, Map<string, unknown>>()

  const reqOf = <T>(work: () => T) => {
    const req: {
      error: unknown
      onerror: ((event: unknown) => void) | null
      onsuccess: ((event: unknown) => void) | null
      onupgradeneeded: ((event: unknown) => void) | null
      result: T | undefined
    } = { error: null, onerror: null, onsuccess: null, onupgradeneeded: null, result: undefined }

    queueMicrotask(() => {
      try {
        req.result = work()
        req.onsuccess?.({ target: req })
      } catch (error) {
        req.error = error
        req.onerror?.({ target: req })
      }
    })

    return req
  }

  return {
    open(name: string) {
      const req: {
        error: unknown
        onerror: ((event: unknown) => void) | null
        onsuccess: ((event: unknown) => void) | null
        onupgradeneeded: ((event: unknown) => void) | null
        result: unknown
      } = { error: null, onerror: null, onsuccess: null, onupgradeneeded: null, result: undefined }

      queueMicrotask(() => {
        const db = {
          createObjectStore(storeName: string) {
            if (!stores.has(`${name}:${storeName}`)) {
              stores.set(`${name}:${storeName}`, new Map())
            }
          },
          objectStoreNames: {
            contains: (storeName: string) => stores.has(`${name}:${storeName}`)
          },
          transaction(storeName: string) {
            const store = stores.get(`${name}:${storeName}`) ?? new Map<string, unknown>()
            stores.set(`${name}:${storeName}`, store)

            return {
              objectStore: () => ({
                delete: (key: string) => reqOf(() => void store.delete(key)),
                get: (key: string) => reqOf(() => store.get(key)),
                getAllKeys: () => reqOf(() => [...store.keys()].sort()),
                put: (value: unknown, key: string) => reqOf(() => void store.set(key, structuredClone(value)))
              })
            }
          }
        }
        req.result = db
        req.onupgradeneeded?.({ target: req })
        req.onsuccess?.({ target: req })
      })

      return req
    }
  }
}

async function startWorker(windows: FakeWindowClient[], indexedDB?: ReturnType<typeof createFakeIndexedDB>) {
  const listeners = new Map<string, Listener>()

  const clients = {
    get: vi.fn(async (id: string) => windows.find(w => w.id === id)),
    matchAll: vi.fn(async () => windows),
    openWindow: vi.fn(async (_url: string) => null)
  }

  vi.stubGlobal('self', {
    addEventListener: (type: string, listener: Listener) => listeners.set(type, listener),
    clients,
    ...(indexedDB ? { indexedDB } : {}),
    registration: { scope: SCOPE },
    skipWaiting: vi.fn(async () => undefined)
  })
  vi.resetModules()
  await import(/* @vite-ignore */ WORKER_SCRIPT)

  /** The browser's dispatch of a click on a notification carrying *data*. */
  const click = async (data?: unknown) => {
    const pending: Promise<unknown>[] = []
    const notification = { close: vi.fn(), data }
    const event = { notification, waitUntil: (promise: Promise<unknown>) => pending.push(promise) }

    listeners.get('notificationclick')?.(event)
    await Promise.all(pending)

    return notification
  }

  /** A page-to-worker postMessage with *source* as ExtendableMessageEvent.source. */
  const postFrom = async (source: { id?: string } | null, data: unknown, ports: readonly MessagePort[] = []) => {
    const pending: Promise<unknown>[] = []
    listeners.get('message')?.({
      data,
      ports,
      source,
      waitUntil: (promise: Promise<unknown>) => pending.push(promise)
    })
    await Promise.all(pending)
  }

  return { clients, click, postFrom }
}

afterEach(() => {
  vi.unstubAllGlobals()
  window.sessionStorage.clear()
  Reflect.deleteProperty(window.navigator, 'serviceWorker')
})

describe('notification worker', () => {
  it('brings the Webapp tab used last forward and asks it to open the session', async () => {
    const otherApp = new FakeWindowClient('https://hermes.example/other/')
    const last = new FakeWindowClient('https://hermes.example/hermes/?profile=p2#/abc')
    const earlier = new FakeWindowClient('https://hermes.example/hermes/')
    const worker = await startWorker([otherApp, last, earlier])

    const notification = await worker.click({ focusSessionId: 'stored-1' })

    expect(notification.close).toHaveBeenCalled()
    // A tab opened before the worker registered is not controlled by it and must still count.
    expect(worker.clients.matchAll).toHaveBeenCalledWith({ includeUncontrolled: true, type: 'window' })
    expect(last.focused).toBe(1)
    expect(last.messages).toEqual([{ sessionId: 'stored-1', type: 'hermes:focus-session' }])
    expect([otherApp.focused, earlier.focused, otherApp.messages, earlier.messages]).toEqual([0, 0, [], []])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it.each([
    ['https://hermes.example/hermes', true],
    ['https://hermes.example/hermes?profile=p2', true],
    ['https://hermes.example/hermes/index.html?profile=p2', true],
    ['https://hermes.example/hermes/login', false],
    ['https://hermes.example/hermes/webapp/launch', false],
    ['https://hermes.example/hermesx/', false],
    ['https://hermes.example/', false]
  ])('counts %s as a Webapp tab: %s', async (url, webapp) => {
    const tab = new FakeWindowClient(url)
    const worker = await startWorker([tab])

    await worker.click({ focusSessionId: 'stored-1' })

    expect(tab.focused).toBe(webapp ? 1 : 0)
    expect(worker.clients.openWindow).toHaveBeenCalledTimes(webapp ? 0 : 1)
  })

  it("opens the Webapp at the notification's chat when none of its tabs is open", async () => {
    const otherApp = new FakeWindowClient('https://hermes.example/other/')
    const worker = await startWorker([otherApp])

    await worker.click({ focusSessionId: 'stored 1' })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}#/stored%201`)
    expect(otherApp.focused).toBe(0)
  })

  it('passes over a sign-in page used since for the Webapp tab', async () => {
    const signIn = new FakeWindowClient('https://hermes.example/hermes/login?next=%2Fhermes%2F')
    const tab = new FakeWindowClient(SCOPE)
    const worker = await startWorker([signIn, tab])

    await worker.click({ focusSessionId: 'stored-1' })

    expect([tab.focused, tab.messages]).toEqual([1, [{ sessionId: 'stored-1', type: 'hermes:focus-session' }]])
    expect([signIn.focused, signIn.messages]).toEqual([0, []])
  })

  it('asks each open tab which one showed the notification, and opens the session there', async () => {
    // Both on the same profile by their addresses, and one used since: only the tabs can tell.
    const other = new FakeWindowClient(SCOPE, 'tab-b')
    const notifier = new FakeWindowClient(SCOPE, 'tab-a')
    const worker = await startWorker([other, notifier])

    await worker.click({ focusSessionId: 'stored-1', profile: 'research', tab: 'tab-a' })

    expect([notifier.focused, notifier.messages]).toEqual([
      1,
      [{ sessionId: 'stored-1', type: 'hermes:focus-session' }]
    ])
    expect([other.focused, other.messages]).toEqual([0, []])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('opens the captured owner URL instead of guessing when no tab confirms the notifier id (silent or closed)', async () => {
    const other = new FakeWindowClient(SCOPE, 'tab-b')
    const frozen = new FakeWindowClient(SCOPE, null)
    const third = new FakeWindowClient(SCOPE, 'tab-c')
    const worker = await startWorker([other, frozen, third])

    await worker.click({ focusSessionId: 'stored-1', profile: 'research', tab: 'tab-a' })
    frozen.notifierId = 'tab-d'
    await worker.click({ focusSessionId: 'stored-2', profile: 'research', tab: 'tab-a' })

    expect(worker.clients.openWindow.mock.calls).toEqual([
      [`${SCOPE}?profile=research#/stored-1`],
      [`${SCOPE}?profile=research#/stored-2`]
    ])
    expect([other.focused, frozen.focused, third.focused]).toEqual([0, 0, 0])
    expect([other.messages, frozen.messages, third.messages]).toEqual([[], [], []])
  })

  it('opens the captured owner URL for a local session alert when the sole remaining tab is an unrelated tab', async () => {
    const unrelated = new FakeWindowClient(`${SCOPE}?win=secondary&connectionId=mini`, 'tab-b', 'client-mini')
    const worker = await startWorker([unrelated])

    await worker.click({ focusSessionId: 'stored-1', profile: 'research', tab: 'tab-a' })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}?profile=research#/stored-1`)
    expect([unrelated.focused, unrelated.messages]).toEqual([0, []])
  })

  it('returns to the reloaded originating tab via its sessionStorage notifier id even after reload replaced WindowClient.id', async () => {
    const unrelated = new FakeWindowClient(SCOPE, 'tab-other', 'client-other')
    const reloaded = new FakeWindowClient(SCOPE, 'tab-origin', 'client-new-after-reload')
    const worker = await startWorker([unrelated, reloaded])

    await worker.click({
      clientId: 'client-old-before-reload',
      focusSessionId: 'stored-1',
      profile: 'research',
      tab: 'tab-origin'
    })

    expect(worker.clients.get).toHaveBeenCalledWith('client-old-before-reload')
    expect([reloaded.focused, reloaded.messages]).toEqual([
      1,
      [{ sessionId: 'stored-1', type: 'hermes:focus-session' }]
    ])
    expect([unrelated.focused, unrelated.messages]).toEqual([0, []])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('opens the captured owner URL when duplicated tabs share the same sessionStorage notifier id after a stale clientId', async () => {
    const duplicate = new FakeWindowClient(SCOPE, 'tab-cloned', 'client-dup')
    const reloaded = new FakeWindowClient(SCOPE, 'tab-cloned', 'client-reloaded')
    const worker = await startWorker([duplicate, reloaded])

    await worker.click({
      clientId: 'client-old-before-reload',
      connectionId: 'mini',
      focusOwner: { connectionId: 'mini', profile: 'research' },
      focusSessionId: 'same-id',
      profile: 'research',
      tab: 'tab-cloned'
    })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(
      `${SCOPE}?win=secondary&connectionId=mini&profile=research#/same-id`
    )
    expect([duplicate.focused, reloaded.focused]).toEqual([0, 0])
    expect([duplicate.messages, reloaded.messages]).toEqual([[], []])
  })

  it('brings forward the tab that showed a notification naming no session, as its own click did', async () => {
    // Settings' test notification names no session; another Webapp tab was used since.
    const other = new FakeWindowClient(SCOPE, 'tab-b')
    const notifier = new FakeWindowClient(SCOPE, 'tab-a')
    const worker = await startWorker([other, notifier])

    await worker.click({ profile: 'research', tab: 'tab-a' })

    expect([notifier.focused, notifier.messages, other.focused, other.messages]).toEqual([1, [], 0, []])
  })

  it('asks no tab for a notification that carries no tab id, and gives it to the tab used last', async () => {
    const last = new FakeWindowClient(SCOPE, 'tab-b')
    const silent = new FakeWindowClient(SCOPE, null)
    const worker = await startWorker([last, silent])

    await worker.click({ focusSessionId: 'stored-1', profile: 'research' })
    await worker.click({ focusSessionId: 'stored-2', profile: 'research', tab: '' })

    expect([last.queries, silent.queries, silent.focused]).toEqual([0, 0, 0])
    expect(last.messages).toEqual([
      { sessionId: 'stored-1', type: 'hermes:focus-session' },
      { sessionId: 'stored-2', type: 'hermes:focus-session' }
    ])
  })

  it("opens the Webapp on the notification's gateway and profile when none of its tabs is open", async () => {
    const worker = await startWorker([new FakeWindowClient('https://hermes.example/other/')])

    await worker.click({ focusSessionId: 'stored 1', profile: 'research' })
    await worker.click({ profile: 'default' })
    await worker.click({ connectionId: 'mini', focusSessionId: 'same-id', profile: 'research' })
    await worker.click({ connectionId: 'mini', focusSessionId: 'same-id' })
    await worker.click({ connectionId: 'local', focusSessionId: 'local-id', profile: 'work' })

    expect(worker.clients.openWindow.mock.calls).toEqual([
      [`${SCOPE}?profile=research#/stored%201`],
      [`${SCOPE}?profile=default`],
      [`${SCOPE}?win=secondary&connectionId=mini&profile=research#/same-id`],
      [`${SCOPE}?win=secondary&connectionId=mini#/same-id`],
      [`${SCOPE}?profile=work#/local-id`]
    ])
    expect(secondaryWindowOwnerRoute(new URL(worker.clients.openWindow.mock.calls[2][0]).search)).toEqual({
      connectionId: 'mini',
      profile: 'research'
    })
    expect(secondaryWindowOwnerRoute(new URL(worker.clients.openWindow.mock.calls[3][0]).search)).toEqual({
      connectionId: 'mini',
      profile: 'default'
    })
    expect(secondaryWindowOwnerRoute(new URL(worker.clients.openWindow.mock.calls[4][0]).search)).toBeNull()
  })

  it('opens the Webapp at its base path when no tab is open and the notification names no session', async () => {
    const worker = await startWorker([])

    await worker.click({})

    expect(worker.clients.openWindow).toHaveBeenCalledWith(SCOPE)
  })

  it('only brings the tab forward when the notification names no session', async () => {
    const tab = new FakeWindowClient(SCOPE)
    const worker = await startWorker([tab])

    await worker.click({ focusSessionId: undefined })
    await worker.click(undefined)

    expect(tab.focused).toBe(2)
    expect(tab.messages).toEqual([])
  })

  it("opens the clicked notification's session in the Webapp tab", async () => {
    vi.stubGlobal('Notification', { permission: 'default' })
    vi.stubGlobal('isSecureContext', true)
    const container = Object.assign(new EventTarget(), { register: vi.fn() })
    Object.defineProperty(window.navigator, 'serviceWorker', { configurable: true, value: container })
    const tab = new FakeWindowClient(SCOPE)
    tab.postMessage = message => container.dispatchEvent(new MessageEvent('message', { data: message }))
    const worker = await startWorker([tab])
    const page = await import('./browser-notifications')
    const opened: string[] = []
    const off = page.onBrowserFocusSession(id => opened.push(id))
    page.installBrowserNotifications('/hermes')

    await worker.click({ focusSessionId: 'stored-1' })

    expect(opened).toEqual(['stored-1'])
    off()
  })

  it('brings a click back to the tab that showed the notification', async () => {
    vi.stubGlobal('Notification', { permission: 'granted' })
    vi.stubGlobal('isSecureContext', true)
    const shown: NotificationOptions[] = []

    const registration = {
      active: {},
      showNotification: async (_title: string, options: NotificationOptions) => void shown.push(options)
    }

    const container = Object.assign(new EventTarget(), { register: vi.fn(async () => registration) })
    Object.defineProperty(window.navigator, 'serviceWorker', { configurable: true, value: container })
    // This tab, and another Webapp tab used since.
    const other = new FakeWindowClient(SCOPE, 'another-tab')
    const tab = new FakeWindowClient(SCOPE)
    tab.postMessage = (message, ports = []) => container.dispatchEvent(workerMessage(message, ports))
    const worker = await startWorker([other, tab])
    const page = await import('./browser-notifications')
    const opened: string[] = []
    const off = page.onBrowserFocusSession(id => opened.push(id))
    page.installBrowserNotifications('/hermes', () => 'research')

    expect(
      await page.showBrowserNotification({ focusSessionId: 'stored-1', kind: 'approval', title: 'Approval' })
    ).toBe(true)
    await worker.click(shown[0].data)

    expect(opened).toEqual(['stored-1'])
    expect([other.focused, other.messages]).toEqual([0, []])
    off()
  })

  it('preserves relayed (connectionId, profile) through the page-to-worker click round trip', async () => {
    vi.stubGlobal('Notification', { permission: 'granted' })
    vi.stubGlobal('isSecureContext', true)
    const shown: NotificationOptions[] = []

    const registration = {
      active: {},
      showNotification: async (_title: string, options: NotificationOptions) => void shown.push(options)
    }

    const container = Object.assign(new EventTarget(), { register: vi.fn(async () => registration) })
    Object.defineProperty(window.navigator, 'serviceWorker', { configurable: true, value: container })
    const tab = new FakeWindowClient(SCOPE)
    tab.postMessage = (message, ports = []) => container.dispatchEvent(workerMessage(message, ports))
    const worker = await startWorker([tab])
    const page = await import('./browser-notifications')
    const events: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const off = page.onBrowserFocusSession((id, owner) => events.push({ id, owner }))
    page.installBrowserNotifications('/hermes', () => 'default')

    expect(
      await page.showBrowserNotification({
        connectionId: 'mini',
        focusSessionId: 'same-id',
        kind: 'turnDone',
        profile: 'research',
        title: 'Mini done'
      })
    ).toBe(true)
    await worker.click(shown[0].data)

    expect(events).toEqual([{ id: 'same-id', owner: { connectionId: 'mini', profile: 'research' } }])
    off()
  })

  it('finds the exact suspended tab by captured WindowClient.id even when neither tab answers JS queries', async () => {
    // Both tabs are suspended on mobile (id === null: never answer TAB_QUERY); other was used more recently.
    const other = new FakeWindowClient(SCOPE, null, 'client-other')
    const notifier = new FakeWindowClient(SCOPE, null, 'client-origin')
    const worker = await startWorker([other, notifier])

    await worker.click({
      clientId: 'client-origin',
      focusSessionId: 'stored-1',
      profile: 'research',
      tab: 'tab-origin'
    })

    expect(worker.clients.get).toHaveBeenCalledWith('client-origin')
    expect([notifier.focused, notifier.queries, notifier.messages]).toEqual([
      1,
      0,
      [{ sessionId: 'stored-1', type: 'hermes:focus-session' }]
    ])
    expect([other.focused, other.queries, other.messages]).toEqual([0, 0, []])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('opens the captured owner URL directly from notificationclick when the notifying tab closed and another tab remains', async () => {
    // Remaining tab is open on the local hub (e.g. viewing the same session id on local); the
    // notifying tab that showed the relayed mini alert closed before the click.
    const remainingLocal = new FakeWindowClient(SCOPE, 'tab-local', 'client-local')
    const worker = await startWorker([remainingLocal])

    await worker.click({
      clientId: 'client-closed-mini',
      connectionId: 'mini',
      focusOwner: { connectionId: 'mini', profile: 'research' },
      focusSessionId: 'same-id',
      profile: 'research',
      tab: 'tab-closed-mini'
    })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(
      `${SCOPE}?win=secondary&connectionId=mini&profile=research#/same-id`
    )
    expect([remainingLocal.focused, remainingLocal.messages]).toEqual([0, []])
  })

  it('still answers a click whose originating tab vanished between lookup and focus', async () => {
    // clients.get() still hands back the originating tab, but the browser has already destroyed it:
    // without a catch, the rejection escapes notificationclick's waitUntil.
    const vanished = new FakeWindowClient(SCOPE, null, 'client-origin')
    vanished.focusError = new TypeError('The client was destroyed.')
    const reloaded = new FakeWindowClient(SCOPE, 'tab-origin', 'client-reloaded')
    const worker = await startWorker([reloaded])
    worker.clients.get.mockResolvedValue(vanished)

    await worker.click({ clientId: 'client-origin', focusSessionId: 'alpha', profile: 'owned', tab: 'tab-origin' })

    expect(vanished.messages).toEqual([{ sessionId: 'alpha', type: 'hermes:focus-session' }])
    expect([reloaded.focused, reloaded.messages]).toEqual([1, [{ sessionId: 'alpha', type: 'hermes:focus-session' }]])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('opens the captured owner URL when the tab it selected vanished before focus and no tab remains', async () => {
    const vanished = new FakeWindowClient(SCOPE, null, 'client-origin')
    vanished.focusError = new TypeError('The client was destroyed.')
    const worker = await startWorker([])
    worker.clients.get.mockResolvedValue(vanished)

    await worker.click({ clientId: 'client-origin', focusSessionId: 'alpha', profile: 'owned', tab: 'tab-origin' })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}?profile=owned#/alpha`)
  })

  it('keeps the click promise settled when the browser refuses the fallback window', async () => {
    const worker = await startWorker([])
    worker.clients.openWindow.mockRejectedValue(new TypeError('The user denied permission.'))

    await worker.click({ clientId: 'gone', focusSessionId: 'alpha', profile: 'owned' })

    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}?profile=owned#/alpha`)
  })

  it('posts the focus request only once to a tab that refuses focus across every lookup', async () => {
    // The same live WindowClient answers the captured id, the recorded notifier and the id query.
    const dead = new FakeWindowClient(SCOPE, 'tab-origin', 'client-origin')
    dead.focusError = new TypeError('The client was destroyed.')
    const worker = await startWorker([dead])
    await worker.postFrom({ id: 'client-origin' }, { tab: 'tab-origin', type: 'hermes:client-id' })

    await worker.click({ clientId: 'client-origin', focusSessionId: 'alpha', profile: 'owned', tab: 'tab-origin' })

    expect(dead.messages).toEqual([{ sessionId: 'alpha', type: 'hermes:focus-session' }])
    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}?profile=owned#/alpha`)
  })

  it('falls back from a dead recorded notifier tab to the live tab answering the same id', async () => {
    const dead = new FakeWindowClient(SCOPE, 'tab-origin', 'client-origin')
    dead.focusError = new TypeError('The client was destroyed.')
    const reloaded = new FakeWindowClient(SCOPE, 'tab-origin', 'client-reloaded')
    const worker = await startWorker([reloaded])
    worker.clients.get.mockImplementation(async (id: string) => (id === 'client-origin' ? dead : undefined))
    await worker.postFrom({ id: 'client-origin' }, { tab: 'tab-origin', type: 'hermes:client-id' })

    await worker.click({ clientId: 'client-origin', focusSessionId: 'alpha', profile: 'owned', tab: 'tab-origin' })

    expect(dead.messages).toHaveLength(1)
    expect([reloaded.focused, reloaded.messages]).toEqual([1, [{ sessionId: 'alpha', type: 'hermes:focus-session' }]])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('opens the captured owner URL when the only tab answering the notifier id refuses focus', async () => {
    const dead = new FakeWindowClient(SCOPE, 'tab-origin', 'client-dead')
    dead.focusError = new TypeError('The client was destroyed.')
    const worker = await startWorker([dead])

    await worker.click({ focusSessionId: 'alpha', profile: 'owned', tab: 'tab-origin' })

    expect(dead.messages).toEqual([{ sessionId: 'alpha', type: 'hermes:focus-session' }])
    expect(worker.clients.openWindow).toHaveBeenCalledWith(`${SCOPE}?profile=owned#/alpha`)
  })

  it('focuses the next remaining Webapp tab for a session-less alert when the selected tab refuses focus', async () => {
    const dead = new FakeWindowClient(SCOPE, 'tab-a', 'client-a')
    dead.focusError = new TypeError('The client was destroyed.')
    const live = new FakeWindowClient(SCOPE, 'tab-b', 'client-b')
    const worker = await startWorker([dead, live])
    worker.clients.get.mockImplementation(async (id: string) => (id === 'client-a' ? dead : undefined))

    await worker.click({ clientId: 'client-a', profile: 'default', tab: 'tab-missing' })

    expect([dead.focused, dead.messages]).toEqual([0, []])
    expect([live.focused, live.messages]).toEqual([1, []])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('still focuses a remaining Webapp tab for a session-less notification after the notifying tab closed', async () => {
    const remaining = new FakeWindowClient(SCOPE, 'tab-b', 'client-b')
    const worker = await startWorker([remaining])

    await worker.click({ clientId: 'client-closed', profile: 'default', tab: 'tab-a' })

    expect(remaining.focused).toBe(1)
    expect(remaining.messages).toEqual([])
    expect(worker.clients.openWindow).not.toHaveBeenCalled()
  })

  it('captures WindowClient.id from the worker during showBrowserNotification and routes clicks to a suspended tab', async () => {
    vi.stubGlobal('Notification', { permission: 'granted' })
    vi.stubGlobal('isSecureContext', true)
    const shown: NotificationOptions[] = []
    const other = new FakeWindowClient(SCOPE, null, 'client-other')
    const origin = new FakeWindowClient(SCOPE, null, 'client-origin')
    const worker = await startWorker([other, origin])

    const active = {
      postMessage: (data: unknown, ports: readonly MessagePort[] = []) =>
        worker.postFrom({ id: origin.id }, data, ports)
    }
    const registration = {
      active,
      showNotification: async (_title: string, options: NotificationOptions) => void shown.push(options)
    }
    const container = Object.assign(new EventTarget(), { register: vi.fn(async () => registration) })
    Object.defineProperty(window.navigator, 'serviceWorker', { configurable: true, value: container })
    origin.postMessage = (message, ports = []) => container.dispatchEvent(workerMessage(message, ports))

    const page = await import('./browser-notifications')
    const opened: string[] = []
    const off = page.onBrowserFocusSession(id => opened.push(id))
    page.installBrowserNotifications('/hermes', () => 'research')

    expect(
      await page.showBrowserNotification({ focusSessionId: 'stored-suspended', kind: 'approval', title: 'Approval' })
    ).toBe(true)
    expect((shown[0].data as { clientId?: string } | undefined)?.clientId).toBe('client-origin')

    await worker.click(shown[0].data)

    expect(opened).toEqual(['stored-suspended'])
    expect([origin.focused, other.focused, other.messages]).toEqual([1, 0, []])
    off()
  })

  it('returns to a reloaded-then-suspended launch-link tab across a Service Worker cold restart without opening a signed-out window', async () => {
    const idb = createFakeIndexedDB()
    const beforeReload = new FakeWindowClient(SCOPE, 'tab-1', 'client-before')
    const sw1 = await startWorker([beforeReload], idb)

    // Tab registers its notifier id before reload, then reloads (new WindowClient.id, same sessionStorage tab id).
    const port1 = { postMessage: vi.fn() } as unknown as MessagePort
    await sw1.postFrom({ id: 'client-before' }, { tab: 'tab-1', type: 'hermes:client-id' }, [port1])

    const reloadedSuspended = new FakeWindowClient(SCOPE, null, 'client-after')
    const swAfterReload = await startWorker([reloadedSuspended], idb)
    const port2 = { postMessage: vi.fn() } as unknown as MessagePort
    await swAfterReload.postFrom({ id: 'client-after' }, { tab: 'tab-1', type: 'hermes:client-id' }, [port2])

    // Now the Service Worker cold-restarts (empty in-memory map) while the reloaded tab is suspended (id === null).
    const swCold = await startWorker([reloadedSuspended], idb)
    await swCold.click({
      clientId: 'client-before',
      focusSessionId: 'stored-after-reload',
      profile: 'default',
      tab: 'tab-1'
    })

    expect(swCold.clients.openWindow).not.toHaveBeenCalled()
    expect([reloadedSuspended.focused, reloadedSuspended.queries, reloadedSuspended.messages]).toEqual([
      1,
      0,
      [{ sessionId: 'stored-after-reload', type: 'hermes:focus-session' }]
    ])
  })

  it('keeps duplicated suspended tabs ambiguous after reload and opens the captured owner URL instead of guessing', async () => {
    const idb = createFakeIndexedDB()
    const duplicate = new FakeWindowClient(SCOPE, null, 'client-dup')
    const reloaded = new FakeWindowClient(SCOPE, null, 'client-reloaded')
    const sw1 = await startWorker([duplicate, reloaded], idb)

    await sw1.postFrom({ id: 'client-dup' }, { tab: 'tab-cloned', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])
    await sw1.postFrom({ id: 'client-reloaded' }, { tab: 'tab-cloned', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])

    const swCold = await startWorker([duplicate, reloaded], idb)
    await swCold.click({
      clientId: 'client-old',
      connectionId: 'mini',
      focusOwner: { connectionId: 'mini', profile: 'research' },
      focusSessionId: 'same-id',
      profile: 'research',
      tab: 'tab-cloned'
    })

    expect(swCold.clients.openWindow).toHaveBeenCalledWith(
      `${SCOPE}?win=secondary&connectionId=mini&profile=research#/same-id`
    )
    expect([duplicate.focused, reloaded.focused]).toEqual([0, 0])
  })

  it('prunes closed-tab records before evicting a live suspended tab across a cold worker restart', async () => {
    const idb = createFakeIndexedDB()
    // Lexicographically earliest key ('tab-000-live') stays live & suspended while 32 later tabs open, register,
    // and close in two batches over time (never >17 open simultaneously).
    const liveSuspended = new FakeWindowClient(SCOPE, null, 'client-live-reloaded')
    const liveNewcomer = new FakeWindowClient(SCOPE, null, 'client-newcomer-live')
    const windows: FakeWindowClient[] = [liveSuspended]
    const sw = await startWorker(windows, idb)

    await sw.postFrom({ id: 'client-live-reloaded' }, { tab: 'tab-000-live', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])

    for (const start of [1, 17]) {
      const batch = Array.from(
        { length: 16 },
        (_, offset) => new FakeWindowClient(SCOPE, null, `client-closed-${start + offset}`)
      )
      windows.push(...batch)

      for (let i = start; i < start + 16; i += 1) {
        const closedTab = `tab-${String(i).padStart(3, '0')}-closed`
        await sw.postFrom({ id: `client-closed-${i}` }, { tab: closedTab, type: 'hermes:client-id' }, [
          { postMessage: vi.fn() } as unknown as MessagePort
        ])
      }

      windows.splice(1, batch.length)
    }

    // Now 32 closed-tab records plus tab-000-live exist; a new live tab pushes past MAX_TRACKED_NOTIFIERS.
    windows.push(liveNewcomer)
    await sw.postFrom({ id: 'client-newcomer-live' }, { tab: 'tab-033-newcomer', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])

    // Cold Service Worker restart with liveSuspended still open (and suspended: id === null).
    const swCold = await startWorker([liveSuspended, liveNewcomer], idb)
    await swCold.click({
      clientId: 'client-live-before-reload',
      focusSessionId: 'stored-live-survivor',
      profile: 'default',
      tab: 'tab-000-live'
    })

    expect(swCold.clients.openWindow).not.toHaveBeenCalled()
    expect([liveSuspended.focused, liveSuspended.queries, liveSuspended.messages]).toEqual([
      1,
      0,
      [{ sessionId: 'stored-live-survivor', type: 'hermes:focus-session' }]
    ])
  })

  it('does not evict a live tab when a 33rd tab closes before its queued notifier write runs', async () => {
    const idb = createFakeIndexedDB()
    const liveTabs = Array.from(
      { length: 32 },
      (_, idx) => new FakeWindowClient(SCOPE, null, `client-live-${String(idx + 1).padStart(2, '0')}`)
    )
    const sw = await startWorker(liveTabs, idb)

    for (let i = 1; i <= 32; i += 1) {
      const pad = String(i).padStart(2, '0')
      await sw.postFrom({ id: `client-live-${pad}` }, { tab: `tab-${pad}-live`, type: 'hermes:client-id' }, [
        { postMessage: vi.fn() } as unknown as MessagePort
      ])
    }

    // A 33rd tab posts hermes:client-id and closes before the queued IDB write runs (absent from liveTabs).
    await sw.postFrom({ id: 'client-33-already-closed' }, { tab: 'tab-33-closed', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])

    // Cold worker restart: lexicographically first live tab ('tab-01-live') must NOT have been evicted.
    const swCold = await startWorker(liveTabs, idb)
    await swCold.click({
      clientId: 'client-live-01-before-reload',
      focusSessionId: 'stored-live-01',
      profile: 'default',
      tab: 'tab-01-live'
    })

    expect(swCold.clients.openWindow).not.toHaveBeenCalled()
    expect([liveTabs[0].focused, liveTabs[0].queries, liveTabs[0].messages]).toEqual([
      1,
      0,
      [{ sessionId: 'stored-live-01', type: 'hermes:focus-session' }]
    ])
  })

  it('preserves a concurrent duplicated tab announcement that arrives while an earlier write is awaiting clients.get', async () => {
    const idb = createFakeIndexedDB()
    const tabA = new FakeWindowClient(SCOPE, null, 'client-dup-a')
    const tabB = new FakeWindowClient(SCOPE, null, 'client-dup-b')
    const sw = await startWorker([tabA, tabB], idb)

    const tabAGate = { paused: () => {}, release: () => {} }
    const tabAPaused = new Promise<void>(resolve => {
      tabAGate.paused = resolve
    })
    const originalGet = sw.clients.get
    let interceptFirstA = true
    sw.clients.get = vi.fn(async (id: string) => {
      if (id === 'client-dup-a' && interceptFirstA) {
        interceptFirstA = false
        tabAGate.paused()
        await new Promise<void>(resolve => {
          tabAGate.release = resolve
        })
      }

      return originalGet(id)
    })

    // Tab A starts announcing and pauses mid-liveWebappClients; Tab B announces the same notifier id before A resumes.
    const postA = sw.postFrom({ id: 'client-dup-a' }, { tab: 'tab-dup-race', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])
    await tabAPaused

    const postB = sw.postFrom({ id: 'client-dup-b' }, { tab: 'tab-dup-race', type: 'hermes:client-id' }, [
      { postMessage: vi.fn() } as unknown as MessagePort
    ])
    tabAGate.release()
    await Promise.all([postA, postB])

    // Cold worker restart: both duplicated tabs must still be recorded, so a stale-clientId click is ambiguous.
    const swCold = await startWorker([tabA, tabB], idb)
    await swCold.click({
      clientId: 'client-before-dup-reload',
      connectionId: 'mini',
      focusSessionId: 'dup-race-session',
      profile: 'research',
      tab: 'tab-dup-race'
    })

    expect(swCold.clients.openWindow).toHaveBeenCalledWith(
      `${SCOPE}?win=secondary&connectionId=mini&profile=research#/dup-race-session`
    )
    expect([tabA.focused, tabB.focused, tabA.queries, tabB.queries]).toEqual([0, 0, 0, 0])
  })
})
