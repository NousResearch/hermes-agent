import { webcrypto } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { runInNewContext } from 'node:vm'
import { MessageChannel } from 'node:worker_threads'

import { describe, expect, it, vi } from 'vitest'

const script = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../../public/hermes-notifications-sw.js'), 'utf8')

function worker(language = 'en-US') {
  const callbacks = new Map<string, (event: unknown) => void>()
  const registration = { scope: 'https://hermes.example/webapp/hermes-notifications/', showNotification: vi.fn() }
  const clients = { get: vi.fn(), matchAll: vi.fn().mockResolvedValue([]), openWindow: vi.fn() }

  const self = {
    addEventListener: (type: string, callback: (event: unknown) => void) => callbacks.set(type, callback),
    clients,
    navigator: { language },
    registration
  }

  runInNewContext(script, { clearTimeout, crypto: webcrypto, MessageChannel, self, setTimeout, TextEncoder, URL })

  function send(type: string, event: object) {
    let pending: Promise<unknown> | undefined
    callbacks.get(type)?.({
      ...event,
      waitUntil: (promise: Promise<unknown>) => {
        pending = promise
      }
    })

    return pending
  }

  return { clients, registration, send }
}

describe('web push notification service worker', () => {
  it('shows a generic push with an admission tag and opens the profile-aware login-safe URL', async () => {
    const { clients, registration, send } = worker()
    const id = '1'.repeat(32)

    const pending = send('push', {
      data: { json: () => ({ id, kind: 'turn', profile: 'work', session: 'old-chat', text: 'private text' }) }
    })

    await pending

    expect(registration.showNotification).toHaveBeenCalledWith('Hermes', {
      body: 'Response ready',
      data: { push: true, pushProfile: 'work', pushSession: 'old-chat' },
      renotify: false,
      tag: `hermes:push:${id}`
    })
    await send('notificationclick', {
      notification: { close: vi.fn(), tag: registration.showNotification.mock.calls[0][1].tag, data: registration.showNotification.mock.calls[0][1].data }
    })
    expect(clients.get).not.toHaveBeenCalled()
    expect(clients.openWindow).toHaveBeenCalledWith('https://hermes.example/webapp/?profile=work&pushSession=old-chat')
  })

  it('keeps a malformed push visible while refusing its proposed target', async () => {
    const { clients, registration, send } = worker()
    await send('push', { data: { json: () => ({ id: 'bad', kind: 'turn', profile: 'work', session: '//elsewhere' }) } })
    const options = registration.showNotification.mock.calls[0][1]
    expect(options.data).toEqual({ push: true })
    await send('notificationclick', { notification: { close: vi.fn(), data: options.data } })
    expect(clients.openWindow).toHaveBeenCalledWith('https://hermes.example/webapp/')
  })
})

it('displays a valid preview without putting private text in click data', async () => {
  const { clients, registration, send } = worker('pl-PL')
  const id = '2'.repeat(32)
  await send('push', {
    data: { json: () => ({ id, kind: 'turn', preview: { body: 'Podsumowanie 🧪', title: 'Tytuł' }, profile: 'work', session: 'old-chat' }) }
  })
  const [title, options] = registration.showNotification.mock.calls[0]
  expect(title).toBe('Tytuł')
  expect(options).toMatchObject({ body: 'Podsumowanie 🧪', data: { push: true, pushProfile: 'work', pushSession: 'old-chat' } })
  expect(Object.keys(options.data)).toEqual(['push', 'pushSession', 'pushProfile'])
  await send('notificationclick', { notification: { close: vi.fn(), data: options.data } })
  expect(clients.openWindow).toHaveBeenCalledWith('https://hermes.example/webapp/?profile=work&pushSession=old-chat')
})

it.each([
  { target: '../other', preview: { body: 'Private', title: 'Secret' } },
  { target: 'chat', preview: { body: '🧪'.repeat(241), title: 'Secret' } },
  { target: 'chat', preview: { body: '', title: 'Secret' } },
  { target: 'chat', preview: { body: '<think>Private</think>' } },
  { target: 'chat', preview: { body: 'Private', title: 42 } }
])('uses a Polish generic notification for an invalid preview or target', async ({ target, preview }) => {
  const { registration, send } = worker('pl-PL')
  await send('push', { data: { json: () => ({ id: '3'.repeat(32), kind: 'turn', preview, profile: 'work', session: target }) } })
  expect(registration.showNotification).toHaveBeenCalledWith('Hermes', expect.objectContaining({ body: 'Odpowiedź gotowa' }))
})

it('focuses the unique live admitting document without opening a new document', async () => {
  const { clients, registration, send } = worker()
  const id = '4'.repeat(32)
  const activated = vi.fn()

  const owner = {
    id: 'browser-owned',
    type: 'window',
    frameType: 'top-level',
    url: 'https://hermes.example/webapp/?profile=work#/different-chat',
    focus: vi.fn(),
    postMessage: vi.fn((_, [port]) => {
      port.onmessage = ({ data }: { data: unknown }) => {
        activated(data)
        port.postMessage({ outcome: 'applied' })
        port.close()
      }

      port.postMessage({ ready: true, version: 2, id, clientId: 'irrelevant-claimed-id' })
    })
  }

  owner.focus.mockResolvedValue(owner)
  clients.matchAll.mockResolvedValue([owner])
  await send('push', { data: { json: () => ({ id, kind: 'turn', profile: 'work', session: 'old-chat' }) } })
  expect(clients.matchAll).not.toHaveBeenCalled()
  expect(owner.focus).not.toHaveBeenCalled()
  await send('notificationclick', {
    notification: { close: vi.fn(), tag: registration.showNotification.mock.calls[0][1].tag, data: registration.showNotification.mock.calls[0][1].data }
  })
  expect(clients.openWindow).not.toHaveBeenCalled()
  expect(owner.focus).toHaveBeenCalledOnce()
  expect(owner.postMessage.mock.calls[0]?.[0]).toMatchObject({ proof: expect.stringMatching(/^[0-9a-f]{64}$/) })
  expect(owner.postMessage.mock.calls[0]?.[0]).not.toHaveProperty('id')
  await vi.waitFor(() => expect(activated).toHaveBeenCalledWith({ open: true }))
})

it.each(['ambiguous', 'closed', 'silent', 'declined', 'spoofed', 'legacy'])('keeps the cold link when the initiating document is %s', async scenario => {
  const { clients, send } = worker()
  const base = 'https://hermes.example/webapp/'

  const make = (id: string, ready: boolean | undefined, url = base, frameType = 'top-level') => ({
    id, url, frameType, focus: vi.fn(), postMessage: vi.fn((_, [port]) => {
      if (ready !== undefined) { port.postMessage({ ready, version: scenario === 'legacy' ? undefined : 2, id: (scenario === 'spoofed' ? '7' : '5').repeat(32) }) }
      port.close()
    })
  })

  const owner = make('original', scenario === 'silent' ? undefined : scenario === 'declined' ? false : true)

  if (scenario === 'closed') { owner.focus.mockRejectedValue(new Error('window closed')) }
  const duplicate = make('duplicate', scenario === 'ambiguous')
  const unrelated = make('unrelated', true, base + 'login')
  const nested = make('nested', true, base, 'nested')
  clients.matchAll.mockResolvedValue([owner, duplicate, unrelated, nested])

  await send('notificationclick', {
    notification: { close: vi.fn(), tag: `hermes:push:${'5'.repeat(32)}`, data: {
      push: true, pushProfile: 'work', pushSession: 'old-chat'
    } }
  })

  expect(unrelated.postMessage).not.toHaveBeenCalled()
  expect(nested.postMessage).not.toHaveBeenCalled()
  expect(duplicate.focus).not.toHaveBeenCalled()
  expect(owner.focus).toHaveBeenCalledTimes(scenario === 'closed' ? 1 : 0)
  expect(clients.openWindow).toHaveBeenCalledExactlyOnceWith(base + '?profile=work&pushSession=old-chat')
})


it('drops an older clustered click still awaiting a live document', async () => {
  const { clients, send } = worker()
  const focused = vi.fn()
  let finishFirst!: () => void

  const first = {
    id: 'old-window', frameType: 'top-level', url: 'https://hermes.example/webapp/',
    focus: focused,
    postMessage: vi.fn((_, [port]) => {
      finishFirst = () => {
        port.postMessage({ ready: false })
        port.close()
      }
    })
  }

  clients.matchAll.mockResolvedValueOnce([first]).mockResolvedValueOnce([])

  const click = (session: string) => send('notificationclick', {
    notification: { close: vi.fn(), tag: `hermes:push:${'6'.repeat(32)}`, data: {
      push: true, pushProfile: 'work', pushSession: session
    } }
  })

  const older = click('older')
  await vi.waitFor(() => expect(first.postMessage).toHaveBeenCalledOnce())
  await click('latest')
  finishFirst()
  await older

  expect(focused).not.toHaveBeenCalled()
  expect(clients.openWindow).toHaveBeenCalledExactlyOnceWith('https://hermes.example/webapp/?profile=work&pushSession=latest')
})


it.each(['rejected', 'missing', 'missing alone'])('handles a %s terminal result without opening the original target twice', async outcome => {
  const { clients, send } = worker()
  const id = '8'.repeat(32)
  const applied = vi.fn()
  let complete!: () => void
  let closePort!: () => void

  const candidate = {
    id: 'original',
    frameType: 'top-level',
    url: 'https://hermes.example/webapp/',
    focus: vi.fn(),
    postMessage: vi.fn((_, [port]) => {
      closePort = () => port.close()

      port.onmessage = () => {
        complete = () => port.postMessage({ outcome: 'rejected' })

        if (outcome !== 'rejected') { applied() }
      }

      port.postMessage({ ready: true, id, version: 2 })
    })
  }

  candidate.focus.mockResolvedValue(candidate)
  clients.matchAll.mockResolvedValueOnce([candidate]).mockResolvedValueOnce([])

  const click = (session: string) => send('notificationclick', {
    notification: { close: vi.fn(), tag: `hermes:push:${id}`, data: {
      push: true, pushProfile: 'work', pushSession: session
    } }
  })

  const earlier = click('earlier')

  try {
    await vi.waitFor(() => expect(complete).toBeTypeOf('function'))
    const later = outcome === 'missing alone' ? undefined : click('later')
    // The newer click cannot even probe while the earlier command can still apply.
    await Promise.resolve()
    expect(clients.matchAll).toHaveBeenCalledOnce()
    expect(clients.openWindow).not.toHaveBeenCalled()

    if (outcome === 'rejected') { complete() }
    await Promise.all([earlier, later])

    expect(applied).toHaveBeenCalledTimes(outcome === 'rejected' ? 0 : 1)

    if (later) {
      expect(clients.openWindow).toHaveBeenCalledExactlyOnceWith('https://hermes.example/webapp/?profile=work&pushSession=later')
    } else {
      expect(clients.openWindow).not.toHaveBeenCalled()
    }
  } finally {
    closePort?.()
  }
})

it('falls back once on an explicit rejection after dispatch', async () => {
  const { clients, send } = worker()
  const id = '9'.repeat(32)
  const dispatched = vi.fn()

  const candidate = {
    id: 'original',
    frameType: 'top-level',
    url: 'https://hermes.example/webapp/',
    focus: vi.fn(),
    postMessage: vi.fn((_, [port]) => {
      port.onmessage = () => {
        dispatched()
        port.postMessage({ outcome: 'rejected' })
        port.close()
      }

      port.postMessage({ ready: true, version: 2, id })
    })
  }

  candidate.focus.mockResolvedValue(candidate)
  clients.matchAll.mockResolvedValue([candidate])

  await send('notificationclick', {
    notification: { close: vi.fn(), tag: `hermes:push:${id}`, data: {
      push: true, pushProfile: 'work', pushSession: 'old-chat'
    } }
  })

  expect(dispatched).toHaveBeenCalledOnce()
  expect(clients.openWindow).toHaveBeenCalledExactlyOnceWith('https://hermes.example/webapp/?profile=work&pushSession=old-chat')
})
