import { JSON_RPC_REQUEST_ABANDONED } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { pluginRequestScope } from '@/api/plugins'
import { createPluginContext } from '@/contrib/plugin'
import { abortPluginRequest } from '@/contrib/plugin-requests'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile } from '@/store/profile'
import { resetServerRequestsForTests } from '@/store/server-requests'
import {
  $selectedStoredSessionId,
  $sessions,
  forgetSessionOwnerHintsForSession,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

// SAFETY: plugin.request reads none of these; handleServerRequest only needs the shape.
const deps = {
  activeSessionIdRef: { current: null },
  sessionInterrupted: () => false,
  sessionStateByRuntimeIdRef: { current: new Map() },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('stored-session')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

function deliver(method: string, params: Record<string, unknown>, activeSessionId: null | string) {
  const respond = vi.fn()
  const fail = vi.fn()
  const decline = vi.fn()

  const handled = handleServerRequest(
    { decline, fail, id: 'srq-1', method, params, profile: 'default', respond },
    deps,
    activeSessionId
  )

  return { decline, fail, handled, respond }
}

afterEach(() => {
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  setConnection(null)
  forgetSessionOwnerHintsForSession('twin')
  $activeGatewayProfile.set('default')
  $apiRequestScope.set({ connectionId: null, profile: null })
  resetServerRequestsForTests()
})

describe('plugin.request routing', () => {
  const ask = (plugin: string, name: string, payload: unknown = { n: 1 }) =>
    deliver('plugin.request', { name, payload, plugin, session_id: 'session-a' }, 'session-a')

  const settled = async (respond: ReturnType<typeof vi.fn>, decline: ReturnType<typeof vi.fn>) => {
    await vi.waitFor(() => expect(respond.mock.calls.length + decline.mock.calls.length).toBe(1))
  }

  it("reaches only the sending plugin's own handler, and its answer is the call's value", async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    const other = createPluginContext('other', dispose => void disposers.push(dispose))
    const seen: unknown[] = []

    pen.onRequest('canvas.run', async request => {
      seen.push(request)

      return { ran: request.payload }
    })
    other.onRequest('canvas.run', () => 'never')

    const answered = ask('pen-canvas', 'canvas.run')
    await settled(answered.respond, answered.decline)
    expect(answered.respond).toHaveBeenCalledWith({ ok: true, value: { ran: { n: 1 } } })
    expect(seen).toMatchObject([
      { payload: { n: 1 }, sessionId: 'session-a', windowServesProfile: true, windowShowsSession: true }
    ])

    // No handler under that plugin's id here (the desktop half is off in this window): a decline,
    // so another window that has it still answers (and with none, the backend refuses at once).
    const missing = ask('pen-canvas', 'canvas.other')
    await settled(missing.respond, missing.decline)
    expect(missing.decline).toHaveBeenCalledTimes(1)

    // Unloading the plugin removes the handler with it.
    disposers.forEach(dispose => dispose())
    const gone = ask('pen-canvas', 'canvas.run')
    await settled(gone.respond, gone.decline)
    expect(gone.decline).toHaveBeenCalledTimes(1)
    expect(gone.respond).not.toHaveBeenCalled()
  })

  it('leaves the request to another window on decline and reports a throw as the failure', async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))

    pen.onRequest('canvas.run', request => request.decline())
    pen.onRequest('canvas.boom', () => {
      throw new Error('editor not ready')
    })

    const declined = ask('pen-canvas', 'canvas.run')
    await settled(declined.respond, declined.decline)
    expect(declined.decline).toHaveBeenCalledTimes(1)
    expect(declined.respond).not.toHaveBeenCalled()

    const thrown = ask('pen-canvas', 'canvas.boom')
    await settled(thrown.respond, thrown.decline)
    expect(thrown.respond).toHaveBeenCalledWith({ error: 'editor not ready', ok: false })
    disposers.forEach(dispose => dispose())
  })

  it("never says a background profile's chat is shown here, even on the chat in view", async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    const seen: boolean[][] = []

    pen.onRequest('canvas.run', request => {
      seen.push([request.windowServesProfile, request.windowShowsSession])

      return request.windowShowsSession ? 'acted' : request.decline()
    })

    const fromBackground = { decline: vi.fn(), fail: vi.fn(), respond: vi.fn() }
    handleServerRequest(
      {
        ...fromBackground,
        id: 'srq-bg',
        method: 'plugin.request',
        params: { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'session-a' },
        profile: 'work'
      },
      deps,
      'session-a'
    )
    await settled(fromBackground.respond, fromBackground.decline)
    expect(fromBackground.decline).toHaveBeenCalledTimes(1)

    const fromThisProfile = ask('pen-canvas', 'canvas.run')
    await settled(fromThisProfile.respond, fromThisProfile.decline)
    expect(fromThisProfile.respond).toHaveBeenCalledWith({ ok: true, value: 'acted' })
    expect(seen).toEqual([
      [false, false],
      [true, true]
    ])
    disposers.forEach(dispose => dispose())
  })

  it('aborts the running handler when the backend withdraws the request', async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    let signal: AbortSignal | undefined

    pen.onRequest(
      'canvas.slow',
      request =>
        new Promise((_, reject) => {
          signal = request.signal
          request.signal.addEventListener('abort', () => reject(new Error('stopped')))
        })
    )

    const slow = ask('pen-canvas', 'canvas.slow')
    await vi.waitFor(() => expect(signal).toBeDefined())
    expect(signal?.aborted).toBe(false)
    abortPluginRequest('srq-1')
    await settled(slow.respond, slow.decline)
    expect(signal?.aborted).toBe(true)
    disposers.forEach(dispose => dispose())
  })

  it("acts for the chat of the gateway the window switched to, the one its REST calls go to", async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    pen.onRequest('canvas.run', request => (request.windowServesProfile ? 'acted' : request.decline()))
    $apiRequestScope.set({ connectionId: 'conn-b', profile: null })

    const request = { decline: vi.fn(), fail: vi.fn(), respond: vi.fn() }
    handleServerRequest(
      {
        ...request,
        connectionId: 'conn-b',
        id: 'srq-b',
        method: 'plugin.request',
        params: { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'session-a' },
        profile: 'default'
      },
      deps,
      'session-a'
    )
    await settled(request.respond, request.decline)
    expect(request.respond).toHaveBeenCalledWith({ ok: true, value: 'acted' })
    disposers.forEach(dispose => dispose())
  })

  it('aborts the running handler when the window switches to another profile', async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    let signal: AbortSignal | undefined

    pen.onRequest(
      'canvas.save',
      request =>
        new Promise((_, reject) => {
          signal = request.signal
          request.signal.addEventListener('abort', () => reject(new Error('owner changed')))
        })
    )

    const saving = ask('pen-canvas', 'canvas.save')
    await vi.waitFor(() => expect(signal).toBeDefined())
    expect(signal?.aborted).toBe(false)
    $activeGatewayProfile.set('work')
    await settled(saving.fail, saving.decline)
    expect(signal?.aborted).toBe(true)
    expect(saving.fail).toHaveBeenCalledWith(JSON_RPC_REQUEST_ABANDONED, expect.any(String))
    expect(saving.respond).not.toHaveBeenCalled()
    disposers.forEach(dispose => dispose())
  })

  // `ctx.rest` goes to the agent of the chat in front, not to the window's own: work asked for by
  // another agent's chat would read and write the wrong agent's data.
  it('serves the agent of the chat in front and stops when another agent comes to the front', async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    let signal: AbortSignal | undefined

    pen.onRequest('canvas.run', request => {
      if (!request.windowServesProfile) {
        return request.decline()
      }

      signal = request.signal

      return new Promise((_, reject) => signal?.addEventListener('abort', () => reject(new Error('owner changed'))))
    })
    $sessions.set([
      { id: 'work-chat', profile: 'work' },
      { id: 'home-chat', profile: 'default' }
    ] as never)
    $selectedStoredSessionId.set('work-chat')

    // Every request arrives tagged with the window's agent (`default`), whichever chat it is from.
    const from = (chat: string) =>
      deliver('plugin.request', { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: chat }, chat)

    const background = from('home-chat')
    await settled(background.respond, background.decline)
    expect(background.decline).toHaveBeenCalledTimes(1)

    const inFront = from('work-chat')
    await vi.waitFor(() => expect(signal).toBeDefined())
    $selectedStoredSessionId.set('home-chat')
    await settled(inFront.fail, inFront.decline)
    expect(signal?.aborted).toBe(true)
    expect(inFront.respond).not.toHaveBeenCalled()
    disposers.forEach(dispose => dispose())
  })

  // A chat moved to another machine keeps its id. The socket the request came on says whose copy asks.
  const twin = (machine: string) => ({ connection_id: machine, id: 'twin', profile: 'work' })

  const copies: [string, object[], string[]][] = [
    ['local row first', [twin('local'), twin('studio')], []],
    ['studio row first', [twin('studio'), twin('local')], []],
    ['local row without a machine, last', [twin('studio'), { id: 'twin', profile: 'work' }], []],
    ['local row without a machine, first', [{ id: 'twin', profile: 'work' }, twin('studio')], []],
    ['local copy opened last', [twin('studio'), twin('local')], ['local']],
    ['studio copy opened last', [twin('local'), twin('studio')], ['studio']],
    ['both copies opened', [twin('local'), twin('studio')], ['local', 'studio']]
  ]

  it.each(copies)('two machines hold a chat with one id, %s: each copy is its own machine', async (_, rows, hints) => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    pen.onRequest('canvas.run', request => (request.windowServesProfile ? 'served' : request.decline()))
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $apiRequestScope.set({ connectionId: 'local', profile: null })
    $sessions.set([
      ...rows,
      { connection_id: 'local', id: 'here', profile: 'work' },
      { connection_id: 'studio', id: 'there', profile: 'work' }
    ] as never)
    hints.forEach(connectionId => setSessionOwnerHint('twin', { connectionId, profile: 'work' }))

    const served: Record<string, string[]> = {}

    for (const front of ['here', 'there']) {
      $selectedStoredSessionId.set(front)
      served[front] = []

      for (const machine of ['local', 'studio']) {
        const request = { decline: vi.fn(), fail: vi.fn(), respond: vi.fn() }
        const params = { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'twin' }
        // Tagged with the socket's machine and the window's agent, as every request is.
        const wire = { connectionId: machine, id: `srq-${machine}`, method: 'plugin.request', params, profile: 'default' }
        handleServerRequest({ ...request, ...wire }, deps, 'other')
        await settled(request.respond, request.decline)
        request.respond.mock.calls.length && served[front].push(machine)
      }
    }

    expect(served).toEqual({ here: ['local'], there: ['studio'] })
    disposers.forEach(dispose => dispose())
  })

  it("keeps the request's own agent when only another machine's copy is known", async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    pen.onRequest('canvas.run', request => (request.windowServesProfile ? 'served' : request.decline()))
    $apiRequestScope.set({ connectionId: 'local', profile: null })
    $sessions.set([twin('studio')] as never)

    const request = { decline: vi.fn(), fail: vi.fn(), respond: vi.fn() }
    const params = { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'twin' }
    const wire = { connectionId: 'local', id: 'srq-1', method: 'plugin.request', params, profile: 'default' }
    handleServerRequest({ ...request, ...wire }, deps, 'other')
    await settled(request.respond, request.decline)
    expect(request.respond).toHaveBeenCalledWith({ ok: true, value: 'served' })
    disposers.forEach(dispose => dispose())
  })

  // The signal is advice: a handler may never look at it, and its next read reaches the new agent.
  it('never sends what a handler that ignores the abort returns, and settles the request once', async () => {
    const disposers: (() => void)[] = []
    const pen = createPluginContext('pen-canvas', dispose => void disposers.push(dispose))
    let release = () => {}
    let finished = 0
    pen.onRequest('canvas.run', async () => {
      await new Promise<void>(resolve => (release = resolve))
      finished += 1

      return `data of ${pluginRequestScope().profile}`
    })
    $sessions.set([
      { id: 'home-chat', profile: 'default' },
      { id: 'work-chat', profile: 'work' }
    ] as never)
    $selectedStoredSessionId.set('home-chat')

    const late = deliver(
      'plugin.request',
      { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'home-chat' },
      'home-chat'
    )

    $selectedStoredSessionId.set('work-chat')
    // Back in front before the handler ends: what it read in between may still be the other agent's.
    $selectedStoredSessionId.set('home-chat')
    $selectedStoredSessionId.set('work-chat')
    release()
    await vi.waitFor(() => expect(finished).toBe(1))
    await new Promise(resolve => setTimeout(resolve))
    expect(late.respond).not.toHaveBeenCalled()
    // Not a decline: that would run it again in the next window.
    expect(late.decline).not.toHaveBeenCalled()
    expect(late.fail).toHaveBeenCalledTimes(1)

    $selectedStoredSessionId.set('home-chat')

    const inTime = deliver(
      'plugin.request',
      { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: 'home-chat' },
      'home-chat'
    )

    release()
    await settled(inTime.respond, inTime.decline)
    $selectedStoredSessionId.set('work-chat')
    expect(inTime.respond).toHaveBeenCalledWith({ ok: true, value: 'data of default' })
    expect(inTime.fail).not.toHaveBeenCalled()
    disposers.forEach(dispose => dispose())
  })
})
