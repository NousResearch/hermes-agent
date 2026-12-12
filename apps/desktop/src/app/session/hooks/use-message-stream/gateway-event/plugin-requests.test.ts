import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { createPluginContext } from '@/contrib/plugin'
import { abortPluginRequest } from '@/contrib/plugin-requests'
import { createClientSessionState } from '@/lib/chat-runtime'
import { resetServerRequestsForTests } from '@/store/server-requests'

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
    $apiRequestScope.setKey('profile', 'work')
    await settled(saving.respond, saving.decline)
    expect(signal?.aborted).toBe(true)
    expect(saving.respond).toHaveBeenCalledWith({ error: 'owner changed', ok: false })
    disposers.forEach(dispose => dispose())
  })
})
