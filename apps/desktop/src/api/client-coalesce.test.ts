// @vitest-environment jsdom
import { afterEach, describe, expect, it, type Mock, vi } from 'vitest'

import { hermesApi, HermesGateway, setApiRequestConnection } from './client'

describe('hermesApi in-flight GET coalescing', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    setApiRequestConnection(null)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop, writable: true })
  })

  function installMockApi(api: Mock) {
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api },
      writable: true
    })
  }

  it('coalesces concurrent identical GET requests and issues a fresh call after settlement', async () => {
    const first = Promise.withResolvers<{ ok: boolean }>()
    const second = Promise.withResolvers<{ ok: boolean }>()
    const api = vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    installMockApi(api)

    const a = hermesApi<{ ok: boolean }>({ path: '/api/profiles' })
    const b = hermesApi<{ ok: boolean }>({ path: '/api/profiles' })

    expect(api).toHaveBeenCalledTimes(1)
    first.resolve({ ok: true })
    expect(await Promise.all([a, b])).toEqual([{ ok: true }, { ok: true }])

    const c = hermesApi<{ ok: boolean }>({ path: '/api/profiles' })
    expect(api).toHaveBeenCalledTimes(2)
    second.resolve({ ok: false })
    expect(await c).toEqual({ ok: false })
  })

  it('never coalesces mutations or distinct profile/connection scopes', async () => {
    const api = vi.fn(() => Promise.withResolvers<unknown>().promise)
    installMockApi(api)

    void hermesApi({ path: '/api/config', profile: 'default' })
    void hermesApi({ path: '/api/config', profile: 'ops' })
    void hermesApi({ connectionId: 'remote-1', path: '/api/config', profile: 'default' })
    void hermesApi({ body: { a: 1 }, method: 'POST', path: '/api/config' })
    void hermesApi({ body: { a: 1 }, method: 'POST', path: '/api/config' })

    expect(api).toHaveBeenCalledTimes(5)
  })
})

describe('HermesGateway profiles.list burst coalescing', () => {
  it('shares concurrent and <= 1 s settled profiles.list calls, and clears on profiles mutation or expiry', async () => {
    vi.useFakeTimers()
    const gw = new HermesGateway()
    const first = Promise.withResolvers<{ profiles: Array<{ name: string }> }>()
    const dispatch = vi
      .spyOn(gw as unknown as { dispatchRequest: (...args: unknown[]) => Promise<unknown> }, 'dispatchRequest')
      .mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce({ ok: true })
      .mockResolvedValueOnce({ profiles: [{ name: 'after' }] })

    const a = gw.request('profiles.list', { include_sessions: false })
    const b = gw.request('profiles.list', { include_sessions: false })
    expect(dispatch).toHaveBeenCalledTimes(1)
    first.resolve({ profiles: [{ name: 'default' }] })
    expect(await Promise.all([a, b])).toEqual([{ profiles: [{ name: 'default' }] }, { profiles: [{ name: 'default' }] }])

    // Within 1 s, a follow-up identical call reuses the settled response.
    vi.advanceTimersByTime(600)
    expect(await gw.request('profiles.list', { include_sessions: false })).toEqual({ profiles: [{ name: 'default' }] })
    expect(dispatch).toHaveBeenCalledTimes(1)

    // A mutating profiles.* RPC invalidates the cache immediately.
    await gw.request('profiles.update', { name: 'default' })
    expect(await gw.request('profiles.list', { include_sessions: false })).toEqual({ profiles: [{ name: 'after' }] })
    expect(dispatch).toHaveBeenCalledTimes(3)
    vi.useRealTimers()
  })

  it('drops in-flight and overlapping profiles.list on mutation settle, sessions.changed, and invalidateAllProfilesListCaches', async () => {
    vi.useFakeTimers()
    const { invalidateAllProfilesListCaches } = await import('./client')
    const handlers: Array<(event: { type: string }) => void> = []
    const origOnEvent = HermesGateway.prototype.onEvent
    const onEventSpy = vi.spyOn(HermesGateway.prototype, 'onEvent').mockImplementation(function (
      this: HermesGateway,
      handler
    ) {
      handlers.push(handler as (event: { type: string }) => void)

      return origOnEvent.call(this, handler)
    })
    const gw = new HermesGateway()
    onEventSpy.mockRestore()
    const mutation = Promise.withResolvers<{ ok: boolean }>()
    const overlapRead = Promise.withResolvers<{ profiles: Array<{ name: string }> }>()
    const freshRead = Promise.withResolvers<{ profiles: Array<{ name: string }> }>()
    const dispatch = vi
      .spyOn(gw as unknown as { dispatchRequest: (...args: unknown[]) => Promise<unknown> }, 'dispatchRequest')
      .mockReturnValueOnce(mutation.promise)
      .mockReturnValueOnce(overlapRead.promise)
      .mockReturnValueOnce(freshRead.promise)

    // 1. Start a profiles mutation; while it is in flight, a poll starts and settles with old data.
    const mutP = gw.request('profiles.configure', { name: 'bot' })
    const oldP = gw.request('profiles.list', { include_sessions: false })
    overlapRead.resolve({ profiles: [{ name: 'old' }] })
    expect(await oldP).toEqual({ profiles: [{ name: 'old' }] })

    // 2. Mutation settles -> cache must be cleared so the next refresh does NOT return 'old'.
    mutation.resolve({ ok: true })
    await mutP
    const nextP = gw.request('profiles.list', { include_sessions: false })
    expect(dispatch).toHaveBeenCalledTimes(3)
    freshRead.resolve({ profiles: [{ name: 'new' }] })
    expect(await nextP).toEqual({ profiles: [{ name: 'new' }] })

    // 3. HTTP-side invalidateAllProfilesListCaches clears the settled entry.
    invalidateAllProfilesListCaches()
    const afterHttp = Promise.withResolvers<{ profiles: Array<{ name: string }> }>()
    dispatch.mockReturnValueOnce(afterHttp.promise)
    const p4 = gw.request('profiles.list', { include_sessions: true })
    expect(dispatch).toHaveBeenCalledTimes(4)

    // 4. sessions.changed evicts pending include_sessions: true read so its late response isn't reused.
    for (const fn of handlers) {
      fn({ type: 'sessions.changed' })
    }
    afterHttp.resolve({ profiles: [{ name: 'stale-sess' }] })
    await p4
    dispatch.mockResolvedValueOnce({ profiles: [{ name: 'fresh-sess' }] })
    expect(await gw.request('profiles.list', { include_sessions: true })).toEqual({ profiles: [{ name: 'fresh-sess' }] })
    expect(dispatch).toHaveBeenCalledTimes(5)
    vi.useRealTimers()
  })
})
