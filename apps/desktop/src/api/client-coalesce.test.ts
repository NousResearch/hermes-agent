// @vitest-environment jsdom
import { afterEach, describe, expect, it, type Mock, vi } from 'vitest'

import { hermesApi, hermesApiFresh, setApiRequestConnection } from './client'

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

  it('a fresh GET never joins the older flight, later readers join it, and profiles stay apart', async () => {
    const sends: Array<PromiseWithResolvers<string>> = []

    const api = vi.fn((_request: { profile?: string }) => {
      const send = Promise.withResolvers<string>()
      sends.push(send)

      return send.promise
    })

    installMockApi(api)

    const stale = hermesApi<string>({ path: '/api/learning/graph', profile: 'ops' })
    const fresh = hermesApiFresh<string>({ path: '/api/learning/graph', profile: 'ops' })
    const joined = hermesApi<string>({ path: '/api/learning/graph', profile: 'ops' })
    void hermesApiFresh<string>({ path: '/api/learning/graph', profile: 'default' })

    expect(api).toHaveBeenCalledTimes(3)
    expect(api.mock.calls.map(([request]) => request.profile)).toEqual(['ops', 'ops', 'default'])
    sends[0].resolve('pre-edit')
    sends[1].resolve('post-edit')
    expect(await Promise.all([stale, fresh, joined])).toEqual(['pre-edit', 'post-edit', 'post-edit'])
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
