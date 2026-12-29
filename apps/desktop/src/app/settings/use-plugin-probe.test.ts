// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ProbeResult } from './plugin-install-run'
import { usePluginProbe } from './use-plugin-probe'

const found = (agentName: string): ProbeResult => ({ ok: true, agent: true, agentName, desktop: false, warnings: [] })

const deferred = <T>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => (resolve = done))

  return { promise, resolve }
}

afterEach(() => vi.unstubAllGlobals())

describe('usePluginProbe', () => {
  it('passes the requested pin to both native inspection and host disclosure', async () => {
    const pin = 'c'.repeat(40)

    const capabilities = {
      declared: ['conversation.cards'],
      hash: 'b'.repeat(64),
      descriptions: { 'conversation.cards': 'Post cards' }
    }

    const probePluginRepo = vi.fn(async () => ({
      ...found('native'),
      sha: pin,
      declaredCapabilities: capabilities.declared
    }))
    const gateway = vi.fn(async () => ({ ...found('host'), sha: pin, capabilities }))
    vi.stubGlobal('hermesDesktop', { probePluginRepo })
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))
    act(() => result.current.start('owner/repo', pin))
    await waitFor(() => expect(result.current.probe?.capabilities).toEqual(capabilities))
    expect(probePluginRepo).toHaveBeenCalledWith({ identifier: 'owner/repo', ref: pin })
    expect(gateway).toHaveBeenCalledWith('owner/repo', pin)
  })

  it('answers unavailable when neither Electron nor the gateway can inspect', async () => {
    const { result } = renderHook(() => usePluginProbe('unavailable here'))

    act(() => result.current.start('owner/repo'))

    await waitFor(() =>
      expect(result.current.probe).toMatchObject({ ok: false, unavailable: true, error: 'unavailable here' })
    )
  })

  it('keeps the newest inspection when an older gateway answer lands late', async () => {
    const first = deferred<ProbeResult>()
    const second = deferred<ProbeResult>()
    const gateway = vi.fn((repo: string) => (repo === 'a' ? first.promise : second.promise))
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('a'))
    act(() => result.current.start('b'))
    const settled = result.current.settled()
    await act(async () => second.resolve(found('b')))
    await act(async () => first.resolve(found('a')))

    expect(result.current.probe?.agentName).toBe('b')
    expect((await settled)?.agentName).toBe('b')
  })

  it('drops an answer that lands after cancel', async () => {
    const late = deferred<ProbeResult>()
    const { result } = renderHook(() => usePluginProbe('unavailable', () => late.promise))

    act(() => result.current.start('a'))
    act(() => result.current.cancel())
    await act(async () => late.resolve(found('a')))

    expect(result.current.probe).toBeNull()
    expect(await result.current.settled()).toBeNull()
  })

  it('keeps native component detection when an older host has no disclosure', async () => {
    const probePluginRepo = vi.fn(async () => ({ ...found('native'), declaredCapabilities: ['conversation.cards'] }))
    const gateway = vi.fn(async () => found('gateway'))
    vi.stubGlobal('hermesDesktop', { probePluginRepo })
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))

    await waitFor(() => expect(result.current.probe?.agentName).toBe('native'))
    expect(result.current.probe?.capabilities).toBeUndefined()
    expect(probePluginRepo).toHaveBeenCalledWith({ identifier: 'owner/repo' })
    expect(gateway).toHaveBeenCalledWith('owner/repo')
  })

  it('keeps native component detection when the host cannot inspect', async () => {
    vi.stubGlobal('hermesDesktop', {
      probePluginRepo: vi.fn(async () => ({ ...found('native'), declaredCapabilities: ['conversation.cards'] }))
    })
    const gateway = vi.fn(async () => ({ ...found('host'), ok: false, agent: false, error: 'host down' }))
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))

    await waitFor(() => expect(result.current.probe?.agentName).toBe('native'))
    expect(result.current.probe?.ok).toBe(true)
    expect(result.current.probe?.capabilities).toBeUndefined()
  })

  it('never asks the host about a native inspection that declares no capabilities', async () => {
    // Stock behaviour for a capability-less plugin: the native inspection stands on its own, usable before
    // (and regardless of whether) a slow or unreachable host answers.
    const native = { ...found('plain'), sha: 'a'.repeat(40), declaredCapabilities: [] }
    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const held = deferred<ProbeResult>()
    const gateway = vi.fn(() => held.promise)
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/plain'))

    await waitFor(() => expect(result.current.probe).toEqual(native))
    expect(await result.current.settled()).toEqual(native)
    expect(gateway).not.toHaveBeenCalled()
  })

  it('shows a declared capability only with the connected hosts disclosure', async () => {
    const capabilities = {
      declared: ['conversation.cards'],
      hash: 'b'.repeat(64),
      descriptions: { 'conversation.cards': 'Post cards' }
    }

    const native = { ...found('native'), sha: 'a'.repeat(40), declaredCapabilities: ['conversation.cards'] }
    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const held = deferred<ProbeResult>()
    const gateway = vi.fn(() => held.promise)
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))
    await waitFor(() => expect(gateway).toHaveBeenCalledWith('owner/repo'))

    expect(result.current.probe).toBeNull()
    await act(async () => held.resolve({ ...found('host'), sha: 'a'.repeat(40), capabilities }))
    expect(result.current.probe?.capabilities).toEqual(capabilities)
  })

  it('keeps the native component detection under the hosts disclosure and reviewed commit', async () => {
    const capabilities = {
      declared: ['conversation.cards'],
      hash: 'b'.repeat(64),
      descriptions: { 'conversation.cards': 'Post cards' }
    }

    const native = {
      ...found('native'),
      desktop: true,
      desktopName: 'native-desktop',
      sha: 'a'.repeat(40),
      warnings: ['insecure scheme'],
      declaredCapabilities: ['conversation.cards']
    }

    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const gateway = vi.fn(async () => ({ ...found('host'), sha: 'c'.repeat(40), capabilities }))
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))

    await waitFor(() => expect(result.current.probe).not.toBeNull())
    expect(result.current.probe).toEqual({ ...native, sha: 'c'.repeat(40), capabilities })
  })

  it('asks the host when the native inspection does not say what the plugin declares', async () => {
    // An inspection without a declaration (a client that predates it) cannot rule out capabilities.
    const capabilities = {
      declared: ['conversation.cards'],
      hash: 'b'.repeat(64),
      descriptions: { 'conversation.cards': 'Post cards' }
    }

    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => found('native')) })
    const gateway = vi.fn(async () => ({ ...found('host'), sha: 'a'.repeat(40), capabilities }))
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))
    await waitFor(() => expect(result.current.probe?.capabilities).toEqual(capabilities))
  })

  it('does not restart an inspection when the caller passes a fresh gateway closure each render', async () => {
    const gateway = vi.fn(async (_repo: string) => found('one'))
    const { result, rerender } = renderHook(() => usePluginProbe('unavailable', repo => gateway(repo)))

    act(() => result.current.start('owner/repo'))
    await waitFor(() => expect(result.current.probe?.agentName).toBe('one'))
    const start = result.current.start
    rerender()

    expect(result.current.start).toBe(start)
    expect(gateway).toHaveBeenCalledTimes(1)
  })

  it('falls back to the gateway when native inspection is unavailable', async () => {
    const pin = 'd'.repeat(40)
    const probePluginRepo = vi.fn(async () => ({
      ok: false,
      agent: false,
      desktop: false,
      warnings: [],
      unavailable: true,
      error: 'git is not available'
    }))
    const host = { ...found('host'), sha: pin, catalogPin: true }
    const gateway = vi.fn(async () => host)
    vi.stubGlobal('hermesDesktop', { probePluginRepo })
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo', pin))

    await waitFor(() => expect(result.current.probe).toEqual(host))
    expect(gateway).toHaveBeenCalledWith('owner/repo', pin)
  })

  it('lets the gateway choose the commit only when none of the plugin runs in Desktop', async () => {
    const native = { ok: false, agent: false, desktop: false, warnings: [], unavailable: true, error: 'no git' }
    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const agentOnly = { ...found('host'), agent: true, desktop: false, sha: 'b'.repeat(40) }
    const gateway = vi.fn<() => Promise<ProbeResult>>()
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    // No pin, and a pin the gateway's own catalog has moved past.
    for (const ref of [undefined, 'a'.repeat(40)]) {
      gateway.mockResolvedValueOnce({ ...agentOnly, desktop: true })
      act(() => result.current.start('owner/both', ref))
      await act(() => result.current.settled())
      expect(result.current.probe).toEqual(native)

      gateway.mockResolvedValueOnce(agentOnly)
      act(() => result.current.start('owner/agent', ref))
      await act(() => result.current.settled())
      expect(result.current.probe).toEqual(agentOnly)
    }
  })

  it('does not ask the gateway when native inspection fails for a reason other than unavailability', async () => {
    const native = {
      ok: false,
      agent: false,
      desktop: false,
      warnings: [],
      error: 'Repository not found'
    }
    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const gateway = vi.fn(async () => found('host'))
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))

    await waitFor(() => expect(result.current.probe).toEqual(native))
    expect(gateway).not.toHaveBeenCalled()
  })

  it('returns a gateway read error when native is unavailable, and keeps native when gateway is also unavailable', async () => {
    const native = {
      ok: false,
      agent: false,
      desktop: false,
      warnings: [],
      unavailable: true,
      error: 'git is not available'
    }
    vi.stubGlobal('hermesDesktop', { probePluginRepo: vi.fn(async () => native) })
    const gatewayError = { ok: false, agent: false, desktop: false, warnings: [], error: 'Clone failed' }
    const gateway = vi
      .fn<() => Promise<ProbeResult>>()
      .mockResolvedValueOnce(gatewayError)
      .mockResolvedValueOnce({ ...gatewayError, unavailable: true, error: 'Method not found' })
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/first'))
    await waitFor(() => expect(result.current.probe).toEqual(gatewayError))

    act(() => result.current.start('owner/second'))
    await waitFor(() => expect(result.current.probe).toEqual(native))
  })

  it('drops a late gateway fallback answer after cancel', async () => {
    const late = deferred<ProbeResult>()
    vi.stubGlobal('hermesDesktop', {
      probePluginRepo: vi.fn(async () => ({
        ok: false,
        agent: false,
        desktop: false,
        warnings: [],
        unavailable: true,
        error: 'git is not available'
      }))
    })
    const gateway = vi.fn(() => late.promise)
    const { result } = renderHook(() => usePluginProbe('unavailable', gateway))

    act(() => result.current.start('owner/repo'))
    await waitFor(() => expect(gateway).toHaveBeenCalledTimes(1))
    act(() => result.current.cancel())
    await act(async () => late.resolve(found('late')))

    expect(result.current.probe).toBeNull()
    expect(await result.current.settled()).toBeNull()
  })
})
