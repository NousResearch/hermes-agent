/**
 * `useScreenPortalState` contract:
 * - request tokens fence slower replies against newer requests and pushed events (#110037)
 * - transient `display.status` failures retry with bounded backoff and wake on `gateway.ready`
 * - permanent `-32601` unavailability and `owner_removed` stop retrying immediately
 * - retries, listeners, and secondary-socket retention deduplicate per bot identity and clean up
 */

import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')

  return {
    Codicon: () => null,
    useValue: useStore,
    resolveSiblingWsUrl: vi.fn(),
    host: {
      onEvent: vi.fn(onGatewayEvent),
      requestProfile: vi.fn(),
      retainProfile: vi.fn()
    }
  }
})
vi.mock('./data', async () => {
  const { atom } = await import('nanostores')

  return {
    $lastRoster: atom<RosterRow[]>([]),
    botSelectionKey: (bot: RosterRow) =>
      bot.sourceScoped || bot.remoteSource ? `${bot.connectionId}::${bot.name}` : bot.name
  }
})
vi.mock('./i18n', () => ({ useBots: () => ({ screen: {} }) }))
vi.mock('./screen-open', () => ({ openBotScreen: vi.fn() }))

import { host } from '@hermes/plugin-sdk'

import { emitGatewayEvent } from '../../contrib/events'

import type { DisplayStatus } from './screen-connection'
import { useScreenPortalState } from './screen-portal'
import { $screenState, beginScreenStatusRequest, screenStateFor, setScreenStatus } from './screen-state'

const bot: RosterRow = { name: 'ops' }
const remoteBot: RosterRow = { name: 'ops', sourceScoped: true, connectionId: 'host-b', connectionKind: 'remote' }
const otherRemoteBot: RosterRow = { name: 'ops', sourceScoped: true, connectionId: 'host-a', connectionKind: 'remote' }

const running: DisplayStatus = {
  profile: 'ops',
  profile_key: '/home/hermes/.hermes',
  supported: true,
  installed: true,
  missing: [],
  running: true,
  pid: 42,
  display: ':20',
  socket: '/tmp/rfb.sock',
  geometry: '1440x900',
  install_command: null,
  lease: { holder: 'agent', viewer_id: null, viewer_hash: null, since: 1, reason: '', epoch: 0 }
}

const stopped: DisplayStatus = { ...running, running: false, pid: null, display: null, socket: null }

const methodNotFound = () => Object.assign(new Error('Method not found: display.status'), { code: -32601 })
const flush = () =>
  act(async () => {
    await Promise.resolve()
  })
const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

beforeEach(() => {
  $screenState.set({})
  vi.mocked(host.requestProfile).mockReset()
  vi.mocked(host.retainProfile)
    .mockReset()
    .mockResolvedValue(() => undefined)
  vi.mocked(host.onEvent).mockClear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

it('a portal status reply superseded by a newer status request does not move running/display backwards', async () => {
  let reply: (status: DisplayStatus) => void = () => undefined
  vi.mocked(host.requestProfile).mockImplementation(
    () =>
      new Promise<DisplayStatus>(resolve => {
        reply = resolve
      }) as Promise<never>
  )

  const view = renderHook(() => useScreenPortalState(bot))
  expect(host.requestProfile).toHaveBeenCalledWith('ops', 'display.status', { profile: 'ops' })

  const paneRequest = beginScreenStatusRequest(bot)

  await act(async () => {
    reply(running)
    await Promise.resolve()
  })
  act(() => setScreenStatus(bot, stopped, paneRequest))

  const status = screenStateFor($screenState.get(), bot)?.status
  expect(status?.running).toBe(false)
  expect(status?.display).toBeNull()
  view.unmount()
})

describe('status probe retries', () => {
  it('retries transient failures automatically with backoff and recovers when the backend answers', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile)
      .mockRejectedValueOnce(new Error('Hermes gateway unavailable'))
      .mockRejectedValueOnce(new Error('timeout'))
      .mockResolvedValueOnce(running)

    const view = renderHook(() => useScreenPortalState(bot))
    await flush()
    expect(view.result.current.tone).toBe('unknown')
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('unknown')

    await advance(2_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(3)
    expect(view.result.current.tone).toBe('live')
    expect(view.result.current.status?.running).toBe(true)

    await advance(60_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(3)
    view.unmount()
  })

  it('stops retrying immediately on permanent -32601 method-not-found (including after a transient failure)', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile)
      .mockRejectedValueOnce(new Error('Hermes gateway unavailable'))
      .mockRejectedValueOnce(methodNotFound())

    const view = renderHook(() => useScreenPortalState(bot))
    await flush()
    expect(view.result.current.tone).toBe('unknown')

    await advance(1_000)
    expect(view.result.current.tone).toBe('unavailable')
    expect(host.requestProfile).toHaveBeenCalledTimes(2)

    await advance(300_000)
    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'local', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it('caps transient retries for an offline agent and wakes again on gateway.ready', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile).mockRejectedValue(new Error('offline'))

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    await advance(120_000)
    const callsAtCap = vi.mocked(host.requestProfile).mock.calls.length
    expect(callsAtCap).toBeGreaterThan(1)
    expect(callsAtCap).toBeLessThanOrEqual(7)

    await advance(600_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(callsAtCap)

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-a', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(callsAtCap)

    vi.mocked(host.requestProfile).mockResolvedValueOnce(running)
    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(callsAtCap + 1)
    expect(view.result.current.tone).toBe('live')
    view.unmount()
  })

  it('cancels pending retries on unmount', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile).mockRejectedValue(new Error('offline'))

    const view = renderHook(() => useScreenPortalState(bot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    view.unmount()
    await advance(120_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(1)
  })

  it('cancels the prior bot retry when switching bots and re-probes when an alias route target changes', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile).mockImplementation(async route => {
      const target = typeof route === 'string' ? route : route.targetProfile
      const conn = typeof route === 'string' ? 'local' : route.connectionId

      if (conn === 'host-a' || target === 'moxie') {
        throw new Error('offline')
      }

      return { ...running, profile: target }
    })

    const view = renderHook(({ target }) => useScreenPortalState(target), {
      initialProps: { target: otherRemoteBot }
    })
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    view.rerender({ target: remoteBot })
    await flush()
    expect(view.result.current.tone).toBe('live')

    await advance(120_000)
    const callsForHostA = vi
      .mocked(host.requestProfile)
      .mock.calls.filter(([route]) => typeof route !== 'string' && route.connectionId === 'host-a')
    expect(callsForHostA).toHaveLength(1)

    const coldAlias: RosterRow = { name: 'moxie', sourceScoped: true, connectionId: 'host-b', connectionKind: 'remote' }
    const resolvedAlias: RosterRow = { ...coldAlias, targetProfile: 'default' }
    view.rerender({ target: coldAlias })
    await flush()
    expect(view.result.current.tone).toBe('unknown')

    view.rerender({ target: resolvedAlias })
    await flush()
    expect(view.result.current.tone).toBe('live')
    expect(host.requestProfile).toHaveBeenLastCalledWith(
      expect.objectContaining({ connectionId: 'host-b', profile: 'moxie', targetProfile: 'default' }),
      'display.status',
      { profile: 'default' }
    )
    view.unmount()
  })

  it('keeps listeners and retry backoff intact when a roster refresh passes a new object for the same bot', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile).mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(running)

    const view = renderHook(({ target }) => useScreenPortalState(target), {
      initialProps: { target: { ...remoteBot } }
    })
    await flush()
    const subscriptions = vi.mocked(host.onEvent).mock.calls.length
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    view.rerender({ target: { ...remoteBot, connectionLabel: 'Host B Refreshed' } })
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)
    expect(host.onEvent).toHaveBeenCalledTimes(subscriptions)

    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('live')
    view.unmount()
  })

  it('drops a stale in-flight retry reply and cancels pending retries once a pushed display.status event lands', async () => {
    vi.useFakeTimers()
    let resolveRetry: (status: DisplayStatus) => void = () => undefined
    vi.mocked(host.requestProfile)
      .mockRejectedValueOnce(new Error('offline'))
      .mockImplementationOnce(
        () =>
          new Promise<DisplayStatus>(resolve => {
            resolveRetry = resolve
          }) as Promise<never>
      )

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)

    act(() =>
      emitGatewayEvent({
        type: 'display.status',
        connectionId: 'host-b',
        profile: 'ops',
        payload: running
      })
    )
    expect(view.result.current.tone).toBe('live')

    await act(async () => {
      resolveRetry(stopped)
      await Promise.resolve()
    })
    expect(view.result.current.tone).toBe('live')
    expect(view.result.current.status?.running).toBe(true)
    await advance(120_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    view.unmount()

    $screenState.set({})
    vi.mocked(host.requestProfile).mockReset().mockRejectedValue(new Error('offline'))
    const view2 = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    act(() =>
      emitGatewayEvent({
        type: 'display.status',
        connectionId: 'host-b',
        profile: 'ops',
        payload: stopped
      })
    )
    expect(view2.result.current.tone).toBe('off')

    await advance(120_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(1)
    view2.unmount()
  })

  it('drops a stale -32601 retry failure after a pushed display.status settled the screen', async () => {
    vi.useFakeTimers()
    let rejectRetry: (error: Error) => void = () => undefined
    vi.mocked(host.requestProfile)
      .mockRejectedValueOnce(new Error('offline'))
      .mockImplementationOnce(
        () =>
          new Promise<DisplayStatus>((_resolve, reject) => {
            rejectRetry = reject
          }) as Promise<never>
      )

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    await advance(1_000)

    act(() =>
      emitGatewayEvent({
        type: 'display.status',
        connectionId: 'host-b',
        profile: 'ops',
        payload: running
      })
    )
    expect(view.result.current.tone).toBe('live')

    await act(async () => {
      rejectRetry(methodNotFound())
      await Promise.resolve()
    })
    expect(view.result.current.tone).toBe('live')
    await advance(120_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it('keeps retrying when a newer status request overtakes the probe and both fail', async () => {
    vi.useFakeTimers()
    let rejectProbe: (error: Error) => void = () => undefined
    vi.mocked(host.requestProfile)
      .mockImplementationOnce(
        () =>
          new Promise<DisplayStatus>((_resolve, reject) => {
            rejectProbe = reject
          }) as Promise<never>
      )
      .mockResolvedValueOnce(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    // The pane's refresh takes a newer token; its own request fails and writes nothing.
    beginScreenStatusRequest(remoteBot)

    await act(async () => {
      rejectProbe(new Error('offline'))
      await Promise.resolve()
    })
    expect(view.result.current.tone).toBe('unknown')

    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('live')
    view.unmount()
  })

  it('retries when a newer status request drops the probe answer and then fails', async () => {
    vi.useFakeTimers()
    let replyProbe: (status: DisplayStatus) => void = () => undefined
    vi.mocked(host.requestProfile)
      .mockImplementationOnce(
        () =>
          new Promise<DisplayStatus>(resolve => {
            replyProbe = resolve
          }) as Promise<never>
      )
      .mockResolvedValueOnce(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()

    beginScreenStatusRequest(remoteBot)

    await act(async () => {
      replyProbe(running)
      await Promise.resolve()
    })
    expect(view.result.current.tone).toBe('unknown')

    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('live')
    view.unmount()
  })

  it('backs off and caps retries when newer requests keep dropping the probe replies', async () => {
    vi.useFakeTimers()
    // A pane refresh overtakes every probe and never saves a status.
    vi.mocked(host.requestProfile).mockImplementation(async () => {
      beginScreenStatusRequest(remoteBot)

      return running
    })

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    await advance(120_000)
    const callsAtCap = vi.mocked(host.requestProfile).mock.calls.length
    expect(callsAtCap).toBeGreaterThan(1)
    expect(callsAtCap).toBeLessThanOrEqual(7)

    await advance(600_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(callsAtCap)
    view.unmount()
  })

  it('asks again when a newer status request overtakes a -32601 probe and writes nothing', async () => {
    vi.useFakeTimers()
    let rejectProbe: (error: Error) => void = () => undefined
    vi.mocked(host.requestProfile)
      .mockImplementationOnce(
        () =>
          new Promise<DisplayStatus>((_resolve, reject) => {
            rejectProbe = reject
          }) as Promise<never>
      )
      .mockRejectedValueOnce(methodNotFound())

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()

    beginScreenStatusRequest(remoteBot)

    await act(async () => {
      rejectProbe(methodNotFound())
      await Promise.resolve()
    })
    expect(view.result.current.tone).toBe('unknown')

    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('unavailable')
    view.unmount()
  })

  it('deduplicates probes, retry timers, and socket retentions across simultaneous mounts for the same bot', async () => {
    vi.useFakeTimers()
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockResolvedValue(release)
    vi.mocked(host.requestProfile).mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(running)

    const first = renderHook(() => useScreenPortalState(remoteBot))
    const second = renderHook(() => useScreenPortalState({ ...remoteBot }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    first.unmount()
    await advance(1_000)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(second.result.current.tone).toBe('live')
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    const third = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    second.unmount()
    expect(release).not.toHaveBeenCalled()

    third.unmount()
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('skips probing and retrying an owner_removed bot', async () => {
    vi.useFakeTimers()
    const orphan: RosterRow = { name: 'ops', remoteSource: true }
    const view = renderHook(() => useScreenPortalState(orphan))
    await flush()
    await advance(60_000)

    expect(view.result.current.tone).toBe('unknown')
    expect(host.requestProfile).not.toHaveBeenCalled()
    expect(host.retainProfile).not.toHaveBeenCalled()
    view.unmount()
  })
})

describe('secondary-connection push retention', () => {
  it('retains a live screen socket for pushed updates and releases it when the screen stops', async () => {
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockResolvedValue(release)
    vi.mocked(host.requestProfile).mockResolvedValueOnce(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(view.result.current.tone).toBe('live')
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    expect(host.retainProfile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'host-b', profile: 'ops', targetProfile: 'ops' })
    )

    act(() =>
      emitGatewayEvent({
        type: 'display.lease',
        connectionId: 'host-b',
        profile: 'ops',
        payload: {
          profile_key: running.profile_key,
          lease: { holder: 'human', viewer_id: null, viewer_hash: 'other-viewer', since: 2, reason: '', epoch: 1 }
        }
      })
    )
    expect(view.result.current.tone).toBe('other')
    expect(release).not.toHaveBeenCalled()

    act(() =>
      emitGatewayEvent({
        type: 'display.status',
        connectionId: 'host-b',
        profile: 'ops',
        payload: stopped
      })
    )
    expect(view.result.current.tone).toBe('off')
    expect(release).toHaveBeenCalledTimes(1)
    view.unmount()
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('does not retain a secondary socket when the screen is stopped, missing, unsupported, or unavailable', async () => {
    vi.mocked(host.requestProfile).mockResolvedValueOnce(stopped)
    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(view.result.current.tone).toBe('off')
    expect(host.retainProfile).not.toHaveBeenCalled()
    view.unmount()
  })

  it('releases a late retention grant if all subscribers unmounted while retainProfile was pending', async () => {
    const release = vi.fn()
    let grant!: (fn: () => void) => void
    vi.mocked(host.retainProfile).mockImplementationOnce(
      () =>
        new Promise<() => void>(resolve => {
          grant = resolve
        })
    )
    vi.mocked(host.requestProfile).mockResolvedValueOnce(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    view.unmount()
    await act(async () => {
      grant(release)
      await Promise.resolve()
    })
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('refreshes a live retained screen on gateway.ready (both post-dial catch-up and reconnect)', async () => {
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockImplementationOnce(async () => {
      emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} })

      return release
    })
    vi.mocked(host.requestProfile)
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce({
        ...running,
        lease: { holder: 'human', viewer_id: null, viewer_hash: 'other-viewer', since: 2, reason: '', epoch: 1 }
      })
      .mockResolvedValueOnce(stopped)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('other')
    expect(release).not.toHaveBeenCalled()

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-a', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(2)

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(3)
    expect(view.result.current.tone).toBe('off')
    expect(release).toHaveBeenCalledTimes(1)
    view.unmount()
  })

  it('re-acquires a failed retention lease and refreshes status when gateway.ready arrives', async () => {
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockRejectedValueOnce(new Error('route unreachable')).mockResolvedValueOnce(release)
    vi.mocked(host.requestProfile)
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce({
        ...running,
        lease: { holder: 'human', viewer_id: null, viewer_hash: 'other-viewer', since: 2, reason: '', epoch: 1 }
      })

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    expect(view.result.current.tone).toBe('live')

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(2)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('other')

    view.unmount()
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('retries a failed retention lease on its own while the screen stays live and catches up on status', async () => {
    vi.useFakeTimers()
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockRejectedValueOnce(new Error('route unreachable')).mockResolvedValueOnce(release)
    vi.mocked(host.requestProfile)
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce({
        ...running,
        lease: { holder: 'human', viewer_id: null, viewer_hash: 'other-viewer', since: 2, reason: '', epoch: 1 }
      })

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    expect(view.result.current.tone).toBe('live')

    await advance(1_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(2)
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    expect(view.result.current.tone).toBe('other')

    await advance(120_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(2)
    view.unmount()
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('caps retention retries for a refused lease and stops them once the screen stops or unmounts', async () => {
    vi.useFakeTimers()
    vi.mocked(host.retainProfile).mockRejectedValue(new Error('route unreachable'))
    vi.mocked(host.requestProfile).mockResolvedValue(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    await advance(120_000)
    const callsAtCap = vi.mocked(host.retainProfile).mock.calls.length
    expect(callsAtCap).toBeGreaterThan(1)
    expect(callsAtCap).toBeLessThanOrEqual(7)
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    await advance(600_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(callsAtCap)

    // A stop and restart gives the new run its own retry budget.
    act(() => emitGatewayEvent({ type: 'display.status', connectionId: 'host-b', profile: 'ops', payload: stopped }))
    act(() =>
      emitGatewayEvent({ type: 'display.status', connectionId: 'host-b', profile: 'ops', payload: { ...running } })
    )
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(callsAtCap + 1)
    await advance(1_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(callsAtCap + 2)
    view.unmount()

    $screenState.set({})
    vi.mocked(host.retainProfile).mockClear()
    const stoppedView = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    act(() => emitGatewayEvent({ type: 'display.status', connectionId: 'host-b', profile: 'ops', payload: stopped }))
    await advance(120_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    stoppedView.unmount()

    $screenState.set({})
    vi.mocked(host.retainProfile).mockClear()
    const unmounted = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    unmounted.unmount()
    await advance(120_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
  })

  it('retains a screen already cached as running when its first subscriber mounts', async () => {
    const release = vi.fn()
    vi.mocked(host.retainProfile).mockResolvedValue(release)
    vi.mocked(host.requestProfile).mockResolvedValue(running)
    setScreenStatus(remoteBot, running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)
    expect(host.requestProfile).not.toHaveBeenCalled()
    view.unmount()
    expect(release).toHaveBeenCalledTimes(1)
  })

  it('leaves a refused lease to its own retry while the screen keeps running', async () => {
    vi.useFakeTimers()
    vi.mocked(host.retainProfile).mockRejectedValue(new Error('route unreachable'))
    vi.mocked(host.requestProfile).mockResolvedValue(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    act(() => setScreenStatus(otherRemoteBot, stopped))
    act(() => setScreenStatus(remoteBot, { ...running, pid: 43 }))
    act(() =>
      emitGatewayEvent({
        type: 'display.lease',
        connectionId: 'host-b',
        profile: 'ops',
        payload: {
          profile_key: running.profile_key,
          lease: { holder: 'human', viewer_id: null, viewer_hash: 'other-viewer', since: 2, reason: '', epoch: 1 }
        }
      })
    )
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    await advance(1_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it('keeps one retention retry pending when gateway.ready re-attempts the lease meanwhile', async () => {
    vi.useFakeTimers()
    vi.mocked(host.retainProfile).mockRejectedValue(new Error('route unreachable'))
    vi.mocked(host.requestProfile).mockResolvedValue(running)

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(1)

    await advance(500)
    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.retainProfile).toHaveBeenCalledTimes(2)

    await advance(2_000)
    expect(host.retainProfile).toHaveBeenCalledTimes(3)
    view.unmount()
  })

  it('rate-limits rapid gateway.ready wakes so failing bots cannot ping-pong redials', async () => {
    vi.useFakeTimers()
    vi.mocked(host.requestProfile).mockRejectedValue(new Error('offline'))

    const view = renderHook(() => useScreenPortalState(remoteBot))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(1)

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(2)

    act(() => emitGatewayEvent({ type: 'gateway.ready', connectionId: 'host-b', profile: 'ops', payload: {} }))
    await flush()
    expect(host.requestProfile).toHaveBeenCalledTimes(2)
    view.unmount()
  })
})
