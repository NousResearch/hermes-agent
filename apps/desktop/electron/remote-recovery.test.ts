import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  REMOTE_RECOVERY_FIRST_DELAY_MS,
  REMOTE_RECOVERY_HEALTH_PATH,
  REMOTE_RECOVERY_MAX_DELAY_MS,
  REMOTE_RECOVERY_PROBE_TIMEOUT_MS,
  remoteRecoveryDelayMs,
  RemoteRecoveryProbe
} from './remote-recovery'

afterEach(() => {
  vi.useRealTimers()
})

interface FakePeer {
  baseUrl: string
  mode: string
}

function peer(baseUrl = 'http://127.0.0.1:9'): FakePeer {
  return { baseUrl, mode: 'remote' }
}

/** A probe stub that records when each request ran and what the peer answered at that point. */
function recorder(answers: (attempt: number) => 'ok' | 'down') {
  const calls: Array<{ at: number; path: string; timeoutMs: number }> = []

  return {
    calls,
    probe: async (_connection: FakePeer, path: string, options: { timeoutMs: number }) => {
      const at = Date.now()
      calls.push({ at, path, timeoutMs: options.timeoutMs })

      if (answers(calls.length) === 'down') {
        throw new Error('502')
      }

      return { ok: true }
    }
  }
}

describe('remoteRecoveryDelayMs', () => {
  it('holds the first cadence, then doubles to the ceiling', () => {
    expect([1, 2, 3].map(remoteRecoveryDelayMs)).toEqual([2_000, 2_000, 2_000])
    expect([4, 5, 6, 7, 8, 99].map(remoteRecoveryDelayMs)).toEqual([4_000, 8_000, 15_000, 15_000, 15_000, 15_000])
  })

  it('never exceeds the ceiling whatever it is handed', () => {
    for (const failures of [0, 1, 12, 1_000, -1]) {
      expect(remoteRecoveryDelayMs(failures)).toBeLessThanOrEqual(REMOTE_RECOVERY_MAX_DELAY_MS)
    }
  })
})

describe('RemoteRecoveryProbe', () => {
  it('redials once, about two seconds after the peer answers /api/health again', async () => {
    vi.useFakeTimers()

    // First probe at 2 s still sees the restarting peer (502); the second, at 4 s, sees 200.
    const peerProbe = recorder(attempt => (attempt === 1 ? 'down' : 'ok'))
    const recovered = vi.fn()
    const watch = new RemoteRecoveryProbe<FakePeer>({ probe: peerProbe.probe, recovered })

    watch.noteFailure('primary', peer())
    expect(watch.activeKeys()).toEqual(['primary'])

    await vi.advanceTimersByTimeAsync(REMOTE_RECOVERY_FIRST_DELAY_MS + 2_000)

    expect(peerProbe.calls.map(call => call.path)).toEqual([REMOTE_RECOVERY_HEALTH_PATH, REMOTE_RECOVERY_HEALTH_PATH])
    expect(peerProbe.calls.map(call => call.timeoutMs)).toEqual([REMOTE_RECOVERY_PROBE_TIMEOUT_MS, REMOTE_RECOVERY_PROBE_TIMEOUT_MS])
    expect(recovered).toHaveBeenCalledTimes(1)

    // One recovery per watch: no repeat nudge once the peer keeps answering.
    await vi.advanceTimersByTimeAsync(REMOTE_RECOVERY_MAX_DELAY_MS * 4)
    expect(recovered).toHaveBeenCalledTimes(1)
    expect(watch.activeKeys()).toEqual([])
  })

  it('backs off on a persistent 502 and never redials', async () => {
    vi.useFakeTimers()

    const peerProbe = recorder(() => 'down')
    const recovered = vi.fn()
    const watch = new RemoteRecoveryProbe<FakePeer>({ probe: peerProbe.probe, recovered })

    watch.noteFailure('primary', peer())
    await vi.advanceTimersByTimeAsync(60_000)

    const gaps = peerProbe.calls.slice(1).map((call, index) => call.at - peerProbe.calls[index].at)

    expect(recovered).not.toHaveBeenCalled()
    expect(gaps.slice(0, 3)).toEqual([2_000, 2_000, 2_000])
    expect(Math.max(...gaps)).toBe(REMOTE_RECOVERY_MAX_DELAY_MS)
    // 60 s at an escalating cadence that bottoms out at 15 s: a handful of requests, not a storm.
    expect(peerProbe.calls.length).toBeLessThan(10)
  })

  it('probes nothing for a connection that has not failed', async () => {
    vi.useFakeTimers()

    const peerProbe = recorder(() => 'ok')
    const watch = new RemoteRecoveryProbe<FakePeer>({ probe: peerProbe.probe, recovered: () => undefined })

    watch.noteSuccess('primary')
    await vi.advanceTimersByTimeAsync(60_000)

    expect(peerProbe.calls).toEqual([])
    expect(watch.activeKeys()).toEqual([])
  })

  it('drops the timer when the connection is parked or removed, and a late answer cannot redial', async () => {
    vi.useFakeTimers()

    let release: (() => void) | null = null
    const recovered = vi.fn()
    const probe = vi.fn(
      () =>
        new Promise<unknown>((_resolve, reject) => {
          release = () => reject(new Error('502'))
        })
    )
    const watch = new RemoteRecoveryProbe<FakePeer>({ probe, recovered })

    watch.noteFailure('work', peer())
    await vi.advanceTimersByTimeAsync(REMOTE_RECOVERY_FIRST_DELAY_MS)
    expect(probe).toHaveBeenCalledTimes(1)

    // Parked (or removed, or the app is quitting) while the request is still in flight.
    watch.stopAll()
    expect(watch.activeKeys()).toEqual([])
    expect(vi.getTimerCount()).toBe(0)

    release!()
    await vi.advanceTimersByTimeAsync(REMOTE_RECOVERY_MAX_DELAY_MS * 4)

    expect(probe).toHaveBeenCalledTimes(1)
    expect(recovered).not.toHaveBeenCalled()
  })

  it('keeps one watch per connection and stops only the one that recovered', async () => {
    vi.useFakeTimers()

    const peerProbe = recorder(() => 'down')
    const recovered = vi.fn()
    const watch = new RemoteRecoveryProbe<FakePeer>({ probe: peerProbe.probe, recovered })

    watch.noteFailure('a', peer('http://127.0.0.1:1'))
    watch.noteFailure('b', peer('http://127.0.0.1:2'))
    watch.noteFailure('a', peer('http://127.0.0.1:1'))

    expect(watch.activeKeys()).toEqual(['a', 'b'])

    watch.stop('a')
    expect(watch.activeKeys()).toEqual(['b'])
  })
})
