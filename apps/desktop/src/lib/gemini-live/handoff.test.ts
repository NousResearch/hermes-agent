import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GeminiHandoff, HANDOFF_BACKOFF_MS, type HandoffHost } from './handoff'
import { SocketSetupError } from './socket'

const fail = (kind: 'expired-handle' | 'refused' | 'retryable') => new SocketSetupError(kind, 'x')

function harness(opts: { handle?: boolean; resumed?: () => Promise<void>; fresh?: () => Promise<void> }) {
  let handle = opts.handle ?? true

  const host = {
    dropHandle: vi.fn(() => {
      handle = false
    }),
    exhausted: vi.fn(),
    hasHandle: () => handle,
    openFresh: vi.fn(opts.fresh ?? (() => Promise.resolve())),
    openResumed: vi.fn(opts.resumed ?? (() => Promise.resolve())),
    refused: vi.fn()
  } satisfies HandoffHost

  const handoff = new GeminiHandoff(host, {
    clearTimer: id => globalThis.clearTimeout(id),
    setTimer: (fn, ms) => globalThis.setTimeout(fn, ms)
  })

  return { handoff, host }
}

const settle = () => vi.advanceTimersByTimeAsync(0)

describe('GeminiHandoff', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('retries a resumed attempt on the 1s/2s/4s backoff, then reports exhausted', async () => {
    const { handoff, host } = harness({ resumed: () => Promise.reject(fail('retryable')) })

    handoff.begin()
    await settle()
    expect(host.openResumed).toHaveBeenCalledTimes(1)

    for (const [i, ms] of HANDOFF_BACKOFF_MS.entries()) {
      await vi.advanceTimersByTimeAsync(ms - 1)
      expect(host.openResumed).toHaveBeenCalledTimes(i + 1)
      await vi.advanceTimersByTimeAsync(1)
      expect(host.openResumed).toHaveBeenCalledTimes(i + 2)
    }

    expect(host.exhausted).toHaveBeenCalledTimes(1)
    expect(host.openFresh).not.toHaveBeenCalled()
    expect(handoff.running).toBe(false)
  })

  it('does not retry a non-expired refusal', async () => {
    const { handoff, host } = harness({ resumed: () => Promise.reject(fail('refused')) })

    handoff.begin()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.openResumed).toHaveBeenCalledTimes(1)
    expect(host.refused).toHaveBeenCalledWith(false)
    expect(host.openFresh).not.toHaveBeenCalled()
  })

  it('after an expired handle opens exactly one fresh attempt', async () => {
    const { handoff, host } = harness({ resumed: () => Promise.reject(fail('expired-handle')) })

    handoff.begin()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.dropHandle).toHaveBeenCalledTimes(1)
    expect(host.openFresh).toHaveBeenCalledTimes(1)
    expect(host.refused).not.toHaveBeenCalled()
    expect(handoff.running).toBe(false)
  })

  it.each(['refused', 'retryable'] as const)('treats a %s fresh failure after expiry as terminal', async kind => {
    const { handoff, host } = harness({
      fresh: () => Promise.reject(fail(kind)),
      resumed: () => Promise.reject(fail('expired-handle'))
    })

    handoff.begin()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.openFresh).toHaveBeenCalledTimes(1)
    expect(host.openResumed).toHaveBeenCalledTimes(1)
    expect(host.refused).toHaveBeenCalledExactlyOnceWith(true)
    expect(host.exhausted).not.toHaveBeenCalled()
  })

  it('treats a non-setup fresh failure (mint error) after expiry as terminal too', async () => {
    const { handoff, host } = harness({
      fresh: () => Promise.reject(new Error('mint failed')),
      resumed: () => Promise.reject(fail('expired-handle'))
    })

    handoff.begin()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.openFresh).toHaveBeenCalledTimes(1)
    expect(host.refused).toHaveBeenCalledWith(true)
  })

  it('cancel stops a pending backoff timer', async () => {
    const { handoff, host } = harness({ resumed: () => Promise.reject(fail('retryable')) })

    handoff.begin()
    await settle()
    handoff.cancel()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.openResumed).toHaveBeenCalledTimes(1)
    expect(host.exhausted).not.toHaveBeenCalled()
    expect(handoff.running).toBe(false)
  })

  it('ignores a late settlement of a cancelled in-flight attempt', async () => {
    let reject: (error: unknown) => void = () => undefined

    const { handoff, host } = harness({
      resumed: () => new Promise<void>((_, r) => (reject = r))
    })

    handoff.begin()
    await settle()
    handoff.cancel()
    reject(fail('expired-handle'))
    await vi.advanceTimersByTimeAsync(10_000)

    expect(host.dropHandle).not.toHaveBeenCalled()
    expect(host.openFresh).not.toHaveBeenCalled()
    expect(host.refused).not.toHaveBeenCalled()
  })

  it('a cancelled run cannot clobber a newer run', async () => {
    let rejectFirst: (error: unknown) => void = () => undefined
    let calls = 0

    const { handoff, host } = harness({
      resumed: () => (++calls === 1 ? new Promise<void>((_, r) => (rejectFirst = r)) : Promise.resolve())
    })

    handoff.begin()
    await settle()
    handoff.cancel()
    handoff.begin()
    await settle()
    rejectFirst(fail('refused'))
    await settle()

    expect(host.refused).not.toHaveBeenCalled()
    expect(handoff.running).toBe(false)
  })
})
