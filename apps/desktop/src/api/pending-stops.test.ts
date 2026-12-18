import { GatewayTransportError } from '@hermes/shared'
import { describe, expect, test } from 'vitest'

import { type BoundPendingStop, isTransientStopFailure, PendingStopBuffer } from './pending-stops'

const dropped = new GatewayTransportError('no_reply', 'no reply')

function stop(sessionId: string, profile: string, generation: number): BoundPendingStop {
  const params = { session_id: sessionId, execution_generation: generation }

  return { sessionId, profile, executionGeneration: generation, params, requestedProfile: profile }
}

// A Stop sent and failed on transport: what HermesGateway.request does for a bound Stop.
function failed(buffer: PendingStopBuffer, bound: BoundPendingStop): BoundPendingStop {
  buffer.begin(bound)
  buffer.remember(bound)

  return bound
}

// The same bound Stop sent again and settled with `error` (none: accepted).
function resent(buffer: PendingStopBuffer, bound: BoundPendingStop, error: unknown): void {
  buffer.begin(bound)

  if (isTransientStopFailure(error)) {
    buffer.remember(bound)
  }
}

describe('PendingStopBuffer: a Stop bound to the run it was clicked on', () => {
  test('claims a buffered Stop only when reconnected to the exact same running generation and profile', () => {
    const buffer = new PendingStopBuffer()
    const bound = failed(buffer, stop('sess-1', 'alpha', 7))

    // Different profile with same session ID and generation must never claim alpha's Stop.
    expect(buffer.claimForSnapshot('sess-1', 'beta', { execution_generation: 7, running: true })).toBeNull()
    expect(buffer.has('sess-1', 'alpha')).toBe(true)

    const claimed = buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })
    expect(claimed).toBe(bound)
    expect(buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })).toBeNull()

    // Another transient drop keeps the Stop buffered for the next reconnect.
    buffer.finishDelivery(claimed!, dropped)
    expect(buffer.has('sess-1', 'alpha')).toBe(true)
    const reclaimed = buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })
    expect(reclaimed).toBe(bound)

    buffer.finishDelivery(reclaimed!)
    expect(buffer.has('sess-1', 'alpha')).toBe(false)
  })

  test('discards a buffered Stop when reconnect shows a newer generation or non-running session', () => {
    const buffer = new PendingStopBuffer()
    failed(buffer, stop('sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 4, running: true })).toBeNull()
    expect(buffer.has('sess-1', 'default')).toBe(false)

    failed(buffer, stop('sess-2', 'default', 5))
    expect(buffer.claimForSnapshot('sess-2', 'default', { execution_generation: 5, running: false })).toBeNull()
    expect(buffer.has('sess-2', 'default')).toBe(false)
  })

  test('a Stop bound before clear() stays unbuffered when its failure arrives afterwards', () => {
    const buffer = new PendingStopBuffer()
    const bound = stop('sess-1', 'default', 3)

    buffer.begin(bound)
    buffer.clear()
    // A transport retry of the same params re-enters begin() with the Stop captured before close().
    buffer.begin(bound)
    buffer.remember(bound)

    expect(buffer.has('sess-1', 'default')).toBe(false)
  })

  test("an older Stop's late failure does not replace the newer Stop buffered for the session", () => {
    const buffer = new PendingStopBuffer()
    const older = stop('sess-1', 'default', 3)
    const newer = stop('sess-1', 'default', 4)

    buffer.begin(older)
    failed(buffer, newer)
    buffer.remember(older)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 4, running: true })).toBe(newer)
  })

  test.each<{ outcome: string; error: unknown }>([
    { outcome: 'accepted', error: undefined },
    { outcome: 'refused', error: { data: { reason: 'stale_generation' } } },
    { outcome: 'dropped', error: dropped }
  ])("an older Stop's delayed transport retry, $outcome, keeps the newer Stop buffered", ({ error }) => {
    const buffer = new PendingStopBuffer()
    const older = failed(buffer, stop('sess-1', 'default', 3))
    const newer = stop('sess-1', 'default', 3)
    newer.params = { ...newer.params, hold_queue: true }
    failed(buffer, newer)

    // The app's transport retry re-sends the older click's params, which re-enter with its captured Stop.
    resent(buffer, older, error)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(newer)
    expect(newer.params.hold_queue).toBe(true)
  })

  test('a transport retry of the newest Stop withdraws its own buffered resend until it fails again', () => {
    const buffer = new PendingStopBuffer()
    failed(buffer, stop('sess-1', 'default', 3))
    const newer = failed(buffer, stop('sess-1', 'default', 3))

    buffer.begin(newer)
    expect(buffer.has('sess-1', 'default')).toBe(false)

    buffer.remember(newer)
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(newer)
  })

  test("a superseded resend settling late does not release the newer Stop's claim", () => {
    const buffer = new PendingStopBuffer()
    const first = failed(buffer, stop('sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(first)

    const retry = failed(buffer, stop('sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(retry)
    buffer.finishDelivery(first, dropped)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBeNull()
  })

  test.each([
    { outcome: 'accepted', error: undefined },
    { outcome: 'refused', error: { data: { reason: 'stale_generation' } } }
  ])('a superseded resend $outcome late keeps the newer Stop for the same run buffered', ({ error }) => {
    const buffer = new PendingStopBuffer()
    const first = failed(buffer, stop('sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(first)

    const retry = stop('sess-1', 'default', 3)
    retry.params = { ...retry.params, hold_queue: true }
    failed(buffer, retry)
    buffer.finishDelivery(first, error)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(retry)
    expect(retry.params.hold_queue).toBe(true)
  })

  test("a Stop that could not bind supersedes only its own owner's buffered Stop, not the same ID under another profile", () => {
    const buffer = new PendingStopBuffer()
    failed(buffer, stop('sess-1', 'work', 3))
    failed(buffer, stop('sess-1', 'alpha', 3))
    failed(buffer, stop('sess-2', 'work', 3))

    buffer.forgetSession('sess-1', 'work')

    expect(buffer.has('sess-1', 'work')).toBe(false)
    expect(buffer.has('sess-1', 'alpha')).toBe(true)
    expect(buffer.has('sess-2', 'work')).toBe(true)
  })

  test('resuming the queue a Stop held keeps the Stop buffered but drops its hold from the resend', () => {
    const buffer = new PendingStopBuffer()
    const bound = stop('sess-1', 'default', 3)
    bound.params = { ...bound.params, hold_queue: true }
    buffer.trackHold(bound)
    failed(buffer, bound)

    buffer.releaseHold('sess-1', undefined)

    const claimed = buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })
    expect(buffer.paramsForSend(claimed!)).toEqual({ session_id: 'sess-1', execution_generation: 3 })
  })

  test('resuming the queue releases every held Stop clicked before it, sent or not, and none clicked after', () => {
    const buffer = new PendingStopBuffer()
    const held = () => {
      const bound = stop('sess-1', 'default', 3)
      bound.params = { ...bound.params, hold_queue: true }
      buffer.trackHold(bound)

      return bound
    }

    // `older` was displaced by `newer`; `routing` is still awaiting its route, so it was never sent.
    const older = failed(buffer, held())
    const newer = failed(buffer, held())
    const routing = held()

    buffer.releaseHold('sess-1', undefined)
    const fresh = held()

    for (const before of [older, newer, routing]) {
      expect(buffer.paramsForSend(before)).not.toHaveProperty('hold_queue')
    }

    expect(buffer.paramsForSend(fresh).hold_queue).toBe(true)
  })

  test("resuming one profile's queue keeps the hold of the same session's Stop in another profile", () => {
    const buffer = new PendingStopBuffer()
    const held = (profile: string) => {
      const bound = stop('sess-1', profile, 3)
      bound.params = { ...bound.params, hold_queue: true }
      buffer.trackHold(bound)

      return failed(buffer, bound)
    }

    const alpha = held('alpha')
    const beta = held('beta')

    buffer.releaseHold('sess-1', 'beta')

    expect(buffer.paramsForSend(alpha).hold_queue).toBe(true)
    expect(buffer.paramsForSend(beta)).not.toHaveProperty('hold_queue')
  })

  test('classifies transport errors and runtime_draining as transient, and other refusals as terminal', () => {
    expect(isTransientStopFailure(new GatewayTransportError('no_reply', 'no reply'))).toBe(true)
    expect(isTransientStopFailure(new GatewayTransportError('connection_changed', 'reconnecting'))).toBe(true)
    expect(isTransientStopFailure({ data: { reason: 'runtime_draining' } })).toBe(true)
    expect(isTransientStopFailure({ data: { reason: 'stale_generation' } })).toBe(false)
    expect(isTransientStopFailure({ data: { reason: 'not_found' } })).toBe(false)
    expect(isTransientStopFailure(new Error('generic'))).toBe(false)
  })
})
