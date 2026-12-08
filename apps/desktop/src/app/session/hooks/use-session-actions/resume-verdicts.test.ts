import { describe, expect, it } from 'vitest'

import { busyChangedDuringResume } from './resume-verdicts'

describe('busyChangedDuringResume (#70449 / #159809)', () => {
  it('distinguishes a new turn started mid-RPC from a stale pre-disconnect busy state', () => {
    // Stale pre-disconnect busy: baseline was already busy with the same turnStartedAt/turnLive.
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000 },
        { busy: true, turnLive: true, turnStartedAt: 10_000 }
      )
    ).toBe(false)

    // New turn started while RPC was in flight (baseline idle -> latest busy).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 20_000 },
        { busy: false, turnLive: false, turnStartedAt: null }
      )
    ).toBe(true)

    // New turn started while RPC was in flight (turnStartedAt advanced).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 20_000 },
        { busy: true, turnLive: true, turnStartedAt: 10_000 }
      )
    ).toBe(true)

    // Turn transitioned from pre-live to live while RPC was in flight.
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000 },
        { busy: true, turnLive: false, turnStartedAt: 10_000 }
      )
    ).toBe(true)

    // New turn started mid-RPC on top of a stale-busy state (same turnStartedAt, new streamTurnId/streamId).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000, streamTurnId: 'turn-new', streamId: 's-new' },
        { busy: true, turnLive: true, turnStartedAt: 10_000, streamTurnId: 'turn-old', streamId: 's-old' }
      )
    ).toBe(true)
  })
})
