// @vitest-environment jsdom
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { SessionCatchUpNotice } from '@/app/chat/session-catch-up-notice'
import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { createClientSessionState } from '@/lib/chat-runtime'

import { gatewayState } from './gateway-registry-state'
import { $sessionCatchUps, LIVE_TURN_PROGRESS_PROBE_MS, probeQuietLiveTurns } from './session-catch-up'
import { $sessionStates } from './session-states'

const catchUp = (state: 'behind' | 'current', lastConfirmedAt?: number): GatewayEvent =>
  ({
    payload: { last_confirmed_at: lastConfirmedAt, state },
    session_id: 'runtime-a',
    type: 'session.catch_up'
  }) as unknown as GatewayEvent

describe('session catch-up', () => {
  beforeEach(() => {
    $sessionCatchUps.set(new Map())
    $sessionStates.set({})
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    gatewayState().primaryGateway = null
    $sessionStates.set({})
  })

  it('shows Catching up with the last confirmed time only while a gap is sustained, then clears', async () => {
    vi.useFakeTimers()

    const confirmed = new Date(2026, 11, 14, 15, 41, 7).getTime()
    const stream = renderMessageStream('runtime-other', {
      states: new Map([['runtime-a', createClientSessionState('stored-a')]])
    })

    render(<SessionCatchUpNotice sessionId="runtime-a" />)
    render(<SessionCatchUpNotice sessionId="runtime-b" />)

    act(() => stream.handleEvent(catchUp('behind', confirmed)))
    // A gap filled in a moment never paints.
    expect(screen.queryByRole('status')).toBeNull()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_600)
    })

    const notices = screen.getAllByRole('status')

    expect(notices).toHaveLength(1)
    expect(notices[0]!.textContent).toContain('Catching up · last confirmed')
    expect(notices[0]!.textContent).toContain('41:07')

    act(() => stream.handleEvent(catchUp('current')))

    expect(screen.queryByRole('status')).toBeNull()
  })

  it('asks the owner once per quiet stretch of a live turn and leaves settled or fresh sessions alone', () => {
    const now = 1_000_000
    const catchUpSession = vi.fn(async () => 'current' as const)
    const progress: Record<string, { confirmedAt: number; seq: number }> = {
      'runtime-fresh': { confirmedAt: now - 1_000, seq: 9 },
      'runtime-idle': { confirmedAt: now - 60_000, seq: 4 },
      'runtime-quiet': { confirmedAt: now - LIVE_TURN_PROGRESS_PROBE_MS, seq: 7 }
    }

    gatewayState().primaryGateway = {
      catchUpSession,
      connectionState: 'open',
      sessionProgress: (sid: string) => progress[sid]
    } as never

    $sessionStates.set({
      'runtime-fresh': { ...createClientSessionState('stored-fresh'), busy: true },
      'runtime-idle': createClientSessionState('stored-idle'),
      'runtime-quiet': { ...createClientSessionState('stored-quiet'), busy: true }
    })

    probeQuietLiveTurns(now)
    probeQuietLiveTurns(now + 3_000)

    expect(catchUpSession.mock.calls).toEqual([['runtime-quiet']])

    // New frames moved the cursor; a later quiet stretch is asked about again (and the once-fresh
    // turn has now been quiet long enough too).
    progress['runtime-quiet'] = { confirmedAt: now, seq: 8 }
    probeQuietLiveTurns(now + LIVE_TURN_PROGRESS_PROBE_MS)

    expect(catchUpSession.mock.calls).toEqual([['runtime-quiet'], ['runtime-fresh'], ['runtime-quiet']])
  })

  it('keeps asking about a turn that stays quiet at one cursor, waiting longer each time', () => {
    const now = 2_000_000
    const catchUpSession = vi.fn(async () => 'current' as const)

    gatewayState().primaryGateway = {
      catchUpSession,
      connectionState: 'open',
      sessionProgress: () => ({ confirmedAt: now - LIVE_TURN_PROGRESS_PROBE_MS, seq: 5 })
    } as never

    $sessionStates.set({ 'runtime-long': { ...createClientSessionState('stored-long'), busy: true } })

    // A final frame lost after an answer of "nothing newer" leaves the same cursor: ask again.
    const asks = [0, 11_000, 12_000, 35_000, 36_000, 83_000, 84_000, 143_000, 144_000].filter(offset => {
      const before = catchUpSession.mock.calls.length

      probeQuietLiveTurns(now + offset)

      return catchUpSession.mock.calls.length > before
    })

    expect(asks).toEqual([0, 12_000, 36_000, 84_000, 144_000])
  })
})
