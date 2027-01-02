// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $currentUsage, setCurrentUsage } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'

import { publishWarmSessionRuntime } from './session-usage'
import { applyRuntimeInfo } from './utils'

// The statusbar's cache-hit / t/s readouts belong to the session on screen: switching away from a
// session must never leave its numbers painted over the one switched to.
const previous = { avg_tps: 42, cache_hit_pct: 87, calls: 2, compressions: 4, input: 10, output: 5, total: 15 }

const readouts = () => {
  const { avg_tps, cache_hit_pct, compressions } = $currentUsage.get()

  return { avg_tps, cache_hit_pct, compressions }
}

describe('statusbar usage follows the session switched to', () => {
  afterEach(() => {
    setCurrentUsage({ calls: 0, input: 0, output: 0, total: 0 })
    $sessionStates.set({})
  })

  it('paints a warm session its own last reading, and none of the previous one when it has none', () => {
    const own = { avg_tps: 12, cache_hit_pct: 55, calls: 3, input: 30, output: 9, total: 39 }

    setCurrentUsage(previous)
    publishWarmSessionRuntime({ branch: '', runtimeStartedAt: null, usage: own } as unknown as ClientSessionState)
    expect($currentUsage.get()).toEqual(own)

    setCurrentUsage(previous)
    publishWarmSessionRuntime({ branch: '', runtimeStartedAt: null, usage: null } as unknown as ClientSessionState)
    expect(readouts()).toEqual({})

    // Agentless reopen (no reading since a gateway restart): the resolved row's totals, never zeros, and
    // whichever list the row came from (a cron or messaging row is not in Recents).
    publishWarmSessionRuntime({ branch: '', runtimeStartedAt: null, usage: null } as unknown as ClientSessionState, {
      input_tokens: 700,
      output_tokens: 80
    })
    expect($currentUsage.get()).toEqual({ calls: 0, input: 700, output: 80, total: 780 })
  })

  // A session with no agent bound answers `usage` from its stored row (counts only, no API-call count). It
  // overlays the session's own reading (context, rates) instead of replacing it; a full snapshot, even an
  // all-zero one, stays authoritative, and another session's reading is never merged in.
  it.each([
    [{ compressions: 2, input: 700, output: 80, total: 780 }, true],
    [{ compressions: 3, input: 0, output: 0, total: 0 }, true],
    [{ calls: 0, compressions: 0, input: 0, output: 0, total: 0 }, false],
    [{ calls: 4, compressions: 1, input: 9, output: 1, total: 10 }, false]
  ] as const)('applies lazy row usage %o as an overlay: %s', (usage, overlay) => {
    const sid = 'lazy-sid'
    const own = {
      avg_tps: 12,
      cache_hit_pct: 55,
      calls: 3,
      compressions: 1,
      context_used: 40_000,
      input: 30,
      output: 9,
      total: 39
    }

    $sessionStates.set({
      [sid]: { ...createClientSessionState(), usage: own } as ClientSessionState,
      other: {
        ...createClientSessionState(),
        usage: { ...previous, context_used: 99 }
      } as ClientSessionState
    })
    setCurrentUsage(previous)
    applyRuntimeInfo({ lazy: true, usage }, { sessionId: sid })

    const expected = overlay ? { ...own, ...usage } : { ...usage, calls: usage.calls ?? 0 }

    expect($currentUsage.get()).toEqual(expected)
  })

  it('clears the previous readouts when the resume snapshot omits them', () => {
    setCurrentUsage(previous)
    applyRuntimeInfo({ usage: { calls: 0, input: 0, output: 0, total: 0 } })
    expect(readouts()).toEqual({})
  })
})
