// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ProfileScope } from '@/hermes'

const runGatewayRestart = vi.fn(async (..._args: unknown[]) => true)

vi.mock('@/store/system-actions', () => ({ runGatewayRestart: (...args: unknown[]) => runGatewayRestart(...args) }))

import { usePendingRestart } from './use-pending-restart'

afterEach(() => {
  vi.clearAllMocks()
})

const notApplied = { live: { applied: false, detail: 'probe', state: 'unavailable' }, ok: true, platform: 'telegram' }

// An agent page can reach the same (machine, profile) with or without an explicit connection: the
// Messaging tab's first pick carries none, a return through the machine roster pins `local`.
describe('usePendingRestart owners', () => {
  it('finds the same warning whichever way the same agent is reached', () => {
    const { rerender, result } = renderHook(
      ({ scope }: { scope: ProfileScope }) => usePendingRestart(scope, () => {}),
      {
        initialProps: { scope: { connectionId: undefined, profile: 'default' } as ProfileScope }
      }
    )

    act(() => result.current.settleAfterUpdate('telegram', notApplied))
    expect(result.current.shown).toBe(true)

    rerender({ scope: { connectionId: null, profile: 'worker' } })
    expect(result.current.shown).toBe(false)

    rerender({ scope: { connectionId: 'local', profile: 'default' } })
    expect(result.current.shown).toBe(true)

    rerender({ scope: 'default' })
    expect(result.current.shown).toBe(true)
  })

  it('keeps another machine’s same-named profile apart', () => {
    const { rerender, result } = renderHook(
      ({ scope }: { scope: ProfileScope }) => usePendingRestart(scope, () => {}),
      {
        initialProps: { scope: { connectionId: 'local', profile: 'default' } as ProfileScope }
      }
    )

    act(() => result.current.setNeeded(true))
    rerender({ scope: { connectionId: 'homelab', profile: 'default' } })
    expect(result.current.shown).toBe(false)
  })
})
