// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope, freezeCapabilityScope } from './client'
import { approvePendingMemoryWrite, discardPendingMemoryWrite, getPendingMemoryWrites } from './system'

describe('pending memory REST owner routing', () => {
  afterEach(() => {
    $apiRequestScope.set({ connectionId: null, profile: null })
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('keeps an untagged frozen scope untagged after switching to a remote registry connection', async () => {
    const calls: Array<Record<string, unknown>> = []
    ;(window as unknown as { hermesDesktop: { api: ReturnType<typeof vi.fn> } }).hermesDesktop = {
      api: vi.fn(async (req: Record<string, unknown>) => {
        calls.push(req)

        return {
          ok: true,
          applied: 1,
          discarded: 1,
          failed: [],
          warnings: [],
          remaining: 0,
          items: [],
          write_approval: false
        }
      })
    }

    $apiRequestScope.set({ connectionId: null, profile: 'alpha' })
    const frozen = freezeCapabilityScope(undefined)
    await getPendingMemoryWrites(frozen)

    // User switches to a remote registry agent while the dialog stays open.
    $apiRequestScope.set({ connectionId: 'remote-1', profile: 'beta' })
    await discardPendingMemoryWrite('2d143d90', frozen)
    await approvePendingMemoryWrite('all', frozen, ['2d143d90'])

    expect(calls).toHaveLength(3)
    for (const req of calls) {
      expect(req.profile).toBe('alpha')
      expect(req.connectionId).toBeUndefined()
    }
  })

  it('preserves explicit local and remote connection pins across ambient switches', async () => {
    const calls: Array<Record<string, unknown>> = []
    ;(window as unknown as { hermesDesktop: { api: ReturnType<typeof vi.fn> } }).hermesDesktop = {
      api: vi.fn(async (req: Record<string, unknown>) => {
        calls.push(req)

        return {
          ok: true,
          applied: 1,
          discarded: 1,
          failed: [],
          warnings: [],
          remaining: 0,
          items: [],
          write_approval: false
        }
      })
    }

    const localPin = freezeCapabilityScope({ connectionId: 'local', profile: 'alpha' })
    const remotePin = freezeCapabilityScope({ connectionId: 'remote-1', profile: 'beta' })

    $apiRequestScope.set({ connectionId: 'remote-1', profile: 'beta' })
    await discardPendingMemoryWrite('2d143d90', localPin)

    $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
    await approvePendingMemoryWrite('2d143d90', remotePin)

    expect(calls[0]).toMatchObject({
      connectionId: 'local',
      profile: 'alpha',
      path: '/api/memory/pending/2d143d90/discard'
    })
    expect(calls[1]).toMatchObject({
      connectionId: 'remote-1',
      profile: 'beta',
      path: '/api/memory/pending/2d143d90/approve'
    })
  })
})
