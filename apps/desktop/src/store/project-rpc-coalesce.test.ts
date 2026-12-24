import { afterEach, describe, expect, it, vi } from 'vitest'

import { $gatewayBootGeneration, $projectsChangeTick } from './live-sync'
import { coalescedProjectsRpc, invalidateProjectsRpcCoalesce, projectsRpcOwnerKey } from './project-rpc-coalesce'

afterEach(() => {
  invalidateProjectsRpcCoalesce()
  vi.useRealTimers()
})

describe('coalescedProjectsRpc', () => {
  it('shares an in-flight and just-settled RPC for passive followers, and refreshes on tick bump or expiry', async () => {
    vi.useFakeTimers()
    const gw = {}
    const owner = projectsRpcOwnerKey('local', 'default')
    const params = { per_project_limit: 25, profile: 'default' }
    let calls = 0

    const run = async () => ({ call: ++calls })

    // Primary explicit caller (maxAgeMs=0) always hits the network and populates the shared entry.
    const first = coalescedProjectsRpc(owner, 'projects.tree', params, run, 0, gw)
    // Concurrent passive follower joins the in-flight RPC.
    const second = coalescedProjectsRpc(owner, 'projects.tree', params, run, 1_500, gw)
    expect(await first).toEqual({ call: 1 })
    expect(await second).toEqual({ call: 1 })
    expect(calls).toBe(1)

    // Passive follower within 1.5 s reuses the settled payload.
    vi.advanceTimersByTime(900)
    expect(await coalescedProjectsRpc(owner, 'projects.tree', params, run, 1_500, gw)).toEqual({ call: 1 })
    expect(calls).toBe(1)

    // Explicit caller (maxAgeMs=0) still runs fresh.
    expect(await coalescedProjectsRpc(owner, 'projects.tree', params, run, 0, gw)).toEqual({ call: 2 })
    expect(calls).toBe(2)

    // Bumping $projectsChangeTick or $gatewayBootGeneration invalidates passive reuse immediately.
    $projectsChangeTick.set($projectsChangeTick.get() + 1)
    expect(await coalescedProjectsRpc(owner, 'projects.tree', params, run, 1_500, gw)).toEqual({ call: 3 })
    $gatewayBootGeneration.set($gatewayBootGeneration.get() + 1)
    expect(await coalescedProjectsRpc(owner, 'projects.tree', params, run, 1_500, gw)).toEqual({ call: 4 })

    // Passing past maxAgeMs re-fetches.
    vi.advanceTimersByTime(1_600)
    expect(await coalescedProjectsRpc(owner, 'projects.tree', params, run, 1_500, gw)).toEqual({ call: 5 })
  })

  it('isolates different gateway instances and owners', async () => {
    const gwA = {}
    const gwB = {}
    const owner = projectsRpcOwnerKey(null, 'default')
    let calls = 0
    const run = async () => ({ call: ++calls })

    await coalescedProjectsRpc(owner, 'projects.list', { profile: 'default' }, run, 0, gwA)
    await coalescedProjectsRpc(owner, 'projects.list', { profile: 'default' }, run, 1_500, gwB)
    expect(calls).toBe(2)
  })

  it('evicts an older settled entry when a fresh request starts so passive followers join the new in-flight RPC', async () => {
    vi.useFakeTimers()
    const gw = {}
    const owner = projectsRpcOwnerKey('local', 'default')
    const params = { profile: 'default' }
    await coalescedProjectsRpc(owner, 'projects.tree', params, async () => ({ v: 'old' }), 0, gw)

    const fresh = Promise.withResolvers<{ v: string }>()
    const explicit = coalescedProjectsRpc(owner, 'projects.tree', params, () => fresh.promise, 0, gw)
    const passive = coalescedProjectsRpc(owner, 'projects.tree', params, async () => ({ v: 'unexpected' }), 1_500, gw)

    fresh.resolve({ v: 'new' })
    expect(await explicit).toEqual({ v: 'new' })
    expect(await passive).toEqual({ v: 'new' })
  })
})
