import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { StarmapGraph } from '@/types/hermes'

const { fetches } = vi.hoisted(() => ({
  fetches: [] as Array<{ reject: (error: unknown) => void; resolve: (graph: StarmapGraph) => void }>
}))

vi.mock('@/hermes', () => ({
  getStarmapGraph: () =>
    new Promise<StarmapGraph>((resolve, reject) => {
      fetches.push({ reject, resolve })
    })
}))

const { $apiRequestScope } = await import('@/api/client')

const {
  $starmapError,
  $starmapGraph,
  $starmapLoading,
  invalidateStarmapGraphFor,
  loadStarmapGraph,
  reloadOpenStarmapGraph,
  resetStarmapGraph,
  watchStarmapGraph
} = await import('./starmap')

const graph = (id: string): StarmapGraph => ({ edges: [], nodes: [{ id }] }) as unknown as StarmapGraph

beforeEach(async () => {
  // Settle leftovers from a previous test so its flight cannot write here.
  while (fetches.length) {
    fetches.shift()?.resolve(graph('leftover'))
    await new Promise(resolve => setTimeout(resolve, 0))
  }

  resetStarmapGraph()
  $starmapLoading.set(false)
})

describe('loadStarmapGraph', () => {
  it('drops the previous profile graph when a reset lands mid-load', async () => {
    const previous = loadStarmapGraph()
    resetStarmapGraph()
    const current = loadStarmapGraph()

    expect(fetches).toHaveLength(2)
    fetches[1].resolve(graph('current-node'))
    await current
    fetches[0].resolve(graph('previous-node'))
    await previous

    expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['current-node'])
    expect($starmapLoading.get()).toBe(false)
  })

  it('keeps the newer in-flight slot when the stranded load settles first', async () => {
    const previous = loadStarmapGraph()
    resetStarmapGraph()
    const current = loadStarmapGraph()

    fetches[0].reject(new Error('previous profile went away'))
    await previous

    expect($starmapError.get()).toBeNull()
    expect($starmapLoading.get()).toBe(true)
    // A caller arriving now joins the current profile's load, not a new fetch.
    void loadStarmapGraph()
    expect(fetches).toHaveLength(2)

    fetches[1].resolve(graph('current-node'))
    await current

    expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['current-node'])
    expect($starmapLoading.get()).toBe(false)
  })

  it('serves the cached graph without refetching', async () => {
    const pending = loadStarmapGraph()
    fetches[0].resolve(graph('cached-node'))
    await pending

    await loadStarmapGraph()

    expect(fetches).toHaveLength(1)
    expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['cached-node'])
  })

  // Nothing else reloads after a profile or gateway switch: the view loads on mount only.
  it('reloads an open star map after a reset strands its first load', async () => {
    const unwatch = watchStarmapGraph()

    try {
      expect(fetches).toHaveLength(1)
      resetStarmapGraph()
      reloadOpenStarmapGraph()
      expect(fetches).toHaveLength(2)

      fetches[1].resolve(graph('current-node'))
      fetches[0].resolve(graph('previous-node'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['current-node']))
      expect($starmapLoading.get()).toBe(false)
    } finally {
      unwatch()
    }
  })

  it('reloads an open star map that already showed the previous scope', async () => {
    const unwatch = watchStarmapGraph()

    try {
      fetches[0].resolve(graph('previous-node'))
      await vi.waitFor(() => expect($starmapGraph.get()).not.toBeNull())
      resetStarmapGraph()
      reloadOpenStarmapGraph()

      expect($starmapGraph.get()).toBeNull()
      expect(fetches).toHaveLength(2)
      fetches[1].resolve(graph('current-node'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['current-node']))
    } finally {
      unwatch()
    }
  })

  it('does not fetch on a reset while the star map is closed', () => {
    const unwatch = watchStarmapGraph()
    unwatch()
    fetches.shift()?.resolve(graph('closed'))

    resetStarmapGraph()
    reloadOpenStarmapGraph()

    expect(fetches).toHaveLength(0)
  })

  // A gateway switch resets before the new connection is active: a fetch started by the reset
  // would ask the outgoing backend, and the reset's own epoch would accept that answer.
  it('does not fetch from the reset itself, even while the star map is open', () => {
    const unwatch = watchStarmapGraph()

    try {
      expect(fetches).toHaveLength(1)
      resetStarmapGraph()
      expect(fetches).toHaveLength(1)
    } finally {
      unwatch()
    }
  })
})

describe('invalidateStarmapGraphFor', () => {
  const ALPHA = { connectionId: 'gw-a', profile: 'alpha' }

  // A Settings memory edit must not leave the Journey showing the pre-edit text, nor touch (or
  // read for) another owner's graph.
  it('refreshes an open view of the edited owner and leaves other owners alone', async () => {
    $apiRequestScope.set({ connectionId: 'gw-a', profile: 'alpha' })
    const unwatch = watchStarmapGraph()

    try {
      fetches[0].resolve(graph('before-edit'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes[0].id).toBe('before-edit'))

      invalidateStarmapGraphFor({ connectionId: 'gw-b', profile: 'alpha' })
      invalidateStarmapGraphFor({ connectionId: 'gw-a', profile: 'beta' })
      expect(fetches).toHaveLength(1)
      expect($starmapGraph.get()?.nodes[0].id).toBe('before-edit')

      invalidateStarmapGraphFor(ALPHA)
      expect(fetches).toHaveLength(2)
      fetches[1].resolve(graph('after-edit'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes[0].id).toBe('after-edit'))
    } finally {
      unwatch()
      $apiRequestScope.set({ connectionId: null, profile: null })
    }
  })

  it('strands an in-flight pre-edit load and reads nothing once the window left that owner', async () => {
    $apiRequestScope.set({ connectionId: 'gw-a', profile: 'alpha' })
    const unwatch = watchStarmapGraph()

    try {
      // The open view's first load is still in flight when the edit lands.
      invalidateStarmapGraphFor(ALPHA)
      expect(fetches).toHaveLength(2)
      fetches[0].resolve(graph('pre-edit'))
      fetches[1].resolve(graph('post-edit'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes[0].id).toBe('post-edit'))

      // The window moved to gw-b and its view reloaded there; a late gw-a edit is not this graph.
      $apiRequestScope.set({ connectionId: 'gw-b', profile: 'alpha' })
      resetStarmapGraph()
      reloadOpenStarmapGraph()
      fetches[2].resolve(graph('gw-b'))
      await vi.waitFor(() => expect($starmapGraph.get()?.nodes[0].id).toBe('gw-b'))
      invalidateStarmapGraphFor(ALPHA)
      expect(fetches).toHaveLength(3)
      expect($starmapGraph.get()?.nodes[0].id).toBe('gw-b')
    } finally {
      unwatch()
      $apiRequestScope.set({ connectionId: null, profile: null })
    }
  })

  it('drops a closed view cache for the edited owner without reading', async () => {
    const pending = loadStarmapGraph()
    fetches[0].resolve(graph('cached'))
    await pending

    invalidateStarmapGraphFor({ connectionId: null, profile: null })

    expect($starmapGraph.get()).toBeNull()
    expect(fetches).toHaveLength(1)
  })
})
