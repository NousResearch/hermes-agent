// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { StarmapGraph } from '@/types/hermes'

import {
  $starmapGraph,
  invalidateStarmapGraphFor,
  resetStarmapGraph,
  resolveStarmapOwner,
  watchStarmapGraph
} from './starmap'

const graph = (id: string): StarmapGraph => ({ edges: [], nodes: [{ id }] }) as unknown as StarmapGraph

// Only the preload transport is replaced: getStarmapGraph and hermesApi's in-flight GET sharing run for real.
describe('Star Map refresh after a Settings memory edit, through the real API helper', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    resetStarmapGraph()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop, writable: true })
  })

  it('refetches instead of joining the pre-edit GET still in flight', async () => {
    const sends: Array<PromiseWithResolvers<StarmapGraph>> = []

    const api = vi.fn(() => {
      const send = Promise.withResolvers<StarmapGraph>()
      sends.push(send)

      return send.promise
    })

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api }, writable: true })

    const unwatch = watchStarmapGraph()
    expect(api).toHaveBeenCalledTimes(1)

    invalidateStarmapGraphFor(resolveStarmapOwner())

    expect(api).toHaveBeenCalledTimes(2)
    sends[0].resolve(graph('pre-edit'))
    sends[1]?.resolve(graph('post-edit'))
    await vi.waitFor(() => expect($starmapGraph.get()?.nodes.map(node => node.id)).toEqual(['post-edit']))

    unwatch()
  })
})
