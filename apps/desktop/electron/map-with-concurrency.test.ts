import { describe, expect, it } from 'vitest'

import { mapWithConcurrency } from './map-with-concurrency'

describe('mapWithConcurrency', () => {
  it('bounds in-flight calls and preserves result order', async () => {
    const items = Array.from({ length: 9 }, (_, index) => index)
    const { promise: barrier, resolve: open } = Promise.withResolvers<void>()
    let active = 0
    let peak = 0

    const running = mapWithConcurrency(items, 3, async item => {
      active += 1
      peak = Math.max(peak, active)
      await barrier
      active -= 1

      return `item-${item}`
    })

    // No await needed: the helper starts its first wave synchronously.
    expect(active).toBe(3)

    open()

    const results = await running

    expect(peak).toBe(3)
    expect(active).toBe(0)
    expect(results).toEqual(items.map(item => `item-${item}`))
  })

  it('holds a stalled fan-out at the limit instead of starting every read', async () => {
    const { promise: barrier, resolve: open } = Promise.withResolvers<void>()
    let active = 0
    let peak = 0

    const running = mapWithConcurrency(['a', 'b', 'c', 'd', 'e', 'f'], 4, async item => {
      active += 1
      peak = Math.max(peak, active)
      await barrier
      active -= 1

      return item
    })

    expect(active).toBe(4)

    open()

    expect(await running).toEqual(['a', 'b', 'c', 'd', 'e', 'f'])
    expect(peak).toBe(4)
    expect(active).toBe(0)
  })

  it('runs one at a time for a limit of 1 and handles empty input', async () => {
    const order: number[] = []
    let active = 0
    let peak = 0

    const results = await mapWithConcurrency([3, 1, 2], 1, async item => {
      active += 1
      peak = Math.max(peak, active)
      await Promise.resolve()
      order.push(item)
      active -= 1

      return item * 2
    })

    expect(order).toEqual([3, 1, 2])
    expect(results).toEqual([6, 2, 4])
    expect(active).toBe(0)
    expect(peak).toBe(1)
    expect(await mapWithConcurrency([], 4, async () => 'never')).toEqual([])
  })

  it('passes each item with its index', async () => {
    const seen: [string, number][] = []

    const results = await mapWithConcurrency(['x', 'y'], 2, async (item, index) => {
      seen.push([item, index])

      return index
    })

    expect(results).toEqual([0, 1])
    expect(seen.sort((a, b) => a[1] - b[1])).toEqual([
      ['x', 0],
      ['y', 1]
    ])
  })
})
