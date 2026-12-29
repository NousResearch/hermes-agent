import { describe, expect, it } from 'vitest'

import { createPinnedWindowRegistry, PINNED_WINDOW_LIMIT, pinnedWindowVersion } from './pinned-window'

const pin = (sessionKey: string, version = 'v1') => ({
  heights: [['row-a', 100]] as Array<[string, number]>,
  renderBudget: 8,
  scrollTop: 120,
  sessionKey,
  version,
  viewportHeight: 800
})

describe('PinnedWindowRegistry', () => {
  it('returns a pin only for the version it was built from and drops a mismatched one', () => {
    const registry = createPinnedWindowRegistry()
    registry.put(pin('a', 'v1'))

    expect(registry.get('a', 'v1')?.scrollTop).toBe(120)
    expect(registry.get('a', 'v2')).toBeNull()
    expect(registry.size).toBe(0)
  })

  it('misses for an unknown or missing session key', () => {
    const registry = createPinnedWindowRegistry()
    registry.put(pin('a'))

    expect(registry.get('b', 'v1')).toBeNull()
    expect(registry.get(null, 'v1')).toBeNull()
    expect(registry.get(undefined, 'v1')).toBeNull()
  })

  it('keeps the most recent visits within the limit and evicts the least recently used', () => {
    const registry = createPinnedWindowRegistry(2)
    registry.put(pin('a'))
    registry.put(pin('b'))
    registry.put(pin('a'))
    registry.put(pin('c'))

    expect(registry.size).toBe(2)
    expect(registry.get('a', 'v1')).not.toBeNull()
    expect(registry.get('b', 'v1')).toBeNull()
    expect(registry.get('c', 'v1')).not.toBeNull()
    expect(PINNED_WINDOW_LIMIT).toBe(3)
  })

  it('invalidates one session and clears the registry', () => {
    const registry = createPinnedWindowRegistry()
    registry.put(pin('a'))
    registry.put(pin('b'))
    registry.invalidate('a')

    expect(registry.get('a', 'v1')).toBeNull()
    expect(registry.size).toBe(1)
    registry.clear()
    expect(registry.size).toBe(0)
  })
})

describe('pinnedWindowVersion', () => {
  it('is deterministic and changes with the structural signature', () => {
    expect(pinnedWindowVersion('0:m1:user')).toBe(pinnedWindowVersion('0:m1:user'))
    expect(pinnedWindowVersion('0:m1:user')).not.toBe(pinnedWindowVersion('0:m1:assistant'))
    expect(pinnedWindowVersion('')).toMatch(/^0:/)
  })
})
