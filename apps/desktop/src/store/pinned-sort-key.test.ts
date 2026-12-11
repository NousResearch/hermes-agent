// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { $pinnedSortKey, $sidebarOrdering, PINNED_SORT_KEYS, resetSidebarView, setPinnedSortKey, setSidebarOrdering } from './layout'

// The portal sidebar's Pinned section reads $pinnedSortKey (not the sidebar-wide
// Ordering), so these are the store-level guarantees that glue depends on: the
// key ships in manual, it is its own persisted preference, and it accepts every
// key the Pinned header control offers.
beforeEach(() => {
  resetSidebarView()
})

describe('$pinnedSortKey', () => {
  it('ships in manual — the hand-built pin order — and never follows the sidebar-wide Ordering', () => {
    expect($pinnedSortKey.get()).toBe('manual')

    setSidebarOrdering('updated')
    expect($sidebarOrdering.get()).toBe('updated')
    expect($pinnedSortKey.get()).toBe('manual')
  })

  it('offers exactly the pinned keys: manual plus every flat-list sort key', () => {
    expect(PINNED_SORT_KEYS).toContain('manual')

    for (const key of PINNED_SORT_KEYS) {
      setPinnedSortKey(key)
      expect($pinnedSortKey.get()).toBe(key)
    }
  })

  it('persists under its own storage key, separate from the pin order', () => {
    setPinnedSortKey('updated')

    const keys = Object.keys(globalThis.localStorage).filter(key => key.includes('hermes.desktop.pinnedSort'))
    expect(keys.length).toBeGreaterThan(0)
    expect(keys.some(key => key.includes('pinnedSessions'))).toBe(false)
  })

  it('resetSidebarView puts it back to manual', () => {
    setPinnedSortKey('cost')

    resetSidebarView()

    expect($pinnedSortKey.get()).toBe('manual')
  })
})
