// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { chosenBoolean, persistBoolean, persistStringArray, storedStringArray } from './storage'

describe('string array storage', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('removes the key for an empty array', () => {
    window.localStorage.setItem('test.order', JSON.stringify(['a']))

    persistStringArray('test.order', [])

    expect(window.localStorage.getItem('test.order')).toBeNull()
    expect(storedStringArray('test.order')).toEqual([])
  })
})

describe('a shared preference whose default changed', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('follows the new default where only the old one was stored, and keeps a user pick', () => {
    // A key the machine store shares between Desktop and the Webapp (ui-preferences/keys.ts).
    const key = 'hermes.desktop.reasoning.collapsedByDefault'

    // An older build wrote its default (off) without the user ever choosing it.
    persistBoolean(key, false, { isDefault: true, provisional: true })
    expect(chosenBoolean(key, true)).toBe(true)

    // The user turned it off themselves.
    persistBoolean(key, false)
    expect(chosenBoolean(key, true)).toBe(false)
  })
})

describe('writeKey unchanged-value guard', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('skips redundant setItem and removeItem for unchanged non-shared and shared keys while keeping draft writes immediate', async () => {
    const { persistString, writeKey } = await import('./storage')
    const { vi } = await import('vitest')
    const setSpy = vi.spyOn(window.localStorage, 'setItem')
    const removeSpy = vi.spyOn(window.localStorage, 'removeItem')

    try {
      // Removing an already-absent key does not call removeItem.
      persistString('hermes:backend-skew-toast-snooze-until', null)
      expect(removeSpy).toHaveBeenCalledTimes(0)

      // Writing a new value writes synchronously right away; repeating the same value is a no-op.
      persistString('hermes.desktop.composer.service-tier', 'standard')
      persistString('hermes.desktop.composer.service-tier', 'standard')
      expect(setSpy).toHaveBeenCalledTimes(1)

      // Changing a draft writes synchronously immediately on every distinct change.
      writeKey('hermes.desktop.draft.s1', 'h')
      writeKey('hermes.desktop.draft.s1', 'he')
      writeKey('hermes.desktop.draft.s1', 'he')
      expect(setSpy).toHaveBeenCalledTimes(3)
      expect(window.localStorage.getItem('hermes.desktop.draft.s1')).toBe('he')

      // Removing a present key once calls removeItem once; second removal is a no-op.
      persistString('hermes.desktop.composer.service-tier', null)
      persistString('hermes.desktop.composer.service-tier', null)
      expect(removeSpy).toHaveBeenCalledTimes(1)

      // Shared preference promotion from provisional skips raw setItem when value matches but clears provisional mark.
      const sharedKey = 'hermes.desktop.reasoning.collapsedByDefault'
      persistBoolean(sharedKey, false, { isDefault: true, provisional: true })
      const setsBeforePromote = setSpy.mock.calls.filter(([k]) => k === sharedKey).length
      persistBoolean(sharedKey, false)
      expect(setSpy.mock.calls.filter(([k]) => k === sharedKey).length).toBe(setsBeforePromote)
      expect(chosenBoolean(sharedKey, true)).toBe(false)
    } finally {
      setSpy.mockRestore()
      removeSpy.mockRestore()
    }
  })
})
