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

  it('persists non-empty arrays', () => {
    persistStringArray('test.order', ['a', 'b'])

    expect(window.localStorage.getItem('test.order')).toBe(JSON.stringify(['a', 'b']))
    expect(storedStringArray('test.order')).toEqual(['a', 'b'])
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
