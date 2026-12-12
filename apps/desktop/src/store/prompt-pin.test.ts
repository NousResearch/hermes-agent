// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { appearanceAdvancedCopy } from '@/app/settings/appearance-advanced-copy'
import { BUNDLED_LOCALES } from '@/i18n'

const KEY = 'hermes.desktop.promptPinned'

async function freshStore(seed: null | string) {
  if (seed === null) {
    localStorage.removeItem(KEY)
  } else {
    localStorage.setItem(KEY, seed)
  }
  vi.resetModules()
  return import('./prompt-pin')
}

afterEach(() => {
  localStorage.clear()
  vi.resetModules()
})

describe('prompt pin store', () => {
  it('defaults to pinned when the key is missing or holds a foreign value', async () => {
    expect((await freshStore(null)).$promptPinned.get()).toBe(true)
    expect((await freshStore('yes')).$promptPinned.get()).toBe(true)
  })

  it('reads an explicit false as unpinned and persists the setter value', async () => {
    const store = await freshStore('false')
    expect(store.$promptPinned.get()).toBe(false)

    store.setPromptPinned(true)
    expect(store.$promptPinned.get()).toBe(true)
    expect(localStorage.getItem(KEY)).toBe('true')
  })

  it('has a label and help sentence in every bundled locale', () => {
    for (const locale of BUNDLED_LOCALES) {
      const [label, description] = appearanceAdvancedCopy(locale).promptPin
      expect(label.length, locale).toBeGreaterThan(0)
      expect(description.length, locale).toBeGreaterThan(0)
    }
  })
})
