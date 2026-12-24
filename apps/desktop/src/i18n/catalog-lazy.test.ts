import { describe, expect, it } from 'vitest'

import {
  BUNDLED_LOCALES,
  isBundledLocale,
  isBundledLocaleLoaded,
  loadAllBundledLocales,
  loadBundledLocale,
  TRANSLATIONS
} from './catalog'

describe('lazy bundled locale catalog', () => {
  it('recognizes all bundled locales and loads them on demand in deterministic key order', async () => {
    expect(BUNDLED_LOCALES).toContain('en')
    expect(BUNDLED_LOCALES).toContain('fr')
    expect(isBundledLocale('en')).toBe(true)
    expect(isBundledLocale('fr')).toBe(true)
    expect(isBundledLocale('xx-invalid')).toBe(false)

    const fr = await loadBundledLocale('fr')
    expect(isBundledLocaleLoaded('fr')).toBe(true)
    expect(TRANSLATIONS.fr).toBe(fr)
    expect(fr.common.cancel).not.toBe(TRANSLATIONS.en.common.cancel)

    await loadAllBundledLocales()
    expect(Object.keys(TRANSLATIONS)).toEqual([...BUNDLED_LOCALES])
  })
})
