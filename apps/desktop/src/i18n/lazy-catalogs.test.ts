import { readFileSync } from 'node:fs'

import { describe, expect, it, vi } from 'vitest'

import { BUNDLED_LOCALES } from './catalog'

const source = (file: string): string => readFileSync(new URL(file, import.meta.url), 'utf8')

/** Every statically imported specifier in a module (this test only audits module-level imports). */
const staticImports = (file: string): string[] =>
  source(file)
    .split('\n')
    .filter(line => line.startsWith('import '))
    .map(line => line.match(/from '([^']+)'/)?.[1] ?? '')

const NON_ENGLISH = BUNDLED_LOCALES.filter(locale => locale !== 'en')

/** The suite's setup warms every catalog for the other files; this one proves the cold path, so
 *  each test builds its own module graph from an empty cache. */
async function isolatedI18n() {
  vi.resetModules()

  const catalog = await import('./catalog')
  const redesign = await import('./redesign')
  const registry = await import('./registry')

  return { catalog, redesign, registry }
}

describe('lazy bundled catalogs', () => {
  it('answers English synchronously from the boot catalog, with no chunk request', async () => {
    const { catalog, registry } = await isolatedI18n()
    const before = registry.$appLocaleVersion.get()

    expect(catalog.isBundledLocale('fr')).toBe(true)
    expect(catalog.bundledCatalog('en')).toBe(catalog.EN_CATALOG)
    expect(registry.resolveTranslations('en')).toBe(catalog.EN_CATALOG)
    expect(catalog.isBundledCatalogLoaded('en')).toBe(true)
    expect(registry.$appLocaleVersion.get()).toBe(before)
  })

  it('loads a non-English catalog on first resolve, then caches it without another bump', async () => {
    const { catalog, registry } = await isolatedI18n()
    const before = registry.$appLocaleVersion.get()

    // No chunk can land within a synchronous render: English answers this tick, like the async
    // `display.language` read does.
    expect(registry.resolveTranslations('fr').common.save).toBe(catalog.EN_CATALOG.common.save)
    expect(catalog.bundledCatalog('fr')).toBeUndefined()

    // A second resolve while the chunk is in flight shares the one request (and its one bump).
    expect(registry.resolveTranslations('fr').common.save).toBe(catalog.EN_CATALOG.common.save)

    await vi.waitFor(() => expect(catalog.isBundledCatalogLoaded('fr')).toBe(true))
    await vi.waitFor(() => expect(registry.$appLocaleVersion.get()).toBe(before + 1))

    const french = registry.resolveTranslations('fr')

    expect(french.common.save).not.toBe(catalog.EN_CATALOG.common.save)
    expect(catalog.bundledCatalog('fr')).toBe(french)

    // Loaded chunks are a synchronous cache hit: same object, no version bump.
    expect(registry.resolveTranslations('fr')).toBe(french)
    expect(registry.$appLocaleVersion.get()).toBe(before + 1)
  })

  it('loads a redesign overlay with its base catalog and re-resolves both shells', async () => {
    const { catalog, redesign, registry } = await isolatedI18n()
    const before = registry.$appLocaleVersion.get()

    // Neither chunk is loaded: the English overlay over the English base.
    expect(registry.resolveTranslations('ja', 'redesign').sidebar.sessions).toBe('Chats')

    await vi.waitFor(() => expect(catalog.isBundledCatalogLoaded('ja')).toBe(true))
    await vi.waitFor(() => expect(redesign.isRedesignOverlayLoaded('ja')).toBe(true))
    // Base catalog + overlay land together, so subscribers repaint once, not twice.
    await vi.waitFor(() => expect(registry.$appLocaleVersion.get()).toBe(before + 1))

    expect(registry.resolveTranslations('ja', 'redesign').sidebar.sessions).toBe('チャット')
    expect(registry.resolveTranslations('ja', 'classic').sidebar.sessions).toBe('セッション')
    expect(registry.$appLocaleVersion.get()).toBe(before + 1)
  })

  it('keeps every non-English catalog and overlay out of the boot entry’s static imports', () => {
    const catalogImports = staticImports('./catalog.ts')
    const overlayImports = staticImports('./redesign/index.ts')
    const catalogSource = source('./catalog.ts')
    const overlaySource = source('./redesign/index.ts')

    expect(catalogImports).toContain('./en')
    expect(overlayImports).toContain('./en')

    for (const locale of NON_ENGLISH) {
      expect(catalogImports, locale).not.toContain(`./${locale}`)
      expect(overlayImports, locale).not.toContain(`./${locale}`)

      // Each one is reachable only through the dynamic loader table.
      expect(catalogSource, locale).toContain(`import('./${locale}')`)
      expect(overlaySource, locale).toContain(`import('./${locale}')`)
    }
  })
})
