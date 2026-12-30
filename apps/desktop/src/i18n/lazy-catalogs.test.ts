import { beforeEach, describe, expect, it, vi } from 'vitest'

/** How many times each mocked chunk import ran, plus a switch to fail it. Counting runs is how a
 *  test proves a failed chunk is not re-imported on every resolve. */
const chunks = vi.hoisted(() => ({
  baseReads: 0,
  failBase: false,
  failOverlay: false,
  overlayReads: 0
}))

beforeEach(() => {
  chunks.baseReads = 0
  chunks.overlayReads = 0
  chunks.failBase = false
  chunks.failOverlay = false
})

/** The suite's setup warms every catalog for the other files; this one proves the cold path, so
 *  each test builds its own module graph from an empty cache, with the French catalog and Japanese
 *  overlay chunks served by factories the test can fail. */
async function isolatedI18n() {
  vi.resetModules()
  vi.doMock('./fr', async importOriginal => {
    chunks.baseReads += 1

    if (chunks.failBase) {
      throw new Error('fr catalog chunk unavailable')
    }

    return importOriginal()
  })
  vi.doMock('./redesign/ja', async importOriginal => {
    chunks.overlayReads += 1

    if (chunks.failOverlay) {
      throw new Error('ja redesign overlay chunk unavailable')
    }

    return importOriginal()
  })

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

  it('loads Czech on demand for the classic and redesigned shells', async () => {
    const { catalog, redesign, registry } = await isolatedI18n()

    expect(catalog.isBundledLocale('cs')).toBe(true)
    expect(catalog.bundledCatalog('cs')).toBeUndefined()
    expect(redesign.isRedesignOverlayLoaded('cs')).toBe(false)
    expect(registry.resolveTranslations('cs', 'redesign').sidebar.sessions).toBe('Chats')

    await vi.waitFor(() => expect(registry.resolveTranslations('cs', 'redesign').sidebar.sessions).toBe('Chaty'))
    expect(registry.resolveTranslations('cs', 'classic').sidebar.sessions).toBe('Relace')
  })

  it('retries a failed catalog chunk once, then lands it with a single bump', async () => {
    chunks.failBase = true

    const { catalog, registry } = await isolatedI18n()
    const before = registry.$appLocaleVersion.get()

    // English answers this tick; the import rejects, and the chunk recovers before the retry runs.
    expect(registry.resolveTranslations('fr', 'classic').common.save).toBe(catalog.EN_CATALOG.common.save)
    await vi.waitFor(() => expect(chunks.baseReads).toBe(1))
    chunks.failBase = false

    await vi.waitFor(() => expect(catalog.isBundledCatalogLoaded('fr')).toBe(true), { timeout: 3000 })
    await vi.waitFor(() => expect(registry.$appLocaleVersion.get()).toBe(before + 1), { timeout: 3000 })

    expect(chunks.baseReads).toBe(2)
    expect(registry.resolveTranslations('fr', 'classic').common.save).not.toBe(catalog.EN_CATALOG.common.save)
  })

  it('retries a failed redesign overlay once, and the copy still repaints once', async () => {
    chunks.failOverlay = true

    const { catalog, redesign, registry } = await isolatedI18n()
    const before = registry.$appLocaleVersion.get()

    expect(registry.resolveTranslations('ja', 'redesign').sidebar.sessions).toBe('Chats')
    await vi.waitFor(() => expect(chunks.overlayReads).toBe(1))
    chunks.failOverlay = false

    await vi.waitFor(() => expect(catalog.isBundledCatalogLoaded('ja')).toBe(true), { timeout: 3000 })
    await vi.waitFor(() => expect(redesign.isRedesignOverlayLoaded('ja')).toBe(true), { timeout: 3000 })
    // The base chunk landed long before the retried overlay; the pair still bumps once.
    await vi.waitFor(() => expect(registry.$appLocaleVersion.get()).toBe(before + 1), { timeout: 3000 })

    expect(chunks.overlayReads).toBe(2)
    expect(registry.resolveTranslations('ja', 'redesign').sidebar.sessions).toBe('チャット')
  })

  it('stops importing a chunk once the retry fails, until a reset asks again', async () => {
    chunks.failBase = true

    const { catalog, registry } = await isolatedI18n()

    registry.resolveTranslations('fr', 'classic')

    await vi.waitFor(() => expect(catalog.isBundledCatalogFailed('fr')).toBe(true), { timeout: 3000 })
    const failedAt = registry.$appLocaleVersion.get()

    // Render loops keep resolving in English: no new import and no bump.
    registry.resolveTranslations('fr', 'classic')
    registry.resolveTranslations('fr', 'classic')

    expect(chunks.baseReads).toBe(2)
    expect(registry.$appLocaleVersion.get()).toBe(failedAt)

    // The user picks the locale: the app lets the chunk ask again.
    chunks.failBase = false
    registry.resetLazyCatalogs()
    // The reset itself repaints: that is what makes a mounted window resolve, and so ask, again.
    expect(registry.$appLocaleVersion.get()).toBe(failedAt + 1)
    registry.resolveTranslations('fr', 'classic')

    await vi.waitFor(() => expect(catalog.isBundledCatalogLoaded('fr')).toBe(true), { timeout: 3000 })
    await vi.waitFor(() => expect(registry.$appLocaleVersion.get()).toBe(failedAt + 2), { timeout: 3000 })

    expect(chunks.baseReads).toBe(3)
    expect(registry.resolveTranslations('fr', 'classic').common.save).not.toBe(catalog.EN_CATALOG.common.save)
  })
})
