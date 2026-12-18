/**
 * Lazy loader for non-English bundled locale catalogs and redesign overlays.
 *
 * English (`en` + `enRedesign`) is always statically bundled so initial paint
 * is synchronous and zero-flicker. The 8 other bundled locales (~2.5 MB of JS)
 * are dynamically imported on demand only when selected, keeping cold boot
 * parse/compile cost and V8 heap lean.
 */

import { BUNDLED_LOCALES } from './bundled-locales'
import { en } from './en'
import { enRedesign } from './redesign/en'
import type { RedesignOverlay } from './redesign/types'
import type { BundledLocale, Translations } from './types'

type LazyLocale = Exclude<BundledLocale, 'en'>

const loadedCatalogs = new Map<BundledLocale, Translations>([['en', en]])
const loadedRedesignOverlays = new Map<BundledLocale, RedesignOverlay>([['en', enRedesign]])
const inflight = new Map<LazyLocale, Promise<void>>()

const LOCALE_LOADERS: Record<LazyLocale, () => Promise<{ catalog: Translations; redesign: RedesignOverlay }>> = {
  ar: async () => {
    const [{ ar }, { arRedesign }] = await Promise.all([import('./ar'), import('./redesign/ar')])

    return { catalog: ar, redesign: arRedesign }
  },
  de: async () => {
    const [{ de }, { deRedesign }] = await Promise.all([import('./de'), import('./redesign/de')])

    return { catalog: de, redesign: deRedesign }
  },
  es: async () => {
    const [{ es }, { esRedesign }] = await Promise.all([import('./es'), import('./redesign/es')])

    return { catalog: es, redesign: esRedesign }
  },
  fr: async () => {
    const [{ fr }, { frRedesign }] = await Promise.all([import('./fr'), import('./redesign/fr')])

    return { catalog: fr, redesign: frRedesign }
  },
  ja: async () => {
    const [{ ja }, { jaRedesign }] = await Promise.all([import('./ja'), import('./redesign/ja')])

    return { catalog: ja, redesign: jaRedesign }
  },
  ru: async () => {
    const [{ ru }, { ruRedesign }] = await Promise.all([import('./ru'), import('./redesign/ru')])

    return { catalog: ru, redesign: ruRedesign }
  },
  zh: async () => {
    const [{ zh }, { zhRedesign }] = await Promise.all([import('./zh'), import('./redesign/zh')])

    return { catalog: zh, redesign: zhRedesign }
  },
  'zh-hant': async () => {
    const [{ zhHant }, { zhHantRedesign }] = await Promise.all([import('./zh-hant'), import('./redesign/zh-hant')])

    return { catalog: zhHant, redesign: zhHantRedesign }
  }
}

export const ENGLISH_CATALOG: Translations = en
export const ENGLISH_REDESIGN_OVERLAY: RedesignOverlay = enRedesign

/** Runtime view of bundled translation catalogs without statically importing non-English bundles. */
export const TRANSLATIONS = new Proxy({} as Record<BundledLocale, Translations>, {
  get(_target, prop) {
    if (typeof prop === 'string') {
      return loadedCatalogs.get(prop as BundledLocale) ?? (prop === 'en' ? en : undefined)
    }

    return undefined
  },
  getOwnPropertyDescriptor(_target, prop) {
    if (typeof prop === 'string' && (BUNDLED_LOCALES as readonly string[]).includes(prop)) {
      return {
        configurable: true,
        enumerable: true,
        value: loadedCatalogs.get(prop as BundledLocale) ?? en
      }
    }

    return undefined
  },
  has(_target, prop) {
    return typeof prop === 'string' && (BUNDLED_LOCALES as readonly string[]).includes(prop)
  },
  ownKeys() {
    return [...BUNDLED_LOCALES]
  }
})

export function getLoadedBundledCatalog(locale: BundledLocale): Translations | undefined {
  return loadedCatalogs.get(locale)
}

export function getLoadedRedesignOverlay(locale: BundledLocale): RedesignOverlay | undefined {
  return loadedRedesignOverlays.get(locale)
}

export function isBundledLocaleLoaded(locale: BundledLocale): boolean {
  return loadedCatalogs.has(locale)
}

/** Kick off loading a non-English bundled locale chunk once and invoke `onLoaded` when ready. */
export function ensureBundledLocaleLoaded(locale: BundledLocale, onLoaded: () => void): Promise<void> {
  if (locale === 'en' || loadedCatalogs.has(locale)) {
    return Promise.resolve()
  }

  const existing = inflight.get(locale)

  if (existing) {
    return existing
  }

  const promise = LOCALE_LOADERS[locale]()
    .then(({ catalog, redesign }) => {
      loadedCatalogs.set(locale, catalog)
      loadedRedesignOverlays.set(locale, redesign)
      inflight.delete(locale)
      onLoaded()
    })
    .catch(() => {
      inflight.delete(locale)
    })

  inflight.set(locale, promise)

  return promise
}

/** Test-only helper called from vitest setup so synchronous locale tests never wait on dynamic imports. */
export function seedBundledLocalesForTest(
  catalogs: Readonly<Record<BundledLocale, Translations>>,
  overlays: Readonly<Record<BundledLocale, RedesignOverlay>>
): void {
  for (const [id, catalog] of Object.entries(catalogs) as [BundledLocale, Translations][]) {
    loadedCatalogs.set(id, catalog)
  }

  for (const [id, overlay] of Object.entries(overlays) as [BundledLocale, RedesignOverlay][]) {
    loadedRedesignOverlays.set(id, overlay)
  }
}
