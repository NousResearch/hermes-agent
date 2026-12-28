import { en } from './en'
import type { BundledLocale, Translations } from './types'

/** Ordered list of locales shipped with the app. Only `en` is evaluated on the
 *  synchronous cold-boot path; the other 8 load lazily on demand (#174028). */
export const BUNDLED_LOCALES = ['en', 'zh', 'zh-hant', 'ja', 'ar', 'ru', 'fr', 'de', 'es'] as const

const BUNDLED_LOCALE_SET = new Set<string>(BUNDLED_LOCALES)

export const BUNDLED_LOCALE_LOADERS: Record<BundledLocale, () => Promise<Translations>> = {
  en: () => Promise.resolve(en),
  zh: () => import('./zh').then(mod => mod.zh),
  'zh-hant': () => import('./zh-hant').then(mod => mod.zhHant),
  ja: () => import('./ja').then(mod => mod.ja),
  ar: () => import('./ar').then(mod => mod.ar),
  ru: () => import('./ru').then(mod => mod.ru),
  fr: () => import('./fr').then(mod => mod.fr),
  de: () => import('./de').then(mod => mod.de),
  es: () => import('./es').then(mod => mod.es)
}

/** Loaded bundled catalogs. Starts with `en` only in production so the 8
 *  non-English string tables (~2.5 MB source) stay off the boot heap until
 *  needed. Call `loadBundledLocale(locale)` (or `loadAllBundledLocales()` in
 *  test setups) to populate additional locales. Runtime-registered languages
 *  (plugin packs, backend `.desktop.yaml` packs) are resolved through
 *  `resolveTranslations()` in `./registry`. */
export const TRANSLATIONS: Record<BundledLocale, Translations> = {
  en
} as Record<BundledLocale, Translations>

const loadedLocales = new Set<BundledLocale>(['en'])
const inFlightLoads = new Map<BundledLocale, Promise<Translations>>()
const loadedListeners = new Set<(locale: BundledLocale) => void>()

export function isBundledLocale(value: unknown): value is BundledLocale {
  return typeof value === 'string' && BUNDLED_LOCALE_SET.has(value)
}

export function isBundledLocaleLoaded(locale: BundledLocale): boolean {
  return loadedLocales.has(locale)
}

export function getLoadedBundledLocale(locale: BundledLocale): Translations | undefined {
  return loadedLocales.has(locale) ? TRANSLATIONS[locale] : undefined
}

export function onBundledLocaleLoaded(listener: (locale: BundledLocale) => void): () => void {
  loadedListeners.add(listener)

  return () => {
    loadedListeners.delete(listener)
  }
}

function syncTranslationsKeyOrder(): void {
  const snapshot = new Map<BundledLocale, Translations>()

  for (const locale of BUNDLED_LOCALES) {
    if (loadedLocales.has(locale)) {
      snapshot.set(locale, TRANSLATIONS[locale])
    }
  }

  for (const key of Object.keys(TRANSLATIONS) as BundledLocale[]) {
    Reflect.deleteProperty(TRANSLATIONS, key)
  }

  for (const [locale, catalog] of snapshot) {
    TRANSLATIONS[locale] = catalog
  }
}

export function loadBundledLocale(locale: BundledLocale): Promise<Translations> {
  if (loadedLocales.has(locale)) {
    return Promise.resolve(TRANSLATIONS[locale])
  }

  const pending = inFlightLoads.get(locale)

  if (pending) {
    return pending
  }

  const promise = BUNDLED_LOCALE_LOADERS[locale]()
    .then(catalog => {
      TRANSLATIONS[locale] = catalog
      loadedLocales.add(locale)
      syncTranslationsKeyOrder()

      for (const listener of loadedListeners) {
        listener(locale)
      }

      return catalog
    })
    .finally(() => {
      inFlightLoads.delete(locale)
    })

  inFlightLoads.set(locale, promise)

  return promise
}

export async function loadAllBundledLocales(): Promise<void> {
  await Promise.all(BUNDLED_LOCALES.map(locale => loadBundledLocale(locale)))
  syncTranslationsKeyOrder()
}
