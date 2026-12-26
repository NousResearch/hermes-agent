import { en } from './en'
import type { BundledLocale, Translations } from './types'

/** Every locale whose base catalog the app ships. English is in the boot graph; the other eight
 *  are code-split chunks that `loadBundledCatalog` pulls in when `display.language` names them.
 *  Language packs (`backend`, plugins) are NOT here: `./registry` layers those over a bundled
 *  catalog, or over English for a pack-only id. */
export const BUNDLED_LOCALES = ['en', 'zh', 'zh-hant', 'ja', 'ar', 'ru', 'fr', 'de', 'es'] as const

/** English: always in memory, the catalog every other locale falls back to while its own loads. */
export const EN_CATALOG: Translations = en

const loaded = new Map<BundledLocale, Translations>([['en', en]])
const pending = new Map<BundledLocale, Promise<Translations>>()

/** One entry per code-split catalog. Each `import()` is its own Vite chunk, so a French boot
 *  fetches `fr` alone and an English boot fetches none of them. */
const LOADERS: Record<Exclude<BundledLocale, 'en'>, () => Promise<Translations>> = {
  ar: () => import('./ar').then(module => module.ar),
  de: () => import('./de').then(module => module.de),
  es: () => import('./es').then(module => module.es),
  fr: () => import('./fr').then(module => module.fr),
  ja: () => import('./ja').then(module => module.ja),
  ru: () => import('./ru').then(module => module.ru),
  zh: () => import('./zh').then(module => module.zh),
  'zh-hant': () => import('./zh-hant').then(module => module.zhHant)
}

export function isBundledLocale(value: unknown): value is BundledLocale {
  return typeof value === 'string' && (BUNDLED_LOCALES as readonly string[]).includes(value)
}

/** The bundled catalog for `locale` when its chunk is already in memory, else `undefined`. */
export function bundledCatalog(locale: BundledLocale): Translations | undefined {
  return loaded.get(locale)
}

export function isBundledCatalogLoaded(locale: BundledLocale): boolean {
  return loaded.has(locale)
}

/** Load `locale`'s catalog chunk, single-flight: concurrent callers share one import, and a
 *  settled load is a synchronous cache hit. English is always loaded. */
export function loadBundledCatalog(locale: BundledLocale): Promise<Translations> {
  if (locale === 'en') {
    return Promise.resolve(en)
  }

  const cached = loaded.get(locale)

  if (cached) {
    return Promise.resolve(cached)
  }

  const inFlight = pending.get(locale)

  if (inFlight) {
    return inFlight
  }

  const request = LOADERS[locale]().then(
    catalog => {
      loaded.set(locale, catalog)
      pending.delete(locale)

      return catalog
    },
    (error: unknown) => {
      // Leave no rejected promise cached: the next resolve retries the chunk fetch.
      pending.delete(locale)
      throw error
    }
  )

  pending.set(locale, request)

  return request
}
