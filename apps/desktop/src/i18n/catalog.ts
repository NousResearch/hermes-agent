import { en } from './en'
import { createLazyLocaleStore, type LazyLocaleLoaders } from './lazy-store'
import type { BundledLocale, Translations } from './types'

/** Every locale whose base catalog the app ships. English is in the boot graph; the other nine
 *  are code-split chunks that `loadBundledCatalog` pulls in when `display.language` names them.
 *  Language packs (`backend`, plugins) are NOT here: `./registry` layers those over a bundled
 *  catalog, or over English for a pack-only id. */
export const BUNDLED_LOCALES = ['en', 'zh', 'zh-hant', 'ja', 'ar', 'ru', 'fr', 'de', 'es', 'pt-br'] as const

/** English: always in memory, the catalog every other locale falls back to while its own loads. */
export const EN_CATALOG: Translations = en

/** One entry per code-split catalog. Each `import()` is its own Vite chunk, so a French boot
 *  fetches `fr` alone and an English boot fetches none of them. */
const LOADERS: LazyLocaleLoaders<Translations> = {
  ar: load => load(() => import('./ar')).then(module => module.ar),
  de: load => load(() => import('./de')).then(module => module.de),
  es: load => load(() => import('./es')).then(module => module.es),
  fr: load => load(() => import('./fr')).then(module => module.fr),
  ja: load => load(() => import('./ja')).then(module => module.ja),
  ru: load => load(() => import('./ru')).then(module => module.ru),
  zh: load => load(() => import('./zh')).then(module => module.zh),
  'zh-hant': load => load(() => import('./zh-hant')).then(module => module.zhHant),
  'pt-br': load => load(() => import('./pt')).then(module => module.ptBR)
}

/** The one owner of these chunks' load state (in flight, loaded, failed). */
const catalogs = createLazyLocaleStore<Translations>({ english: en, loaders: LOADERS })

export function isBundledLocale(value: unknown): value is BundledLocale {
  return typeof value === 'string' && (BUNDLED_LOCALES as readonly string[]).includes(value)
}

/** The bundled catalog for `locale` when its chunk is already in memory, else `undefined`. */
export function bundledCatalog(locale: BundledLocale): Translations | undefined {
  return catalogs.get(locale)
}

export function isBundledCatalogLoaded(locale: BundledLocale): boolean {
  return catalogs.isLoaded(locale)
}

/** The import and its one retry both failed: `./registry` keeps the English fallback rather than
 *  asking again until an explicit locale or shell change. */
export function isBundledCatalogFailed(locale: BundledLocale): boolean {
  return catalogs.isFailed(locale)
}

/** Load `locale`'s catalog chunk, single-flight; a settled load is a synchronous cache hit and
 *  English never leaves memory. Resolves `undefined` when the chunk is failed. */
export function loadBundledCatalog(locale: BundledLocale): Promise<Translations | undefined> {
  return catalogs.load(locale)
}

/** Forget failed imports so the next resolve tries the chunk again; whether there were any. */
export function resetBundledCatalogs(): boolean {
  return catalogs.reset()
}
