/**
 * One code-split chunk family keyed by bundled locale — the base catalogs (`./catalog`) and the
 * redesign overlays (`./redesign`). A store owns that family's whole load lifecycle: the one
 * in-flight import per locale, the chunk once it is in memory, and the locales whose imports gave
 * up, so no caller keeps a second copy of that state. English ships in the boot graph and is
 * seeded here.
 *
 * A failed import gets ONE retry after a short delay: a chunk fetch can lose a startup race (a dev
 * server restarting, a blip), and when the first import works the retry never happens. Once both
 * attempts fail the locale is `failed` — resolving it keeps the English fallback instead of
 * re-importing on every render — until `reset()` clears that, which the app calls when the user
 * picks a locale or switches shell, and when the gateway (the Webapp's chunk server) reconnects.
 *
 * Electron's Chromium remembers a module address that failed for as long as the window lives, so
 * asking for it again never reaches the file. Every ask after a failure uses a fresh address.
 */

import type { BundledLocale } from './types'

/** Long enough for a transient fetch failure to clear, short enough that a foreign-locale boot
 *  still lands within the first frames after it recovers. */
const RETRY_DELAY_MS = 200

/** Runs one chunk's `import()`, or re-imports it from a fresh address once that address has failed. */
type ImportChunk = <M>(load: () => Promise<M>) => Promise<M>

/** One code-split import per locale other than English. */
export type LazyLocaleLoaders<T> = Record<Exclude<BundledLocale, 'en'>, (load: ImportChunk) => Promise<T>>

/** Chromium and Firefox name the address in the error; WebKit does not, and is asked again as is. */
const FAILED_ADDRESS = /dynamically imported module: (\S+)$/u

function failedAddress(error: unknown): string | undefined {
  return FAILED_ADDRESS.exec(error instanceof Error ? error.message : '')?.[1]
}

export interface LazyLocaleStore<T> {
  /** The chunk for `locale` when it is in memory, else `undefined`. */
  get(locale: BundledLocale): T | undefined
  isLoaded(locale: BundledLocale): boolean
  /** Both import attempts failed; `load` answers `undefined` without importing again. */
  isFailed(locale: BundledLocale): boolean
  /** Single-flight import with one delayed retry. Resolves with the chunk, or `undefined` once the
   *  locale is failed; concurrent callers share the one attempt. */
  load(locale: BundledLocale): Promise<T | undefined>
  /** Forget failed imports so the next `load` asks again; whether there were any. */
  reset(): boolean
}

export function createLazyLocaleStore<T>(options: {
  /** The locale always in memory (English, in the boot graph). */
  english: T
  loaders: LazyLocaleLoaders<T>
}): LazyLocaleStore<T> {
  const { english, loaders } = options
  const loaded = new Map<BundledLocale, T>([['en', english]])
  const pending = new Map<BundledLocale, Promise<T | undefined>>()
  const failed = new Set<BundledLocale>()
  const failedAddresses = new Map<BundledLocale, string>()
  let freshAsks = 0

  const request = (locale: Exclude<BundledLocale, 'en'>): Promise<T> =>
    loaders[locale](async load => {
      const address = failedAddresses.get(locale)

      if (address) {
        const fresh = new URL(address)
        fresh.searchParams.set('retry', String((freshAsks += 1)))

        return import(/* @vite-ignore */ fresh.href)
      }

      try {
        return await load()
      } catch (error) {
        const failedAt = failedAddress(error)

        if (failedAt) {
          failedAddresses.set(locale, failedAt)
        }

        throw error
      }
    })

  /** The import, then one delayed retry when it rejects. */
  const attempt = (locale: Exclude<BundledLocale, 'en'>): Promise<T> =>
    request(locale).catch(() => {
      const retry = Promise.withResolvers<T>()

      setTimeout(() => {
        request(locale).then(retry.resolve, retry.reject)
      }, RETRY_DELAY_MS)

      return retry.promise
    })

  return {
    get: locale => loaded.get(locale),
    isLoaded: locale => loaded.has(locale),
    isFailed: locale => failed.has(locale),

    load(locale) {
      const settled = loaded.get(locale)

      if (settled) {
        return Promise.resolve(settled)
      }

      const inFlight = pending.get(locale)

      if (inFlight) {
        return inFlight
      }

      if (failed.has(locale)) {
        return Promise.resolve(undefined)
      }

      // English is always in `loaded`, so only the other eight reach an import.
      const key = locale as Exclude<BundledLocale, 'en'>

      const landing = attempt(key).then(
        chunk => {
          loaded.set(key, chunk)
          pending.delete(key)

          return chunk
        },
        () => {
          // No rejected promise stays cached: `failed` is what stops the next resolve.
          pending.delete(key)
          failed.add(key)

          return undefined
        }
      )

      pending.set(key, landing)

      return landing
    },

    reset() {
      const hadFailed = failed.size > 0
      failed.clear()

      return hadFailed
    }
  }
}
