/**
 * The redesigned shell's wording layer. Classic renders the base catalog exactly as `main` ships
 * it; the redesign renders the base catalog with this overlay merged on top (Sessions → Chats,
 * Artifacts → Library, Profiles → Agents, Cron → Routines, Gateways → Machines). New redesign
 * wording goes in `./<locale>.ts`, never in the base catalog.
 *
 * A locale inherits the English overlay wherever its base still shows the English string (a sparse
 * locale like `ar`, or a pack-only language falling back to English), so an untranslated key reads
 * the redesign's English rather than classic's. Keys the locale translates take only its own
 * overlay.
 *
 * English is in the boot graph; the other nine overlays are code-split and arrive with their base
 * catalog through `loadRedesignOverlay` (`./registry` starts the load and re-resolves when it lands).
 */

import { isRecord, mergeTranslations } from '@hermes/shared/i18n'

import { EN_CATALOG, isBundledLocale } from '../catalog'
import { createLazyLocaleStore, type LazyLocaleLoaders } from '../lazy-store'
import type { BundledLocale, Locale, Translations } from '../types'

import { enRedesign } from './en'
import type { RedesignOverlay } from './types'

export type { RedesignOverlay } from './types'

const LOADERS: LazyLocaleLoaders<RedesignOverlay> = {
  ar: load => load(() => import('./ar')).then(module => module.arRedesign),
  de: load => load(() => import('./de')).then(module => module.deRedesign),
  es: load => load(() => import('./es')).then(module => module.esRedesign),
  fr: load => load(() => import('./fr')).then(module => module.frRedesign),
  ja: load => load(() => import('./ja')).then(module => module.jaRedesign),
  ru: load => load(() => import('./ru')).then(module => module.ruRedesign),
  zh: load => load(() => import('./zh')).then(module => module.zhRedesign),
  'zh-hant': load => load(() => import('./zh-hant')).then(module => module.zhHantRedesign),
  'pt-br': load => load(() => import('./pt')).then(module => module.ptRedesign)
}

/** The one owner of these chunks' load state (in flight, loaded, failed). */
const overlays = createLazyLocaleStore<RedesignOverlay>({ english: enRedesign, loaders: LOADERS })

/** The overlay for a bundled locale when its chunk is already in memory, else `undefined`. */
export function redesignOverlay(locale: Locale): RedesignOverlay | undefined {
  return isBundledLocale(locale) ? overlays.get(locale) : undefined
}

export function isRedesignOverlayLoaded(locale: BundledLocale): boolean {
  return overlays.isLoaded(locale)
}

/** The import and its one retry both failed: `./registry` renders the English overlay rather than
 *  asking again until an explicit locale or shell change. */
export function isRedesignOverlayFailed(locale: BundledLocale): boolean {
  return overlays.isFailed(locale)
}

/** Load `locale`'s redesign overlay, single-flight; a settled load is a synchronous cache hit and
 *  English never leaves memory. Resolves `undefined` when the chunk is failed. */
export function loadRedesignOverlay(locale: BundledLocale): Promise<RedesignOverlay | undefined> {
  return overlays.load(locale)
}

/** Forget failed imports so the next resolve tries the overlay again; whether there were any. */
export function resetRedesignOverlays(): boolean {
  return overlays.reset()
}

/** The slice of `overlay` whose keys `base` shows exactly as `english` does. */
function untranslatedSlice(overlay: unknown, english: unknown, base: unknown): unknown {
  if (!isRecord(overlay)) {
    return base === english ? overlay : undefined
  }

  const slice: Record<string, unknown> = {}

  for (const [key, value] of Object.entries(overlay)) {
    const picked = untranslatedSlice(
      value,
      isRecord(english) ? english[key] : undefined,
      isRecord(base) ? base[key] : undefined
    )

    if (picked !== undefined) {
      slice[key] = picked
    }
  }

  return Object.keys(slice).length ? slice : undefined
}

/** The merge is keyed by the base object and this locale's overlay object: both change when a chunk
 *  lands, and the previous entry held the English fallback for a locale that had not loaded yet. */
const resolved = new Map<Locale, { base: Translations; overlay: RedesignOverlay | undefined; value: Translations }>()

/** `base` (the bundled catalog for `locale`, or English) in the redesign's wording. Memoized per
 *  (locale, base identity, overlay identity). */
export function redesignCatalog(locale: Locale, base: Translations): Translations {
  const own = redesignOverlay(locale)
  const cached = resolved.get(locale)

  if (cached && cached.base === base && cached.overlay === own) {
    return cached.value
  }

  const english = locale === 'en' ? enRedesign : untranslatedSlice(enRedesign, EN_CATALOG, base)

  const value = mergeTranslations<Translations>(
    mergeTranslations<Translations>(base, english as RedesignOverlay | undefined),
    own
  )

  resolved.set(locale, { base, overlay: own, value })

  return value
}
