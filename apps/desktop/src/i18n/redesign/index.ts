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
 * English is in the boot graph; the other eight overlays are code-split and arrive with their base
 * catalog through `loadRedesignOverlay` (`./registry` starts the load and re-resolves when it lands).
 */

import { isRecord, mergeTranslations } from '@hermes/shared/i18n'

import { EN_CATALOG, isBundledLocale } from '../catalog'
import type { BundledLocale, Locale, Translations } from '../types'

import { enRedesign } from './en'
import type { RedesignOverlay } from './types'

export type { RedesignOverlay } from './types'

const loaded = new Map<BundledLocale, RedesignOverlay>([['en', enRedesign]])
const pending = new Map<BundledLocale, Promise<RedesignOverlay>>()

/** Bumped whenever an overlay lands, so `redesignCatalog` never memoizes an English-only merge. */
let revision = 0

const LOADERS: Record<Exclude<BundledLocale, 'en'>, () => Promise<RedesignOverlay>> = {
  ar: () => import('./ar').then(module => module.arRedesign),
  de: () => import('./de').then(module => module.deRedesign),
  es: () => import('./es').then(module => module.esRedesign),
  fr: () => import('./fr').then(module => module.frRedesign),
  ja: () => import('./ja').then(module => module.jaRedesign),
  ru: () => import('./ru').then(module => module.ruRedesign),
  zh: () => import('./zh').then(module => module.zhRedesign),
  'zh-hant': () => import('./zh-hant').then(module => module.zhHantRedesign)
}

/** The overlay for a bundled locale when its chunk is already in memory, else `undefined`. */
export function redesignOverlay(locale: Locale): RedesignOverlay | undefined {
  return isBundledLocale(locale) ? loaded.get(locale) : undefined
}

export function isRedesignOverlayLoaded(locale: BundledLocale): boolean {
  return loaded.has(locale)
}

/** Load `locale`'s redesign overlay, single-flight; English is always loaded. */
export function loadRedesignOverlay(locale: BundledLocale): Promise<RedesignOverlay> {
  if (locale === 'en') {
    return Promise.resolve(enRedesign)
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
    overlay => {
      loaded.set(locale, overlay)
      pending.delete(locale)
      revision += 1

      return overlay
    },
    (error: unknown) => {
      pending.delete(locale)
      throw error
    }
  )

  pending.set(locale, request)

  return request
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

/** The merge is keyed by the base object and the overlay revision: both change when a chunk lands,
 *  and the previous entry held the English fallback for a locale that had not loaded yet. */
const resolved = new Map<Locale, { base: Translations; revision: number; value: Translations }>()

/** `base` (the bundled catalog for `locale`, or English) in the redesign's wording. Memoized per
 *  (locale, base identity, loaded overlays). */
export function redesignCatalog(locale: Locale, base: Translations): Translations {
  const cached = resolved.get(locale)

  if (cached && cached.base === base && cached.revision === revision) {
    return cached.value
  }

  const english = locale === 'en' ? enRedesign : untranslatedSlice(enRedesign, EN_CATALOG, base)
  const own = redesignOverlay(locale)

  const value = mergeTranslations<Translations>(
    mergeTranslations<Translations>(base, english as RedesignOverlay | undefined),
    own
  )

  resolved.set(locale, { base, revision, value })

  return value
}
