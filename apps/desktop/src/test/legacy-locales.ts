/**
 * Languages the app no longer bundles, for tests that need one rendered. Each
 * registers its former `src/i18n/<lang>.ts` catalog the way an installed
 * language pack arrives: a registration layered over English with only the
 * strings that differ from it, and its `src/i18n/redesign/<lang>.ts` overlay
 * as the registration's `redesign.catalog` slice (redesigned shell only) —
 * so both shells resolve what they did while the language was bundled.
 *
 * Test-only: importing these sources from app code would ship them again.
 */
import { isRecord } from '@hermes/shared/i18n'

import { ar } from '@/i18n/ar'
import { de } from '@/i18n/de'
import { en } from '@/i18n/en'
import { es } from '@/i18n/es'
import { fr } from '@/i18n/fr'
import { ja } from '@/i18n/ja'
import { arRedesign } from '@/i18n/redesign/ar'
import { deRedesign } from '@/i18n/redesign/de'
import { esRedesign } from '@/i18n/redesign/es'
import { frRedesign } from '@/i18n/redesign/fr'
import { jaRedesign } from '@/i18n/redesign/ja'
import { ruRedesign } from '@/i18n/redesign/ru'
import type { RedesignOverlay } from '@/i18n/redesign/types'
import { zhRedesign } from '@/i18n/redesign/zh'
import { zhHantRedesign } from '@/i18n/redesign/zh-hant'
import { type AppLocaleSource, registerAppLocale } from '@/i18n/registry'
import { ru } from '@/i18n/ru'
import type { Translations } from '@/i18n/types'
import { zh } from '@/i18n/zh'
import { zhHant } from '@/i18n/zh-hant'

const LEGACY: Record<LegacyLocale, readonly [Translations, RedesignOverlay]> = {
  ar: [ar, arRedesign],
  de: [de, deRedesign],
  es: [es, esRedesign],
  fr: [fr, frRedesign],
  ja: [ja, jaRedesign],
  ru: [ru, ruRedesign],
  zh: [zh, zhRedesign],
  'zh-hant': [zhHant, zhHantRedesign]
}

export type LegacyLocale = 'ar' | 'de' | 'es' | 'fr' | 'ja' | 'ru' | 'zh' | 'zh-hant'

export const LEGACY_LOCALES = Object.keys(LEGACY) as readonly LegacyLocale[]

/** The language's former full catalog (English where it had no string). */
export function legacyCatalog(id: LegacyLocale): Translations {
  return LEGACY[id][0]
}

/** The leaves of `tree` that `english` does not already hold. */
function differing(tree: unknown, english: unknown): unknown {
  if (!isRecord(tree)) {
    return tree === english ? undefined : tree
  }

  const out: Record<string, unknown> = {}

  for (const [key, value] of Object.entries(tree)) {
    const kept = differing(value, isRecord(english) ? english[key] : undefined)

    if (kept !== undefined) {
      out[key] = kept
    }
  }

  return Object.keys(out).length ? out : undefined
}

/** Render `id` from its former sources until the returned disposer runs. The
 *  overlay goes in whole: its every leaf won over the base catalog before. */
export function registerLegacyLocale(id: LegacyLocale, source: AppLocaleSource = 'app'): () => void {
  const [catalog, overlay] = LEGACY[id]
  const translations = (differing(catalog, en) ?? {}) as Record<string, unknown>

  return registerAppLocale(id, { translations: { ...translations, redesign: { catalog: overlay } } }, source)
}

/** Every former bundled language at once; the disposer drops them all. */
export function registerLegacyLocales(source: AppLocaleSource = 'app'): () => void {
  const disposers = LEGACY_LOCALES.map(id => registerLegacyLocale(id, source))

  return () => disposers.forEach(dispose => dispose())
}