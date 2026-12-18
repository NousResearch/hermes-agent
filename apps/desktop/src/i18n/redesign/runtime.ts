import { isRecord, mergeTranslations } from '@hermes/shared/i18n'

import { isBundledLocale } from '../bundled-locales'
import { ENGLISH_CATALOG, ENGLISH_REDESIGN_OVERLAY, getLoadedRedesignOverlay } from '../catalog-lazy'
import type { Locale, Translations } from '../types'

import type { RedesignOverlay } from './types'

/** The slice of `overlay` whose keys `base` still shows exactly as `english` does. */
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

const resolved = new Map<Locale, { base: Translations; own: RedesignOverlay | undefined; value: Translations }>()

/** `base` (the bundled catalog for `locale`, or English) in the redesign's wording. Memoized per
 *  (locale, base, overlay) so a lazy locale arriving after an initial English fallback recomputes cleanly. */
export function redesignCatalog(locale: Locale, base: Translations): Translations {
  const own = locale !== 'en' && isBundledLocale(locale) ? getLoadedRedesignOverlay(locale) : undefined
  const cached = resolved.get(locale)

  if (cached && cached.base === base && cached.own === own) {
    return cached.value
  }

  const english =
    locale === 'en' ? ENGLISH_REDESIGN_OVERLAY : untranslatedSlice(ENGLISH_REDESIGN_OVERLAY, ENGLISH_CATALOG, base)

  const value = mergeTranslations<Translations>(
    mergeTranslations<Translations>(base, english as RedesignOverlay | undefined),
    own
  )

  resolved.set(locale, { base, own, value })

  return value
}
