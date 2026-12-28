import { adaptStringOverrides, mergeTranslations, type TranslationOverride } from '@hermes/shared/i18n'

import { en } from './en'
import type { Translations } from './types'

export type TranslationOverrides = TranslationOverride<Translations>

export const defineLocale = (overrides: TranslationOverrides | Record<string, unknown>): Translations =>
  mergeTranslations<Translations>(en, adaptStringOverrides(en, overrides) as TranslationOverride<Translations>)
