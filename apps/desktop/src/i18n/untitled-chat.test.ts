import { describe, expect, it } from 'vitest'

import { LEGACY_LOCALES, registerLegacyLocales } from '@/test/legacy-locales'

import { resolveTranslations } from './registry'

describe('the localized untitled-chat label (HADESK-587)', () => {
  it('exists in the redesign wording for English and every former bundled language once its pack is installed', () => {
    const dispose = registerLegacyLocales()

    try {
      for (const locale of ['en', ...LEGACY_LOCALES]) {
        const label = resolveTranslations(locale, 'redesign').sidebar.row.untitledPlaceholder

        expect(typeof label, locale).toBe('string')
        expect(label, locale).not.toBe('')
        expect(label, locale).not.toBe('sidebar.row.untitledPlaceholder')
      }
    } finally {
      dispose()
    }
  })

  it('names the English redesign draft "Untitled chat", not the classic session wording', () => {
    expect(resolveTranslations('en', 'redesign').sidebar.row.untitledPlaceholder).toBe('Untitled chat')
    expect(resolveTranslations('en', 'classic').sidebar.row.untitledPlaceholder).toBe('Untitled session')
  })
})
