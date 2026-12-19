import { describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { LEGACY_LOCALES, legacyCatalog } from '@/test/legacy-locales'

import { resolveSessionRowClick } from './session-row-gesture'

describe('archived-session instructions', () => {
  it('advertises modifiers that archive rather than open a tab in every locale', () => {
    const catalogs = [['en', en] as const, ...LEGACY_LOCALES.map(id => [id, legacyCatalog(id)] as const)]

    for (const [locale, copy] of catalogs) {
      const intro = copy.settings.sessions.archivedIntro

      const modifiers = {
        altKey: /Alt|Option|⌥/.test(intro),
        shiftKey: /Shift|⇧/.test(intro),
        ctrlKey: /Ctrl|⌃/.test(intro),
        metaKey: /⌘/.test(intro)
      }

      expect(resolveSessionRowClick(modifiers, { canOpenWindow: true }), locale).toBe('archive')
      expect(resolveSessionRowClick(modifiers, { canOpenWindow: false }), locale).toBe('archive')
    }
  })
})
