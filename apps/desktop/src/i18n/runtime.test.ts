import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { fieldCopyForSchemaKey } from '@/app/settings/field-copy'
import { registerLegacyLocale } from '@/test/legacy-locales'

import { TRANSLATIONS } from './catalog'
import { resolveTranslations } from './registry'
import { setRuntimeI18nLocale, translateFrom, translateNow } from './runtime'
import { zh } from './zh'

describe('desktop i18n runtime translator', () => {
  let disposeZh = () => {}

  beforeEach(() => {
    setRuntimeI18nLocale('en')
    // zh arrives as an installed language pack: the app bundles English only.
    disposeZh = registerLegacyLocale('zh')
  })

  afterEach(() => {
    disposeZh()
    setRuntimeI18nLocale('en')
  })

  it('translates string paths for the active runtime locale', () => {
    setRuntimeI18nLocale('zh')

    expect(translateNow('boot.ready')).toBe(zh.boot.ready)
    expect(translateNow('assistant.tool.statusRecovered')).toBe(zh.assistant.tool.statusRecovered)
    expect(translateNow('boot.ready')).not.toBe(TRANSLATIONS.en.boot.ready)
  })

  it('passes arguments to function translations', () => {
    expect(translateNow('notifications.updateReadyMessage', 2)).toBe(
      TRANSLATIONS.en.notifications.updateReadyMessage(2)
    )
    expect(translateNow('notifications.updateReadyMessage', 2)).toContain('2')
  })

  it('keeps translated settings field copy addressable from schema keys', () => {
    const field = ['display', 'show_reasoning'].join('.')

    expect(fieldCopyForSchemaKey(zh.settings.fieldLabels, field)).toBeTypeOf('string')
    expect(fieldCopyForSchemaKey(zh.settings.fieldDescriptions, field)).toBeTypeOf('string')
  })

  it('falls back to English when the active locale cannot resolve a key', () => {
    // A locale whose message tree lacks the key (a sparse plugin bundle, say) reads English.
    const sparse = (locale: string) => (locale === 'ja' ? { boot: {} } : resolveTranslations(locale))

    expect(translateFrom(sparse, 'ja', 'boot.ready', [])).toBe(TRANSLATIONS.en.boot.ready)
  })

  it('renders English for a language with no installed pack', () => {
    setRuntimeI18nLocale('ja')

    expect(translateNow('boot.ready')).toBe(TRANSLATIONS.en.boot.ready)
  })

  it('returns the key when no locale can resolve a path', () => {
    setRuntimeI18nLocale('zh')

    expect(translateNow('missing.path')).toBe('missing.path')
  })
})
