import { afterEach, describe, expect, it } from 'vitest'

import { TRANSLATIONS } from './catalog'
import {
  isLocale,
  isSupportedLocaleValue,
  languageOptions,
  localeConfigValue,
  localeMeta,
  normalizeLocale
} from './languages'
import {
  $appLocaleVersion,
  isRegisteredLocale,
  registerAppLocale,
  replaceAppLocaleSource,
  resetAppLocaleRegistry,
  resolveTranslations,
  unregisterAppLocaleSource
} from './registry'
import { translateNow } from './runtime'

afterEach(() => {
  resetAppLocaleRegistry()
})

describe('registerAppLocale', () => {
  it('layers a partial pack over English for a new language and falls back per key', () => {
    registerAppLocale('cs', {
      endonym: 'Čeština',
      translations: { common: { save: 'Uložit' } }
    })

    const pl = resolveTranslations('cs')

    expect(pl.common.save).toBe('Uložit')
    expect(pl.common.cancel).toBe(TRANSLATIONS.en.common.cancel)
    expect(pl.language.label).toBe(TRANSLATIONS.en.language.label)
  })

  it('wraps a pack string over a function-valued English entry into a positional formatter', () => {
    registerAppLocale('cs', {
      translations: {
        'connectorsPage.searchPlaceholder': '{0} wyników',
        'connectorsPage.card.fact.toolsSomeOn': '{1} z {0} narzędzi'
      }
    })

    const pl = resolveTranslations('cs')

    expect(pl.connectorsPage.searchPlaceholder(3)).toBe('3 wyników')
    expect(pl.connectorsPage.card.fact.toolsSomeOn(10, 4)).toBe('4 z 10 narzędzi')
    expect(typeof pl.connectorsPage.card.fact.toolsSomeOn).toBe('function')
  })

  it('keeps dotted leaf keys (keybinds.actions) addressable from a flat pack', () => {
    registerAppLocale('cs', { translations: { 'keybinds.actions.session.new': 'Nová relace' } })

    const actions = resolveTranslations('cs').keybinds.actions

    expect(actions['session.new']).toBe('Nová relace')
    expect(actions['nav.settings']).toBe(TRANSLATIONS.en.keybinds.actions['nav.settings'])
  })

  it('layers a pack over the bundled catalog for a bundled id, not over English', () => {
    registerAppLocale('de', { translations: { common: { save: 'Sichern' } } }, 'backend')

    const de = resolveTranslations('de')

    expect(de.common.save).toBe('Sichern')
    expect(de.common.cancel).toBe(TRANSLATIONS.de.common.cancel)
    expect(de.common.cancel).not.toBe(TRANSLATIONS.en.common.cancel)
  })

  it('lets a later source win per key and drops exactly its own layer on dispose', () => {
    const disposeBackend = registerAppLocale(
      'cs',
      { translations: { common: { save: 'Uložit', cancel: 'Zrušit' } } },
      'backend'
    )

    const disposePlugin = registerAppLocale(
      'cs',
      { translations: { common: { save: 'Uložit' } } },
      'plugin:hermes-lang-pl'
    )

    expect(resolveTranslations('cs').common.save).toBe('Uložit')
    expect(resolveTranslations('cs').common.cancel).toBe('Zrušit')

    disposePlugin()
    expect(resolveTranslations('cs').common.save).toBe('Uložit')
    expect(isRegisteredLocale('cs')).toBe(true)

    disposeBackend()
    expect(isRegisteredLocale('cs')).toBe(false)
    expect(resolveTranslations('cs').common.save).toBe(TRANSLATIONS.en.common.save)
  })

  it('bumps the version on every change so translators re-resolve, and memoizes between', () => {
    const before = $appLocaleVersion.get()
    const dispose = registerAppLocale('cs', { translations: { common: { save: 'Uložit' } } })

    expect($appLocaleVersion.get()).toBe(before + 1)
    expect(resolveTranslations('cs')).toBe(resolveTranslations('cs'))

    dispose()
    expect($appLocaleVersion.get()).toBe(before + 2)
  })

  it('normalizes ids like the backend and ignores an empty id', () => {
    registerAppLocale(' PT_br ', { endonym: 'Português (Brasil)' })
    registerAppLocale('', { endonym: 'nothing' })

    expect(isRegisteredLocale('pt-br')).toBe(true)
    expect(languageOptions().map(option => option.id)).not.toContain('')
  })

  it('replaces one source atomically and unregisters a whole source', () => {
    replaceAppLocaleSource('backend', [
      { id: 'cs', endonym: 'Čeština' },
      { id: 'pt-br', endonym: 'Português (Brasil)' }
    ])
    registerAppLocale('cs', { translations: { common: { save: 'Uložit' } } }, 'plugin:x')

    const before = $appLocaleVersion.get()
    replaceAppLocaleSource('backend', [{ id: 'uk', endonym: 'Українська' }])

    expect($appLocaleVersion.get()).toBe(before + 1)
    expect(isRegisteredLocale('pt-br')).toBe(false)
    expect(isRegisteredLocale('uk')).toBe(true)
    // The plugin's layer for pl survives the backend swap.
    expect(isRegisteredLocale('cs')).toBe(true)

    unregisterAppLocaleSource('plugin:x')
    expect(isRegisteredLocale('cs')).toBe(false)
  })

  it('leaves the version alone when a swap re-registers what the source holds', () => {
    const pack = [{ id: 'ko', endonym: '한국어', translations: { 'common.save': '저장' } }]
    replaceAppLocaleSource('backend', pack)

    const before = $appLocaleVersion.get()
    replaceAppLocaleSource('backend', structuredClone(pack))
    expect($appLocaleVersion.get()).toBe(before)

    // A later layer now wins for ko: re-registering moves the backend back on top.
    registerAppLocale('ko', { translations: { common: { save: 'x' } } }, 'plugin:y')
    replaceAppLocaleSource('backend', structuredClone(pack))
    expect($appLocaleVersion.get()).toBe(before + 2)
    expect(resolveTranslations('ko').common.save).toBe('저장')

    replaceAppLocaleSource('backend', [{ id: 'ko', endonym: '한국어', translations: { 'common.save': '保存' } }])
    expect($appLocaleVersion.get()).toBe(before + 3)
  })
})

describe('languages + registry', () => {
  it('accepts a registered id as a locale and its config value, still mapping aliases first', () => {
    expect(isLocale('cs')).toBe(false)
    expect(normalizeLocale('cs')).toBe('en')
    expect(localeConfigValue('cs')).toBe('en')

    registerAppLocale('cs', { endonym: 'Čeština' })

    expect(isLocale('cs')).toBe(true)
    expect(isSupportedLocaleValue('CS')).toBe(true)
    expect(normalizeLocale('cs_CZ')).toBe('en')
    expect(normalizeLocale('CS')).toBe('cs')
    expect(localeConfigValue('cs')).toBe('cs')
    expect(normalizeLocale('zh-TW')).toBe('zh-hant')
  })

  it('lists bundled then registered languages by endonym, with registry rtl and source', () => {
    registerAppLocale('cs', { endonym: 'Čeština', englishName: 'Polish' }, 'backend')
    registerAppLocale('he', { endonym: 'עברית', rtl: true }, 'plugin:hermes-lang-he')

    const options = languageOptions()
    const ids = options.map(option => option.id)

    expect(ids.slice(0, Object.keys(TRANSLATIONS).length)).toEqual(Object.keys(TRANSLATIONS))
    expect(ids.slice(Object.keys(TRANSLATIONS).length)).toEqual(['cs', 'he'])
    expect(options.find(option => option.id === 'cs')).toMatchObject({
      endonym: 'Čeština',
      englishName: 'Polish',
      rtl: false,
      source: 'backend'
    })
    expect(options.find(option => option.id === 'he')).toMatchObject({ rtl: true, source: 'plugin:hermes-lang-he' })
    expect(options.find(option => option.id === 'ar')?.rtl).toBe(true)
    expect(localeMeta('xx').endonym).toBe('xx')
  })
})

describe('translateNow', () => {
  it('reads registered packs for the runtime locale', () => {
    registerAppLocale('en', { translations: { common: { save: 'Keep' } } }, 'backend')

    expect(translateNow('common.save')).toBe('Keep')
    expect(translateNow('connectorsPage.searchPlaceholder', 2)).toBe(
      TRANSLATIONS.en.connectorsPage.searchPlaceholder(2)
    )
  })
})
