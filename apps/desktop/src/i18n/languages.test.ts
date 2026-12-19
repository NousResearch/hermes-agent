import { describe, expect, it } from 'vitest'

import { registerLegacyLocale } from '@/test/legacy-locales'

import { BUNDLED_LOCALES } from './catalog'
import {
  DEFAULT_LOCALE,
  isLocale,
  isSupportedLocaleValue,
  languageOptions,
  LOCALE_OPTIONS,
  normalizeLocale,
  resolveInitialLocale
} from './languages'

describe('desktop i18n languages', () => {
  it('normalizes supported locale aliases', () => {
    expect(normalizeLocale('en')).toBe('en')
    expect(normalizeLocale('EN-US')).toBe('en')
    expect(normalizeLocale('zh')).toBe('zh')
    expect(normalizeLocale('zh-CN')).toBe('zh')
    expect(normalizeLocale('zh-Hans')).toBe('zh')
    expect(normalizeLocale(' zh_hans_cn ')).toBe('zh')
    expect(normalizeLocale('zh-Hant')).toBe('zh-hant')
    expect(normalizeLocale('zh-TW')).toBe('zh-hant')
    expect(normalizeLocale('zh_HK')).toBe('zh-hant')
    expect(normalizeLocale('ja')).toBe('ja')
    expect(normalizeLocale('ja-JP')).toBe('ja')
    expect(normalizeLocale('ar')).toBe('ar')
    expect(normalizeLocale('AR-SA')).toBe('ar')
    expect(normalizeLocale(' ar_eg ')).toBe('ar')
    expect(normalizeLocale('ru')).toBe('ru')
    expect(normalizeLocale('RU-RU')).toBe('ru')
    expect(normalizeLocale(' ru_ru ')).toBe('ru')
    expect(normalizeLocale('Русский')).toBe('ru')
    expect(normalizeLocale('fr')).toBe('fr')
    expect(normalizeLocale('FR-CA')).toBe('fr')
    expect(normalizeLocale(' fr_fr ')).toBe('fr')
    expect(normalizeLocale('Français')).toBe('fr')
    expect(normalizeLocale('de')).toBe('de')
    expect(normalizeLocale('DE-AT')).toBe('de')
    expect(normalizeLocale(' de_ch ')).toBe('de')
    expect(normalizeLocale('Deutsch')).toBe('de')
    expect(normalizeLocale('es')).toBe('es')
    expect(normalizeLocale('ES-419')).toBe('es')
    expect(normalizeLocale(' es_mx ')).toBe('es')
    expect(normalizeLocale('Español')).toBe('es')
  })

  it('falls back to English for empty or unsupported values', () => {
    expect(normalizeLocale(null)).toBe(DEFAULT_LOCALE)
    expect(normalizeLocale('')).toBe(DEFAULT_LOCALE)
    expect(normalizeLocale('it')).toBe(DEFAULT_LOCALE)
  })

  it('distinguishes exact locale ids from supported config aliases', () => {
    expect(isSupportedLocaleValue('zh-CN')).toBe(true)
    expect(isSupportedLocaleValue('zh-TW')).toBe(true)
    expect(isSupportedLocaleValue('ja-JP')).toBe(true)
    expect(isSupportedLocaleValue('ru-RU')).toBe(true)
    expect(isSupportedLocaleValue('de-DE')).toBe(true)
    expect(isSupportedLocaleValue('it')).toBe(false)
    expect(isLocale('zh-CN')).toBe(false)
    expect(isLocale('en')).toBe(true)
  })

  it('treats a curated language as a locale only while something can render it', () => {
    for (const id of ['zh', 'zh-hant', 'ja', 'ar', 'ru', 'fr', 'de', 'es']) {
      expect(isLocale(id), id).toBe(false)
    }

    const dispose = registerLegacyLocale('de')

    try {
      expect(isLocale('de')).toBe(true)
      expect(isLocale('fr')).toBe(false)
    } finally {
      dispose()
    }

    expect(isLocale('de')).toBe(false)
  })

  it('lists English only until a language registers, then that language too', () => {
    expect(languageOptions().map(option => option.id)).toEqual(['en'])

    const dispose = registerLegacyLocale('ja')

    try {
      expect(languageOptions().map(option => option.id)).toEqual(['en', 'ja'])
      expect(languageOptions().find(option => option.id === 'ja')).toMatchObject({ endonym: '日本語', source: 'app' })
    } finally {
      dispose()
    }
  })

  it('infers an OS language only when it renders now, but honours a saved choice', () => {
    expect(resolveInitialLocale(null, 'de-DE')).toBe(DEFAULT_LOCALE)
    expect(resolveInitialLocale('de', 'en-US')).toBe('de')

    const dispose = registerLegacyLocale('de')

    try {
      expect(resolveInitialLocale(null, 'de-AT')).toBe('de')
    } finally {
      dispose()
    }
  })

  it('round-trips every picker option through its display.language value, with only English bundled', () => {
    for (const option of LOCALE_OPTIONS) {
      expect(normalizeLocale(option.configValue)).toBe(option.id)
    }

    expect(BUNDLED_LOCALES).toEqual(['en'])
  })
})
