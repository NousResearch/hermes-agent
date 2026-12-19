import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  $backendTooOldLocale,
  $installableLocales,
  type BackendLocaleRequest,
  dropBackendLocalePacks,
  ensureBackendLocalePack,
  syncBackendLocalePacks
} from './backend-packs'
import { TRANSLATIONS } from './catalog'
import { isSupportedLocaleValue, languageOptions } from './languages'
import { isRegisteredLocale, registerAppLocale, resetAppLocaleRegistry, resolveTranslations } from './registry'

afterEach(() => {
  resetAppLocaleRegistry()
  $installableLocales.set(new Set())
  $backendTooOldLocale.set(null)
  vi.restoreAllMocks()
})

type Call = [string, Record<string, unknown>]

const backend =
  (languages: unknown, catalogs: Record<string, Record<string, string>>, calls: Call[] = []): BackendLocaleRequest =>
  async <T>(method: string, params: Record<string, unknown>) => {
    calls.push([method, params])

    if (method === 'i18n.languages') {
      return languages as T
    }

    if (method === 'i18n.catalog') {
      const lang = String(params.lang)

      return { lang, surface: params.surface, messages: catalogs[lang] ?? {} } as T
    }

    if (method === 'i18n.install') {
      return { ok: true } as T
    }

    throw new JsonRpcGatewayError(`unknown method: ${method}`, { code: -32601 })
  }

describe('syncBackendLocalePacks', () => {
  it('lets the server restore its saved preference without sending a client-selected install', async () => {
    const calls: Call[] = []
    const catalogs: Record<string, Record<string, string>> = {}
    const read = backend([{ id: 'de', source: 'catalog', surfaces: ['desktop'] }], catalogs, calls)
    const request: BackendLocaleRequest = async <T>(method: string, params: Record<string, unknown>) => {
      if (method === 'i18n.restore') {
        calls.push([method, params])
        catalogs.de = { 'common.save': 'Speichern' }

        return { installed: true } as T
      }

      return read<T>(method, params)
    }

    await syncBackendLocalePacks(request, 'de')

    expect(calls).toContainEqual(['i18n.restore', {}])
    expect(calls.some(([method]) => method === 'i18n.install')).toBe(false)
    expect(resolveTranslations('de').common.save).toBe('Speichern')
  })

  it('registers the backend language list and the desktop pack for the requested language', async () => {
    const calls: Call[] = []

    const request = backend(
      {
        languages: [
          { id: 'en', endonym: 'English', rtl: false, source: 'bundled' },
          { id: 'pl', endonym: 'Polski', rtl: false, source: 'plugin:hermes-lang-pl' }
        ]
      },
      { pl: { 'common.save': 'Zapisz', 'connectorsPage.searchPlaceholder': '{0} wyników' } },
      calls
    )

    await syncBackendLocalePacks(request, 'pl')

    expect(calls).toContainEqual(['i18n.catalog', { lang: 'pl', surface: 'desktop' }])
    expect(isRegisteredLocale('pl')).toBe(true)
    expect(languageOptions().find(option => option.id === 'pl')).toMatchObject({ endonym: 'Polski', source: 'backend' })
    expect(resolveTranslations('pl').common.save).toBe('Zapisz')
    expect(resolveTranslations('pl').connectorsPage.searchPlaceholder(5)).toBe('5 wyników')
    expect(resolveTranslations('pl').common.cancel).toBe(TRANSLATIONS.en.common.cancel)
  })

  it('accepts a bare array from i18n.languages and skips the catalog call without a requested language', async () => {
    const calls: Call[] = []

    await syncBackendLocalePacks(backend([{ id: 'uk', endonym: 'Українська' }], {}, calls), null)

    expect(calls).toEqual([['i18n.languages', {}]])
    expect(isRegisteredLocale('uk')).toBe(true)
  })

  it('leaves out a language the backend has no Desktop strings for, and keeps rows from older backends', async () => {
    const request = backend(
      {
        languages: [
          { id: 'ko', endonym: '한국어', rtl: false, source: 'bundled', surfaces: ['core', 'tui'] },
          { id: 'it', endonym: 'Italiano', rtl: false, source: 'plugin:hermes-lang-it', surfaces: ['core', 'desktop'] },
          { id: 'ja', endonym: '日本語', rtl: false, source: 'bundled', surfaces: ['core', 'tui'] },
          { id: 'en', endonym: 'English', rtl: false, source: 'bundled', surfaces: ['core', 'tui'] },
          { id: 'uk', endonym: 'Українська' }
        ]
      },
      {}
    )

    await syncBackendLocalePacks(request, 'ko')

    // Picking ko here would only paint English: it is not offered and not renderable.
    expect(isRegisteredLocale('ko')).toBe(false)
    expect(isSupportedLocaleValue('ko')).toBe(false)
    expect(languageOptions().map(option => option.id)).not.toContain('ko')
    // The Desktop no longer bundles ja, so without Desktop strings it is left out the same way.
    expect(isRegisteredLocale('ja')).toBe(false)
    expect(languageOptions().map(option => option.id)).not.toContain('ja')
    // A pack with Desktop strings, the one Desktop-bundled language, and a row without `surfaces` stay.
    expect(isRegisteredLocale('it')).toBe(true)
    expect(isRegisteredLocale('en')).toBe(true)
    expect(isRegisteredLocale('uk')).toBe(true)
  })

  it('offers a language once its Desktop pack arrives', async () => {
    const request = backend(
      {
        languages: [
          {
            id: 'ko',
            endonym: '한국어',
            rtl: false,
            source: 'plugin:hermes-lang-ko',
            surfaces: ['core', 'tui', 'desktop']
          }
        ]
      },
      { ko: { 'settings.appearance.modelPricingTitle': '모델 가격' } }
    )

    await syncBackendLocalePacks(request, 'ko')

    expect(languageOptions().find(option => option.id === 'ko')).toMatchObject({ endonym: '한국어', source: 'backend' })
    expect(resolveTranslations('ko').settings.appearance.modelPricingTitle).toBe('모델 가격')
  })

  it('is silent on a backend that predates the i18n methods and leaves the registry alone', async () => {
    const debug = vi.spyOn(console, 'debug').mockImplementation(() => {})
    registerAppLocale('pl', { endonym: 'Polski' }, 'backend')

    const request: BackendLocaleRequest = async () => {
      throw new JsonRpcGatewayError('unknown method: i18n.languages', { code: -32601 })
    }

    await expect(syncBackendLocalePacks(request, 'pl')).resolves.toBe(false)

    expect(debug).not.toHaveBeenCalled()
    expect(isRegisteredLocale('pl')).toBe(true)
  })

  it('replaces the previous backend layer and never applies a stale reply', async () => {
    await syncBackendLocalePacks(backend([{ id: 'pl', endonym: 'Polski' }], {}), null)
    expect(isRegisteredLocale('pl')).toBe(true)

    await syncBackendLocalePacks(backend([{ id: 'uk', endonym: 'Українська' }], {}), null)
    expect(isRegisteredLocale('pl')).toBe(false)
    expect(isRegisteredLocale('uk')).toBe(true)

    await syncBackendLocalePacks(backend([{ id: 'pt-br', endonym: 'Português' }], {}), null, () => false)
    expect(isRegisteredLocale('uk')).toBe(true)
    expect(isRegisteredLocale('pt-br')).toBe(false)
  })
})

describe('ensureBackendLocalePack', () => {
  const catalogKo = {
    id: 'ko',
    endonym: '한국어',
    rtl: false,
    source: 'catalog',
    surfaces: ['core', 'tui', 'desktop']
  }

  it('installs a pack the backend offers from the catalog, then loads its Desktop strings', async () => {
    const calls: Call[] = []
    const request = backend({ languages: [catalogKo] }, { ko: { 'common.save': '저장' } }, calls)

    await syncBackendLocalePacks(request, null)
    expect($installableLocales.get().has('ko')).toBe(true)

    await ensureBackendLocalePack(request, 'ko')

    expect(calls).toContainEqual(['i18n.install', { lang: 'ko' }])
    expect(calls.findIndex(([method]) => method === 'i18n.install')).toBeLessThan(
      calls.findIndex(([method]) => method === 'i18n.catalog')
    )
    expect(resolveTranslations('ko').common.save).toBe('저장')
  })

  it('rejects when the pack arrives without Desktop strings, so the pick can fail visibly', async () => {
    const request = backend({ languages: [catalogKo] }, {})

    await syncBackendLocalePacks(request, null)

    await expect(ensureBackendLocalePack(request, 'ko')).rejects.toThrow(/ko language pack did not load/)
  })

  it('asks the backend nothing for English or a language a plugin registered', async () => {
    const calls: Call[] = []
    registerAppLocale('pl', { translations: { common: { save: 'Zapisz' } } }, 'plugin:hermes-lang-pl')

    await ensureBackendLocalePack(backend([], {}, calls), 'en')
    await ensureBackendLocalePack(backend([], {}, calls), 'pl')

    expect(calls).toEqual([])
  })

  it('drops the backend layer and its install offers together', async () => {
    await syncBackendLocalePacks(backend({ languages: [catalogKo, { id: 'uk', endonym: 'Українська' }] }, {}), null)
    registerAppLocale('pl', { endonym: 'Polski' }, 'plugin:hermes-lang-pl')

    dropBackendLocalePacks()

    expect(isRegisteredLocale('uk')).toBe(false)
    expect($installableLocales.get().size).toBe(0)
    expect(isRegisteredLocale('pl')).toBe(true)
  })
})

describe('a backend too old to deliver a language Desktop no longer compiles in', () => {
  // What a Hermes from before language packs answers: German as its own core/TUI catalog, no Desktop strings.
  const prePackGerman = { id: 'de', endonym: 'Deutsch', rtl: false, source: 'bundled', surfaces: ['core', 'tui'] }

  it('names the saved language instead of falling to English silently', async () => {
    await syncBackendLocalePacks(backend({ languages: [prePackGerman] }, {}), 'de')

    expect($backendTooOldLocale.get()).toBe('de')
    expect(isRegisteredLocale('de')).toBe(false)
  })

  it('names it too on a backend with no i18n methods at all', async () => {
    const request: BackendLocaleRequest = async method => {
      throw new JsonRpcGatewayError(`unknown method: ${method}`, { code: -32601 })
    }

    await syncBackendLocalePacks(request, 'fr')

    expect($backendTooOldLocale.get()).toBe('fr')
  })

  it.each([
    ['offers the pack from the catalog', { languages: [{ id: 'de', source: 'catalog', surfaces: ['desktop'] }] }, {}],
    [
      'delivers the pack',
      { languages: [{ ...prePackGerman, surfaces: ['core', 'tui', 'desktop'] }] },
      { de: { 'common.save': 'Speichern' } }
    ]
  ])('stays quiet when the backend %s', async (_, languages, catalogs: Record<string, Record<string, string>>) => {
    $backendTooOldLocale.set('de')

    await syncBackendLocalePacks(backend(languages, catalogs), 'de')

    expect($backendTooOldLocale.get()).toBeNull()
  })

  it('never blames the backend for a language Desktop never compiled in, or for English', async () => {
    await syncBackendLocalePacks(
      backend({ languages: [{ id: 'pl', source: 'bundled', surfaces: ['core'] }] }, {}),
      'pl'
    )
    expect($backendTooOldLocale.get()).toBeNull()

    await syncBackendLocalePacks(backend({ languages: [prePackGerman] }, {}), 'en')
    expect($backendTooOldLocale.get()).toBeNull()
  })

  it('clears with the backend layer on a scope change', async () => {
    await syncBackendLocalePacks(backend({ languages: [prePackGerman] }, {}), 'de')

    dropBackendLocalePacks()

    expect($backendTooOldLocale.get()).toBeNull()
  })
})
