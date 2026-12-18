import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { resetTuiLocaleSync } from '../i18n/loader.js'
import { getLocale, resetLocale, t } from '../i18n/runtime.js'

// Only English is bundled in the TUI: `/language <id>` installs the language's catalog pack
// (`i18n.install`), saves it (`config.set language`) and only then fetches its TUI strings.

const LANGUAGES = [
  { endonym: 'English', id: 'en', rtl: false, source: 'bundled', surfaces: ['core'] },
  { endonym: 'Deutsch', id: 'de', rtl: false, source: 'catalog', surfaces: ['core', 'tui', 'desktop'] },
  { endonym: 'Ελληνικά', id: 'el', rtl: false, source: 'catalog', surfaces: ['core', 'desktop'] },
  // Older backends may omit the surface list.
  { endonym: 'Italiano', id: 'it', rtl: false, source: 'catalog' },
  { endonym: 'Polski', id: 'pl', rtl: false, source: 'plugin:hermes-lang-pl', surfaces: ['core', 'tui'] }
]

type Handler = (params: any) => unknown

function harness(overrides: Record<string, Handler> = {}) {
  const handlers: Record<string, Handler> = {
    'config.set': params => ({ key: params.key, value: params.value === 'auto' ? '' : params.value }),
    'i18n.catalog': params => ({ lang: params.lang, messages: { 'status.ready': 'bereit' }, surface: params.surface }),
    'i18n.install': params => ({ lang: String(params.lang).toLowerCase() === 'german' ? 'de' : params.lang }),
    'i18n.languages': () => ({ languages: LANGUAGES }),
    ...overrides
  }

  const request = vi.fn(async (method: string, params: any) => {
    const handler = handlers[method]

    if (!handler) {
      throw new Error(`unexpected ${method}`)
    }

    return handler(params)
  })

  const sys = vi.fn()
  const page = vi.fn()

  const slash = createSlashHandler({
    composer: { enqueue: vi.fn() },
    gateway: { gw: { isCanonical: false, request }, rpc: request },
    local: { getHistoryItems: () => [], getLastUserMsg: () => '', maybeWarn: vi.fn() },
    session: { resumeById: vi.fn() },
    slashFlightRef: { current: 0 },
    transcript: {
      page,
      panel: vi.fn(),
      send: vi.fn(),
      setHistoryItems: vi.fn(),
      sys,
      trimLastExchange: (x: unknown[]) => x
    }
  } as any)

  return {
    calls: () => request.mock.calls.filter(([method]) => method !== 'shared_metrics.slash_command'),
    notices: () => sys.mock.calls.map(([text]) => String(text)),
    page,
    slash
  }
}

beforeEach(() => {
  resetUiState()
  patchUiState({ sid: 'sid' })
})

afterEach(() => {
  resetLocale()
  resetTuiLocaleSync()
})

it('lists languages with TUI strings and marks the ones that install when picked', async () => {
  const { calls, page, slash } = harness()

  expect(slash('/language')).toBe(true)
  await vi.waitFor(() => expect(page).toHaveBeenCalledWith(expect.any(String), t('slashCmd.session.language.current', 'en')))

  const rows = String(page.mock.calls[0]![0]).split('\n').slice(1)

  expect(calls()).toEqual([['i18n.languages', {}]])
  // Greek offers no TUI strings: picking it here would only show English.
  expect(rows).toEqual([
    '* en       English',
    `  de       Deutsch ${t('slashCmd.session.language.offered')}`,
    '  pl       Polski'
  ])
})

it('installs, then saves the canonical id, then applies its TUI strings', async () => {
  const { calls, notices, slash } = harness()

  slash('/language german')
  await vi.waitFor(() => expect(getLocale()).toBe('de'))

  expect(calls()).toEqual([
    ['i18n.install', { lang: 'german' }],
    ['config.set', { key: 'language', value: 'de' }],
    ['i18n.catalog', { lang: 'de', surface: 'tui' }]
  ])
  expect(t('status.ready')).toBe('bereit')
  expect(notices()).toContain(t('slashCmd.session.language.switched', 'de'))
})

it('a failed install saves nothing and keeps English', async () => {
  const { calls, notices, slash } = harness({
    'i18n.install': () => {
      throw new Error('clone refused')
    }
  })

  slash('/language de')
  await vi.waitFor(() => expect(notices().some(n => n.includes('clone refused'))).toBe(true))

  expect(calls().map(([method]) => method)).toEqual(['i18n.install'])
  expect(getLocale()).toBe('en')
})

it('a refused save never switches the UI', async () => {
  const { calls, notices, slash } = harness({
    'config.set': () => {
      throw new Error('Unknown language')
    }
  })

  slash('/language de')
  await vi.waitFor(() => expect(notices().some(n => n.includes('Unknown language'))).toBe(true))

  expect(calls().map(([method]) => method)).toEqual(['i18n.install', 'config.set'])
  expect(getLocale()).toBe('en')
})

it('auto clears the saved language without installing anything', async () => {
  const { calls, notices, slash } = harness()

  slash('/language auto')
  await vi.waitFor(() => expect(notices()).toContain(t('slashCmd.session.language.switched', 'auto')))

  expect(calls()).toEqual([['config.set', { key: 'language', value: 'auto' }]])
  expect(getLocale()).toBe('en')
})
