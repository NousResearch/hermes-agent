import { flattenMessageKeys, isRecord } from '@hermes/shared/i18n'
import { afterEach, describe, expect, it } from 'vitest'

import { settingsHomeCopy } from '@/app/settings/settings-home-copy'

import { REDESIGN_COPY_MODULES, redesignCopyEnglish } from './redesign-copy-keys'
import { registerAppLocale, resetAppLocaleRegistry } from './registry'

afterEach(() => resetAppLocaleRegistry())

/** Every string or function leaf of `english` paired with the pack value it should now render. */
function leaves(english: unknown, resolved: unknown, path: string): [string, unknown][] {
  if (typeof english === 'string') {
    return [[path, resolved]]
  }

  if (typeof english === 'function') {
    return [[path, typeof resolved === 'function' ? resolved('a', 'b', 'c') : resolved]]
  }

  if (Array.isArray(english) || isRecord(english)) {
    return Object.entries(english).flatMap(([key, value]) =>
      leaves(value, (resolved as Record<string, unknown>)[key], `${path}.${key}`)
    )
  }

  return []
}

describe('redesign copy and language packs', () => {
  it('a pack for a language Hermes does not bundle translates the redesigned Settings home', () => {
    registerAppLocale(
      'ko',
      {
        translations: {
          'redesign.settingsHome.rows.appearance': '화면',
          'redesign.settingsHome.sections.account.title': '계정 및 데이터'
        }
      },
      'backend'
    )

    const copy = settingsHomeCopy('ko')

    expect(copy.rows.appearance).toBe('화면')
    expect(copy.sections.account.title).toBe('계정 및 데이터')
    // A key the pack leaves out keeps the English copy, never an empty string.
    expect(copy.rows.about).toBe(settingsHomeCopy('en').rows.about)
  })

  it('uses the English module copy when a bundled locale has no module-specific translation', () => {
    expect(settingsHomeCopy('pl').rows.appearance).toBe(settingsHomeCopy('en').rows.appearance)
  })

  it('every exported redesign key reaches its module, functions and tuple slots included', () => {
    const keys = flattenMessageKeys(redesignCopyEnglish())

    registerAppLocale(
      'xx',
      { translations: Object.fromEntries(keys.map(key => [`redesign.${key}`, `@${key}`])) },
      'backend'
    )

    const missed = REDESIGN_COPY_MODULES.flatMap(module =>
      leaves(module.english, module('xx'), module.namespace).filter(([path, value]) => value !== `@${path}`)
    )

    expect(missed).toEqual([])
  })
})
