// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { normalize } from '@/lib/text'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { legacyCatalog } from '@/test/legacy-locales'

import { interfaceModePaletteRow } from './interface-mode-rows'

/** The palette's AND ranking over a row's visible label and its keywords. */
const matches = (row: { keywords: string[]; label: string }, query: string) => {
  const terms = normalize(query).split(/\s+/).filter(Boolean)
  const haystack = normalize([row.label, ...row.keywords].join(' '))

  return terms.every(term => haystack.includes(term))
}

beforeEach(() => {
  window.localStorage.clear()
  setInterfaceMode('advanced')
})

describe('interface mode palette row', () => {
  it('offers Switch to Advanced mode while Simple is on, and both mode queries find it', () => {
    setInterfaceMode('simple')
    const row = interfaceModePaletteRow('simple', en)

    expect(row.label).toBe('Switch to Advanced mode')
    expect(row.detail).toBe('Currently Simple')
    expect(row.detail).not.toMatch(/\boff\b/i)
    expect(matches(row, 'advanced')).toBe(true)
    expect(matches(row, 'advanced mode')).toBe(true)
    expect(matches(row, 'simple')).toBe(true)
    expect(matches(row, 'simple mode')).toBe(true)

    row.run()
    expect($interfaceMode.get()).toBe('advanced')
  })

  it('offers Switch to Simple mode while Advanced is on, and both mode queries find it', () => {
    const row = interfaceModePaletteRow('advanced', en)

    expect(row.label).toBe('Switch to Simple mode')
    expect(row.detail).toBe('Currently Advanced')
    expect(matches(row, 'simple')).toBe(true)
    expect(matches(row, 'simple mode')).toBe(true)
    expect(matches(row, 'advanced')).toBe(true)
    expect(matches(row, 'advanced mode')).toBe(true)

    row.run()
    expect($interfaceMode.get()).toBe('simple')
  })

  it('matches each locale’s own mode names and action labels', () => {
    for (const locale of ['zh', 'ja', 'de', 'ar'] as const) {
      const t = legacyCatalog(locale)
      const row = interfaceModePaletteRow('simple', t)

      for (const query of [
        t.interfaceMode.title,
        t.interfaceMode.simple.label,
        t.interfaceMode.advanced.label,
        t.interfaceMode.actions.switchToSimple,
        t.interfaceMode.actions.switchToAdvanced
      ]) {
        expect(matches(row, query), `${locale}: ${query}`).toBe(true)
      }
    }
  })
})
