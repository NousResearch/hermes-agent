import { describe, expect, it } from 'vitest'

import { BUNDLED_LOCALES, TRANSLATIONS } from './catalog'
import { csOverrides } from './cs'
import { deOverrides } from './de'
import { esOverrides } from './es'
import { frOverrides } from './fr'
import type { BundledLocale } from './types'

// Locales whose catalog covers the whole English key set today, so no English
// is visible in the UI. Every locale in the repo is a `defineLocale` overlay
// (fr/de/es included, not just ja/ru), which means an English key added to
// en.ts later falls back to English for all of them equally instead of
// failing typecheck — that fallback is what makes these checks necessary
// rather than optional. Being listed here asserts only "fully translated as
// of this commit"; it is deliberately not a promise that a future key can
// never need a fallback. Adding a locale here also requires it to be a
// registered bundled locale, so the list cannot drift away from types.ts.
const COMPLETE_LOCALES = ['fr', 'de', 'es', 'cs'] as const satisfies readonly BundledLocale[]
const completeOverrides = { fr: frOverrides, de: deOverrides, es: esOverrides, cs: csOverrides }

type Leaf = { path: string; value: unknown }

function leaves(value: unknown, path = ''): Leaf[] {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    return Object.entries(value).flatMap(([key, child]) => leaves(child, path ? `${path}.${key}` : key))
  }

  return [{ path, value }]
}

// Arguments that are identifiers rather than display text; translations
// branch on them (`capability === 'search' ? … : …`) instead of echoing them.
const IDENTIFIER_ARGS: Record<string, number[]> = {
  'settings.toolsets.webCapabilitySelectedMessage': [1]
}

const kindOf = (value: unknown) => (Array.isArray(value) ? 'array' : typeof value)

// `intro` is display-only: English lives in intro-copy.jsonl, so its catalog
// entry is an empty shell. intro.test.tsx covers the translated rotation.
const catalogLeaves = (locale: BundledLocale) =>
  new Map(
    leaves(TRANSLATIONS[locale])
      .filter(leaf => !leaf.path.startsWith('intro.'))
      .map(leaf => [leaf.path, leaf.value])
  )

const english = catalogLeaves('en')

it.each(['de', 'es', 'fr', 'ja', 'ru', 'zh', 'zh-hant', 'ar', 'cs'] as const)(
  '%s renders localized retirement copy instead of English fallback',
  locale => {
    expect(TRANSLATIONS[locale].updates.discontinuedTitle).not.toBe(TRANSLATIONS.en.updates.discontinuedTitle)
    expect(TRANSLATIONS[locale].updates.discontinuedBody).not.toBe(TRANSLATIONS.en.updates.discontinuedBody)
  }
)

it.each(BUNDLED_LOCALES)('%s shows a reset time only when one is known', locale => {
  const copy = TRANSLATIONS[locale].freePlanLimit
  const time = new Intl.DateTimeFormat(locale, { timeStyle: 'short', timeZone: 'UTC' }).format(0)

  for (const format of [copy.body, copy.status]) {
    expect(format(time)).toContain(time)
    expect(format(null)).not.toMatch(/null|undefined|\{time\}|·\s*$/)
    expect(format(null)).not.toContain(time)
    expect(format(null).trim()).not.toBe('')
  }
  expect(copy.sendsAt(time)).toContain(time)
})

describe.each(COMPLETE_LOCALES)('%s desktop catalog', locale => {
  const catalog = catalogLeaves(locale)

  it('keeps Updates copy in the locale overlay rather than falling back to English', () => {
    expect(Object.keys(completeOverrides[locale].updates).sort()).toEqual(Object.keys(TRANSLATIONS.en.updates).sort())
  })

  it('covers exactly the English key set with matching value kinds', () => {
    expect([...catalog.keys()].sort()).toEqual([...english.keys()].sort())

    for (const [path, value] of english) {
      expect({ path, kind: kindOf(catalog.get(path)) }).toEqual({ path, kind: kindOf(value) })
    }
  })

  it('keeps every interpolated argument that English renders', () => {
    for (const [path, value] of english) {
      if (typeof value !== 'function') {
        continue
      }

      const translated = catalog.get(path) as (...args: unknown[]) => unknown
      const probes = Array.from({ length: value.length }, (_, index) => `⟦${index}⟧`)
      let englishOut: string

      try {
        englishOut = JSON.stringify(value(...probes))
      } catch {
        continue // needs structured arguments; the type checker covers the signature
      }

      expect(translated.length, path).toBe(value.length)
      const translatedOut = JSON.stringify(translated(...probes))

      const identifiers = new Set(IDENTIFIER_ARGS[path]?.map(index => probes[index]))

      for (const probe of probes.filter(probe => englishOut.includes(probe) && !identifiers.has(probe))) {
        expect(translatedOut, `${path} drops ${probe}`).toContain(probe)
      }
    }
  })

  it('keeps list-shaped copy the same length as English', () => {
    for (const [path, value] of english) {
      if (Array.isArray(value)) {
        expect((catalog.get(path) as unknown[]).length, path).toBe(value.length)
      }
    }
  })
})
