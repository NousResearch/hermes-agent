import { describe, expect, it } from 'vitest'

import { LEGACY_LOCALES, legacyCatalog } from '@/test/legacy-locales'

import { TRANSLATIONS } from './catalog'
import { deOverrides } from './de'
import { esOverrides } from './es'
import { frOverrides } from './fr'
import type { BundledLocale, Translations } from './types'

// Locales that shipped fully translated. They are `defineLocale` overlays like
// ja/ru, so an English key added later falls back to English instead of
// failing typecheck; these checks keep the translated copy structurally sound.
const COMPLETE_LOCALES = ['fr', 'de', 'es'] as const satisfies readonly BundledLocale[]
const completeOverrides = { fr: frOverrides, de: deOverrides, es: esOverrides }

// Only English is bundled; the other catalogs are the language-pack sources kept on disk.
const catalogOf = (locale: BundledLocale): Translations => (locale === 'en' ? TRANSLATIONS.en : legacyCatalog(locale))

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
    leaves(catalogOf(locale))
      .filter(leaf => !leaf.path.startsWith('intro.'))
      .map(leaf => [leaf.path, leaf.value])
  )

const english = catalogLeaves('en')

// A language pack is text: it replaces a function leaf with a `{0}`/`{1}` template, which renders a
// string. A leaf returning anything else (`{ before, after }` around a styled element) cannot be
// translated by a pack; such copy is a `SlotTemplate` string split where it renders.
it('renders every English function leaf as text a language pack can replace', () => {
  for (const [path, value] of english) {
    if (typeof value === 'function') {
      const rendered = value(...Array.from({ length: value.length }, (_, index) => `{${index}}`))

      expect({ path, kind: typeof rendered }).toEqual({ path, kind: 'string' })
    }
  }
})

it.each(['de', 'es', 'fr', 'ja', 'ru', 'zh', 'zh-hant', 'ar'] as const)(
  '%s renders localized retirement copy instead of English fallback',
  locale => {
    expect(legacyCatalog(locale).updates.discontinuedTitle).not.toBe(TRANSLATIONS.en.updates.discontinuedTitle)
    expect(legacyCatalog(locale).updates.discontinuedBody).not.toBe(TRANSLATIONS.en.updates.discontinuedBody)
  }
)

it.each(['en', ...LEGACY_LOCALES] as const)('%s shows a reset time only when one is known', locale => {
  const copy = catalogOf(locale).freePlanLimit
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
