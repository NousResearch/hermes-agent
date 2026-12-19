import { describe, expect, it } from 'vitest'

import {
  adaptStringOverrides,
  applyDocumentLocale,
  flattenMessageKeys,
  formatPositional,
  LOCALE_ENDONYMS,
  mergeTranslations,
  parseMessageCase,
  RTL_LOCALES,
  splitSlotTemplate,
  type TranslationOverride,
  unflattenMessages
} from './i18n'

describe('formatPositional', () => {
  it('substitutes positional placeholders and blanks the ones the call left out', () => {
    expect(formatPositional('{0} of {1} on', [2, 5])).toBe('2 of 5 on')
    expect(formatPositional('{1} then {0}', ['a', 'b'])).toBe('b then a')
    expect(formatPositional('{0} left{1}', [3])).toBe('3 left')
  })
})

describe('splitSlotTemplate', () => {
  it('keeps the words on whichever side of the slot the language puts them', () => {
    expect(splitSlotTemplate('branch off {0}')).toEqual({ after: '', before: 'branch off ' })
    expect(splitSlotTemplate('{0} から分岐')).toEqual({ after: ' から分岐', before: '' })
    expect(splitSlotTemplate('从 {0} 分支')).toEqual({ after: ' 分支', before: '从 ' })
  })

  it('keeps pack text that lost its slot instead of dropping it', () => {
    expect(splitSlotTemplate('abzweigen von')).toEqual({ after: '', before: 'abzweigen von' })
  })

  it('survives the pack path: a pack string over slot copy stays splittable text', () => {
    const base = { branchOffBase: 'branch off {0}' }
    const merged = mergeTranslations(base, adaptStringOverrides(base, { branchOffBase: '{0} から分岐' }) as never)

    expect(splitSlotTemplate(merged.branchOffBase)).toEqual({ after: ' から分岐', before: '' })
  })
})

describe('adaptStringOverrides', () => {
  it('wraps a pack string over a function-valued base entry into a positional formatter', () => {
    const base = { menu: { count: (n: number) => `${n} items`, open: 'Open' }, steps: ['one'] }

    const adapted = adaptStringOverrides(base, {
      menu: { count: '{0} Einträge', open: 'Öffnen' },
      steps: ['eins']
    }) as {
      menu: { count: (n: number) => string; open: string }
      steps: string[]
    }

    expect(adapted.menu.count(2)).toBe('2 Einträge')
    expect(adapted.menu.open).toBe('Öffnen')
    expect(adapted.steps).toEqual(['eins'])
    expect(mergeTranslations(base, adapted as never).menu.count(4)).toBe('4 Einträge')
  })

  it('keeps a function override as-is and a string over a string as-is', () => {
    const fn = (n: number) => `${n}!`

    const adapted = adaptStringOverrides({ a: (n: number) => `${n}`, b: 'x' }, { a: fn, b: 'y' }) as {
      a: typeof fn
      b: string
    }

    expect(adapted.a).toBe(fn)
    expect(adapted.b).toBe('y')
  })
})

describe('message cases (`<key>#<case>`)', () => {
  const english = { files: (n: number) => (n === 1 ? '1 file' : `${n} files`), note: 'Note' }

  const adapt = (cases: Record<string, string>, locale: string) =>
    adaptStringOverrides(english, cases, locale) as { files: (n: unknown) => string } & Record<string, unknown>

  it("selects a form by the pack language's CLDR plural category, exact numbers first", () => {
    const ru = adapt(
      { 'files#0:one': '{0} файл', 'files#0:few': '{0} файла', 'files#*': '{0} файлов', 'files#0=0': 'Нет файлов' },
      'ru'
    )

    expect([0, 1, 2, 5, 11, 21, 22, 25, 111].map(n => ru.files(n))).toEqual([
      'Нет файлов',
      '1 файл',
      '2 файла',
      '5 файлов',
      '11 файлов',
      '21 файл',
      '22 файла',
      '25 файлов',
      '111 файлов'
    ])
    expect(ru.files('3')).toBe('3 файла')
  })

  it('treats undefined, null, empty text and false as `none` and anything else as present', () => {
    const base = { switchTo: (model: string, note?: null | string) => (note ? `${model} (${note})` : model) }

    const de = adaptStringOverrides(
      base,
      { 'switchTo#1:none': 'Zu {0} wechseln', 'switchTo#*': 'Zu {0} wechseln ({1})' },
      'de'
    ) as typeof base

    expect([undefined, null, ''].map(note => de.switchTo('Opus', note))).toEqual(Array(3).fill('Zu Opus wechseln'))
    expect(de.switchTo('Opus', 'schnell')).toBe('Zu Opus wechseln (schnell)')
  })

  it('picks the most specific case whatever order the pack lists them in', () => {
    const base = { result: (n: number, ms: null | number) => `${n} results${ms === null ? '' : ` in ${ms}ms`}` }
    const cases = {
      '*': '{0} Ergebnisse in {1}ms',
      '0=1': '1 Ergebnis in {1}ms',
      '1:none': '{0} Ergebnisse',
      '0=1&1:none': '1 Ergebnis'
    }

    for (const order of [Object.entries(cases), Object.entries(cases).reverse()]) {
      const lines = Object.fromEntries(order.map(([k, v]) => [`result#${k}`, v]))
      const de = adaptStringOverrides(base, lines, 'de') as typeof base

      expect([de.result(1, null), de.result(1, 4), de.result(3, null), de.result(3, 4)]).toEqual([
        '1 Ergebnis',
        '1 Ergebnis in 4ms',
        '3 Ergebnisse',
        '3 Ergebnisse in 4ms'
      ])
    }
  })

  it('renders the message below for a call no case covers and ignores malformed cases', () => {
    const de = adapt({ 'files#0=1': '1 Datei', 'files#0>1': '{0} Dateien', 'files#count:one': 'x' }, 'de')

    expect(de.files(1)).toBe('1 Datei')
    expect(de.files(3)).toBe('3 files')
  })

  it('layers cases over a template string of the same key and leaves no case key in the catalog', () => {
    const fr = adapt({ files: '{0} fichiers', 'files#0=1': '1 fichier', 'note#*': 'ignored' }, 'fr')

    expect([fr.files(1), fr.files(0), fr.files(4)]).toEqual(['1 fichier', '0 fichiers', '4 fichiers'])
    expect(Object.keys(fr).sort()).toEqual(['files'])
    expect(mergeTranslations(english, fr as never).note).toBe('Note')
  })

  it('parses only the documented conditions', () => {
    expect(parseMessageCase('*')).toEqual([])
    expect(parseMessageCase('0=-1&2:none&1:few')).toEqual([
      { arg: 0, kind: 'exact', value: -1 },
      { arg: 2, kind: 'none' },
      { arg: 1, kind: 'category', category: 'few' }
    ])

    for (const bad of ['', '0', '0:plural', '0=1.5', 'a=1', '0=1&', '0:one|1:none']) {
      expect(parseMessageCase(bad)).toBeNull()
    }
  })
})

describe('unflattenMessages / flattenMessageKeys', () => {
  it('rebuilds a nested tree from dotted keys and lists leaves (functions included) sorted', () => {
    const tree = unflattenMessages({ 'common.save': 'Zapisz', 'common.count': '{0}', title: 'T' })

    expect(tree).toEqual({ common: { save: 'Zapisz', count: '{0}' }, title: 'T' })
    expect(flattenMessageKeys({ z: { count: (n: number) => `${n}`, a: 'x' }, list: ['a'], b: 'y' })).toEqual([
      'b',
      'list',
      'z.a',
      'z.count'
    ])
  })

  it('never lets a flat leaf clobber an existing branch', () => {
    expect(unflattenMessages({ 'a.b': 'x', a: 'y' })).toEqual({ a: { b: 'x' } })
    expect(unflattenMessages({ a: 'y', 'a.b': 'x' })).toEqual({ a: 'y' })
  })

  it('keeps dotted leaf keys intact when the base catalog has them', () => {
    const base = { keybinds: { actions: { 'session.slot.1': 'Slot 1', 'nav.settings': 'Settings' } } }
    const flat = { 'keybinds.actions.session.slot.1': 'Gniazdo 1', 'keybinds.actions.nav.settings': 'Ustawienia' }

    expect(unflattenMessages(flat, base)).toEqual({
      keybinds: { actions: { 'session.slot.1': 'Gniazdo 1', 'nav.settings': 'Ustawienia' } }
    })
    expect(flattenMessageKeys(base)).toEqual(['keybinds.actions.nav.settings', 'keybinds.actions.session.slot.1'])
  })
})

describe('mergeTranslations', () => {
  it('keeps untouched sibling keys on a nested partial override and replaces functions/arrays wholesale', () => {
    interface Catalog {
      menu: { close: string; count: (n: number) => string; open: string }
      steps: string[]
    }

    const base: Catalog = {
      menu: { open: 'Open', close: 'Close', count: n => `${n} items` },
      steps: ['one', 'two', 'three']
    }

    const overrides: TranslationOverride<Catalog> = {
      menu: { close: 'Schließen', count: n => `${n} Einträge` },
      steps: ['eins']
    }

    const merged = mergeTranslations<Catalog>(base, overrides)

    expect(merged.menu.open).toBe('Open')
    expect(merged.menu.close).toBe('Schließen')
    expect(merged.menu.count(2)).toBe('2 Einträge')
    expect(merged.steps).toEqual(['eins'])
    expect(base.menu.close).toBe('Close')
  })
})

describe('RTL_LOCALES', () => {
  it('only names locales that have an endonym', () => {
    for (const locale of RTL_LOCALES) {
      expect(Object.keys(LOCALE_ENDONYMS)).toContain(locale)
    }
  })
})

describe('applyDocumentLocale', () => {
  it('is a no-op without a document', () => {
    expect(typeof document).toBe('undefined')
    expect(() => applyDocumentLocale('ar')).not.toThrow()
  })
})
