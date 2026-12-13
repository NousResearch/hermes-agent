/**
 * The kanban plugin's French surface. Decision T: the plugin ships a `fr` bundle
 * as its neighbour `hermes-bots` does, instead of falling back to English for
 * every key in a French desktop.
 *
 * Generic by construction: the cases walk the English bundle, so a key added to
 * `en` and forgotten in `fr` fails by name.
 */
import { describe, expect, it } from 'vitest'

import { KANBAN_LOCALES } from './i18n'

type Bundle = Record<string, unknown>

const en = KANBAN_LOCALES.en as Bundle
const fr = KANBAN_LOCALES.fr as Bundle | undefined

/** Every leaf of a bundle, as `[dotted path, value]`, in declaration order. */
const leaves = (node: Bundle, prefix = ''): [string, unknown][] =>
  Object.entries(node).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key
    return value && typeof value === 'object'
      ? leaves(value as Bundle, path)
      : ([[path, value]] as [string, unknown][])
  })

const at = (bundle: Bundle | undefined, path: string): unknown =>
  path.split('.').reduce<unknown>((node, part) => (node as Bundle | undefined)?.[part], bundle)

const render = (leaf: unknown, args: unknown[]): string =>
  typeof leaf === 'function' ? (leaf as (...a: unknown[]) => string)(...args) : String(leaf)

describe('kanban plugin: the French bundle', () => {
  it('is registered next to the other locales', () => {
    expect(fr, 'KANBAN_LOCALES must register a fr bundle').toBeDefined()
  })

  it('covers every leaf of the English bundle with a non-empty value', () => {
    for (const [path, english] of leaves(en)) {
      const value = at(fr, path)
      expect(value, `fr must define "${path}"`).toBeDefined()

      if (typeof english === 'function') {
        expect(typeof value, `fr."${path}" must be a function, as in en`).toBe('function')
        continue
      }

      expect(typeof value, `fr."${path}" must be a string, as in en`).toBe('string')
      expect(String(value).trim().length, `fr."${path}" must not be empty`).toBeGreaterThan(0)
    }
  })

  it('renders every function leaf with the English parameters', () => {
    for (const [path, english] of leaves(en)) {
      if (typeof english !== 'function') {
        continue
      }

      const french = at(fr, path)
      expect(typeof french, `fr."${path}" must be a function, as in en`).toBe('function')

      const args = Array.from({ length: english.length }, () => 'X')
      expect(
        (french as (...a: unknown[]) => string).length,
        `fr."${path}" must take the ${english.length} parameters of en`
      ).toBe(english.length)
      expect(
        render(french, args).trim().length,
        `fr."${path}" must render text when called like en with ${JSON.stringify(args)}`
      ).toBeGreaterThan(0)
    }
  })
})

// The six rows of the Settings keybind panel (`plugin.tsx` reads their labels
// from `ctx.i18n.t`) and the five labels of the navigation band.
const SHORTCUT_LABELS = [
  'newTaskCommand',
  'dependencyPinShortcutLabel',
  'dependencyScopeShortcutLabel',
  'dependencyReturnShortcutLabel',
  'dependencyPreviousShortcutLabel',
  'dependencyNextShortcutLabel'
] as const

const BAND_LABELS = [
  'dependencyNavGroupLabel',
  'dependencyNavPrevLabel',
  'dependencyNavNextLabel',
  'dependencyNavTotalTip',
  'dependencyNavPositionTip'
] as const

// Terms a French and an English reader read identically. Empty today: add a
// path here with its reason rather than dropping its assertion.
const SAME_IN_BOTH_LANGUAGES: readonly string[] = []

describe('kanban plugin: the French text is French', () => {
  for (const path of [...SHORTCUT_LABELS, ...BAND_LABELS]) {
    if (SAME_IN_BOTH_LANGUAGES.includes(path)) {
      continue
    }

    it(`"${path}" is not the English text`, () => {
      const english = at(en, path)
      expect(english, `en must still define "${path}"`).toBeDefined()

      const french = at(fr, path)
      expect(french, `fr must define "${path}"`).toBeDefined()

      const args = typeof english === 'function' ? Array.from({ length: english.length }, () => 'X') : []
      const frenchText = render(french, args).trim()

      expect(frenchText.length, `fr."${path}" must not be empty`).toBeGreaterThan(0)
      expect(frenchText, `fr."${path}" must be French, not the English text`).not.toBe(render(english, args))
    })
  }
})
