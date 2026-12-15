// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

/**
 * Compact spacing (Settings › Appearance › Spacing) reaches every list surface, and the default
 * spacing keeps every row exactly as it was. The rows read their geometry from tokens/space.css, so
 * this resolves each row's declaration against the default and the Compact token sets and compares
 * the result with the row's original (comfortable) size.
 */

const SRC = resolve(process.cwd(), 'src')
const read = (path: string) => readFileSync(resolve(SRC, path), 'utf8')

const ROOT_SELECTOR = ":root[data-shell='portal']"
const COMPACT_SELECTOR = ":root[data-shell='portal'][data-portal-density='compact']"
const ROOT_PX = 16

const normalize = (text: string) =>
  text
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\s+/g, ' ')
    .trim()

/** The sheet without its at-rule blocks (@media and the like): only rules that always apply. */
function withoutAtRules(css: string): string {
  let out = ''
  let i = 0

  while (i < css.length) {
    const at = css.indexOf('@', i)

    if (at < 0) {
      return out + css.slice(i)
    }

    out += css.slice(i, at)
    const semicolon = css.indexOf(';', at)
    let j = css.indexOf('{', at)

    // A block-less at-rule (@import, @layer a, b;) ends at its semicolon.
    if (semicolon >= 0 && (j < 0 || semicolon < j)) {
      i = semicolon + 1

      continue
    }

    let depth = 0

    for (; j < css.length; j++) {
      depth += css[j] === '{' ? 1 : css[j] === '}' ? -1 : 0

      if (depth === 0) {
        break
      }
    }

    i = j + 1
  }

  return out
}

/** Every top-level rule of a sheet outside at-rules: its normalized prelude and body. */
function rules(css: string): { body: string; prelude: string }[] {
  const out: { body: string; prelude: string }[] = []

  for (const match of withoutAtRules(css.replace(/\/\*[\s\S]*?\*\//g, '')).matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    out.push({ body: match[2] ?? '', prelude: normalize(match[1] ?? '') })
  }

  return out
}

function declarations(body: string): Map<string, string> {
  const out = new Map<string, string>()

  for (const part of body.split(';')) {
    const colon = part.indexOf(':')

    if (colon > 0) {
      out.set(part.slice(0, colon).trim(), normalize(part.slice(colon + 1)))
    }
  }

  return out
}

/** The one top-level rule whose prelude is exactly `selector` (every one, merged in order). */
function tokenBlock(css: string, selector: string): Map<string, string> {
  const merged = new Map<string, string>()
  const blocks = rules(css).filter(rule => rule.prelude === selector)

  for (const block of blocks) {
    for (const [prop, value] of declarations(block.body)) {
      merged.set(prop, value)
    }
  }

  return merged
}

function declaration(path: string, preludeIncludes: string[], prop: string, preludeExcludes: string[] = []): string {
  const matches = rules(read(path)).filter(
    rule =>
      preludeIncludes.every(part => rule.prelude.includes(part)) &&
      !preludeExcludes.some(part => rule.prelude.includes(part)) &&
      declarations(rule.body).has(prop)
  )

  expect(matches, `${path} › ${preludeIncludes.join(' ')} › ${prop}`).toHaveLength(1)

  return declarations(matches[0]!.body).get(prop)!
}

/** The first space-separated component of a value outside parentheses (a shorthand's block side). */
function firstComponent(value: string): string {
  let depth = 0

  for (let i = 0; i < value.length; i++) {
    const ch = value[i]
    depth += ch === '(' ? 1 : ch === ')' ? -1 : 0

    if (ch === ' ' && depth === 0) {
      return value.slice(0, i)
    }
  }

  return value
}

type Quantity = { px: number; unitless: boolean }

/** Resolves var(--…) against `tokens` and evaluates the calc() arithmetic to CSS pixels. */
function resolvePx(value: string, tokens: Map<string, string>, depth = 0): number {
  if (depth > 8) {
    throw new Error(`token cycle in ${value}`)
  }

  const substituted = value.replace(/var\((--[\w-]+)(?:,\s*([^()]+))?\)/g, (_, name: string, fallback?: string) => {
    const token = tokens.get(name) ?? fallback?.trim()

    if (token === undefined) {
      throw new Error(`undefined token ${name}`)
    }

    return `(${resolvePx(token, tokens, depth + 1)}px)`
  })

  const source = substituted.replace(/calc\(/g, '(')
  const tokensList = source.match(/-?\d*\.?\d+(?:px|rem)?|[()+*/]|-(?=\s)/g) ?? []
  let index = 0

  const peek = () => tokensList[index]
  const next = () => tokensList[index++]

  function primary(): Quantity {
    const token = next()

    if (token === '(') {
      const inner = sum()
      next()

      return inner
    }

    if (!token) {
      throw new Error(`unexpected end of ${value}`)
    }

    const number = Number.parseFloat(token)

    if (token.endsWith('rem')) {
      return { px: number * ROOT_PX, unitless: false }
    }

    if (token.endsWith('px')) {
      return { px: number, unitless: false }
    }

    return { px: number, unitless: true }
  }

  function product(): Quantity {
    let left = primary()

    while (peek() === '*' || peek() === '/') {
      const op = next()
      const right = primary()
      const px = op === '*' ? left.px * right.px : left.px / right.px
      left = { px, unitless: left.unitless && right.unitless }
    }

    return left
  }

  function sum(): Quantity {
    let left = product()

    while (peek() === '+' || peek() === '-') {
      const op = next()
      const right = product()
      left = { px: op === '+' ? left.px + right.px : left.px - right.px, unitless: false }
    }

    return left
  }

  return sum().px
}

const space = read('app/redesign/tokens/space.css')
const defaultTokens = tokenBlock(space, ROOT_SELECTOR)
const compactTokens = new Map([...defaultTokens, ...tokenBlock(space, COMPACT_SELECTOR)])

/**
 * Every list row Compact spacing tightens: the file, the rule, the property and its comfortable
 * size in CSS pixels on dfd4cd3c7c27 (block side only for padding shorthands).
 */
const LIST_ROWS: {
  exclude?: string[]
  file: string
  label: string
  original: number
  prop: string
  rule: string[]
}[] = [
  {
    file: 'app/redesign/portal-floating.css',
    label: 'menu rows (dropdown, context, select, command)',
    original: 32,
    prop: 'min-height',
    rule: [":root[data-shell='portal'] :is( [data-slot='dropdown-menu-item'],", "[data-slot='command-item'] )"],
    exclude: ['html[', ':is([data-highlighted]', '[data-selected=']
  },
  {
    file: 'app/redesign/portal-floating.css',
    label: 'model picker menu rows',
    original: 36,
    prop: 'min-height',
    rule: ["[data-slot='dropdown-menu-content']:has([data-slot='model-picker-filter-bar'])"]
  },
  {
    file: 'app/redesign/portal-pages.css',
    label: 'page panel rows (Agents, Routines, Capabilities side lists)',
    original: 40,
    prop: 'min-height',
    rule: ['.page-sidebar-row'],
    exclude: ['html[', ':hover', '>', '[aria-current']
  },
  {
    file: 'app/redesign/portal-pages.css',
    label: 'page panel rows padding',
    original: 8,
    prop: 'padding',
    rule: ['.page-sidebar-row'],
    exclude: ['html[', ':hover', '>', '[aria-current']
  },
  {
    file: 'app/redesign/overview-pane.css',
    label: 'Overview side panel rows',
    original: 36,
    prop: '--overview-row-height',
    rule: ['.portal-overview'],
    exclude: ['.portal-overview-', '[data-', ':']
  },
  {
    file: 'app/chat/items/chat-items.css',
    label: 'Items side panel rows',
    original: 8,
    prop: 'padding',
    rule: ['.chat-items-row'],
    exclude: [':', '-row-']
  },
  {
    file: 'app/settings/global-overviews.css',
    label: 'Settings home rows',
    original: 56,
    prop: 'min-height',
    rule: ['.settings-home-row'],
    exclude: ['-row-', ':']
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent overview rows',
    original: 56,
    prop: 'min-height',
    rule: ['.agent-overview-row'],
    exclude: ['[data-two-line]', '+', ':', '>', '-row-', ',']
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent overview two-line rows',
    original: 62,
    prop: 'min-height',
    rule: ['.agent-overview-row[data-two-line]']
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent collection rows',
    original: 62,
    prop: 'min-height',
    rule: ['.agent-collection-row'],
    exclude: ['+', ':', '-row-']
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent collection rows padding',
    original: 12,
    prop: 'padding',
    rule: ['.agent-collection-row'],
    exclude: ['+', ':', '-row-']
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent overview menu rows',
    original: 44,
    prop: 'min-height',
    rule: [".agent-overview-menu [data-slot='dropdown-menu-item']"]
  },
  {
    file: 'app/agent-settings/agent-settings.css',
    label: 'Agent overview menu rows padding',
    original: 8,
    prop: 'padding',
    rule: [".agent-overview-menu [data-slot='dropdown-menu-item']"]
  }
]

/** Rows whose block padding is the shared row pad: they tighten with it. */
const ROW_PAD_READERS: { file: string; prop: string; rule: string[]; exclude?: string[] }[] = [
  { file: 'app/routines/routines.css', prop: 'padding', rule: ['.routines-row'], exclude: ['+', ':', '-row-'] },
  { file: 'app/library/library.css', prop: 'padding', rule: ['.library-table td'] },
  {
    file: 'app/capabilities/ui/page.css',
    prop: 'padding',
    rule: ['.agent-capability-row'],
    exclude: ['+', ':', '-row-']
  },
  {
    file: 'app/capabilities/connectors/redesign/connections.css',
    prop: 'padding',
    rule: ['.conn-app-row'],
    exclude: ['.msg-app-row', '+', ':hover', '-row-', ':focus']
  },
  {
    file: 'app/settings/global-overviews.css',
    prop: 'padding-block',
    rule: ['.global-settings-link-row'],
    exclude: ['+', ':', '-row-', '.settings-home-row']
  },
  {
    file: 'app/agent-settings/settings-editor.css',
    prop: 'padding-block',
    rule: [".agent-settings-group [data-slot='settings-row'] > div"]
  }
]

describe('Compact spacing reaches every list', () => {
  it('tightens contributed detail rows without placing their actions outside the row', () => {
    const file = 'app/chat/sidebar/portal/portal-sidebar.css'
    const selector = ".portal-session-item:has([data-slot='session-subline'])"
    const item = tokenBlock(read(file), selector)
    const line = declaration(file, [".portal-session-row > [data-slot='session-subline']"], 'line-height')
    const pad = declaration(file, [".portal-session-row:has(> [data-slot='session-subline'])"], 'padding-block')
    const top = declaration(file, [`${selector} > .portal-row-action`], 'top')
    const height = declaration(file, ['.portal-sidebar .portal-row-action'], 'height')
    const sidebar = tokenBlock(read('app/redesign/tokens/sidebar.css'), ROOT_SELECTOR)

    for (const [density, expectedInset, expectedLine] of [
      [defaultTokens, 6, 20],
      [compactTokens, 4, 16]
    ] as const) {
      const tokens = new Map([...density, ...sidebar, ...item])
      const inset = resolvePx(pad, tokens)
      const center = resolvePx(top, tokens)

      expect(inset).toBe(expectedInset)
      expect(resolvePx(line, tokens)).toBe(expectedLine)
      expect(center).toBe(inset + resolvePx('var(--portal-sidebar-row-line)', tokens) / 2)
      expect(center).toBeGreaterThanOrEqual(resolvePx(height, tokens) / 2)
    }
  })

  it('keeps the default row tokens exactly as they were', () => {
    expect(defaultTokens.get('--portal-row-panel')).toBe('2.5rem')
    expect(defaultTokens.get('--portal-row-chrome')).toBe('1.875rem')
    expect(defaultTokens.get('--portal-settings-row-pad')).toBe('0.75rem')
    expect(defaultTokens.get('--portal-page-tab-height')).toBe('2rem')
    // The list trim is nothing at the default, so every row that subtracts it keeps its size.
    expect(resolvePx('var(--portal-row-trim)', defaultTokens)).toBe(0)
  })

  it('tightens the shared list rhythm under Compact', () => {
    expect(resolvePx('var(--portal-row-trim)', compactTokens)).toBe(4)
    expect(resolvePx('var(--portal-settings-row-pad)', compactTokens)).toBe(8)
    expect(resolvePx('var(--portal-row-panel)', compactTokens)).toBe(32)
  })

  it('leaves shell chrome rows (rail, band, status bar) out of Compact', () => {
    const compactOnly = tokenBlock(space, COMPACT_SELECTOR)

    for (const name of compactOnly.keys()) {
      expect(name).not.toMatch(/^--portal-(rail|developer-rail|status-bar|chat-bar|row-chrome|band|notice-strip)/)
    }
  })

  it('reads the trim with a zero fallback, so a row outside the portal shell keeps its size', () => {
    for (const file of new Set(LIST_ROWS.map(row => row.file))) {
      const reads = read(file).match(/var\(--portal-row-trim[^)]*\)/g) ?? []

      expect(reads.length, file).toBeGreaterThan(0)
      expect(new Set(reads), file).toEqual(new Set(['var(--portal-row-trim, 0px)']))
    }
  })

  it.each(LIST_ROWS)('$label: default stays $original px, Compact is shorter', row => {
    const raw = declaration(row.file, row.rule, row.prop, row.exclude)
    const value = row.prop === 'padding' ? firstComponent(raw) : raw

    expect(resolvePx(value, defaultTokens)).toBe(row.original)
    expect(resolvePx(value, compactTokens)).toBeLessThan(row.original)
  })

  it.each(ROW_PAD_READERS)('$file › $rule.0 pads its rows with the shared row pad', row => {
    const raw = declaration(row.file, row.rule, row.prop, row.exclude)

    expect(firstComponent(raw)).toBe('var(--portal-settings-row-pad)')
    expect(resolvePx(firstComponent(raw), defaultTokens)).toBe(12)
    expect(resolvePx(firstComponent(raw), compactTokens)).toBe(8)
  })
})

/**
 * The rows above are each read from their own rule; this checks the cascade between rules. The
 * real sheets go into a jsdom document as <style> elements, so the browser cascade (selector
 * matching and specificity) picks each declaration, and the test only resolves the winner's tokens.
 */
describe('Compact spacing in the rendered cascade', () => {
  const MENU_SHEETS = ['app/redesign/portal-floating.css', 'app/agent-settings/agent-settings.css']

  function renderMenu(compact: boolean): { generic: HTMLElement; overview: HTMLElement } {
    document.head.innerHTML = ''

    for (const path of MENU_SHEETS) {
      const style = document.createElement('style')
      // Unlayered rules only: they are the ones that beat Tailwind's layered utilities.
      style.textContent = withoutAtRules(read(path))
      document.head.append(style)
    }

    document.documentElement.setAttribute('data-shell', 'portal')
    document.documentElement.removeAttribute('data-portal-density')

    if (compact) {
      document.documentElement.setAttribute('data-portal-density', 'compact')
    }

    document.body.innerHTML = `
      <div data-slot="dropdown-menu-content"><div data-slot="dropdown-menu-item" id="generic">Rename</div></div>
      <div data-slot="dropdown-menu-content" class="agent-overview-menu">
        <div data-slot="dropdown-menu-item" id="overview">Duplicate agent</div>
      </div>`

    return {
      generic: document.getElementById('generic')!,
      overview: document.getElementById('overview')!
    }
  }

  const blockPad = (el: HTMLElement, compact: boolean) =>
    resolvePx(normalize(getComputedStyle(el).getPropertyValue('padding-block')), compact ? compactTokens : defaultTokens)

  it('trims a generic menu row from 4px to 2px block padding', () => {
    expect(blockPad(renderMenu(false).generic, false)).toBe(4)
    expect(blockPad(renderMenu(true).generic, true)).toBe(2)
  })

  it('keeps the Agent overview menu rows at 8px block padding by default and 4px under Compact', () => {
    // The shared menu row rule (portal-floating.css) must not win over the overview menu's own pad.
    expect(blockPad(renderMenu(false).overview, false)).toBe(8)
    expect(blockPad(renderMenu(true).overview, true)).toBe(4)
  })
})
