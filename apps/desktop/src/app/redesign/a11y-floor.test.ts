// @vitest-environment node
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

// HADESK-322: the redesign's accessibility floor. Every value here is read from the shipped CSS, so a
// later edit that shrinks a target, a label or drops the shared ring fails this suite.

const SRC = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
const TOKENS_DIR = join(SRC, 'app/redesign/tokens')

const stripComments = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, '')
const read = (path: string) => stripComments(readFileSync(join(SRC, path), 'utf8'))

/** Root-level custom properties of every token file (first definition wins: base blocks lead). */
function tokenTable(): Map<string, string> {
  const table = new Map<string, string>()

  for (const file of readdirSync(TOKENS_DIR).filter(name => name.endsWith('.css'))) {
    const css = stripComments(readFileSync(join(TOKENS_DIR, file), 'utf8'))

    for (const match of css.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
      if (!table.has(match[1])) {
        table.set(match[1], match[2].trim())
      }
    }
  }

  return table
}

const TOKENS = tokenTable()

/** A length in CSS px: a rem/px literal, or a var() chain that ends in one. */
function px(value: string, depth = 0): number | null {
  const trimmed = value.trim()
  const literal = /^(-?[\d.]+)(rem|px)$/.exec(trimmed)

  if (literal) {
    return Number(literal[1]) * (literal[2] === 'rem' ? 16 : 1)
  }

  const reference = /^var\((--[\w-]+)\)$/.exec(trimmed)

  if (reference && depth < 8) {
    const next = TOKENS.get(reference[1])

    return next === undefined ? null : px(next, depth + 1)
  }

  return null
}

/** The declarations of the rule whose selector list is exactly `selector` (whitespace-insensitive). */
function declarations(css: string, selector: string): Map<string, string> {
  const want = selector.replace(/\s+/g, ' ').trim()

  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (match[1].replace(/\s+/g, ' ').trim() === want) {
      const out = new Map<string, string>()

      for (const decl of match[2].matchAll(/([\w-]+)\s*:\s*([^;]+);/g)) {
        out.set(decl[1], decl[2].trim())
      }

      return out
    }
  }

  throw new Error(`No rule for ${selector}`)
}

const MIN_TARGET_PX = 24
const MIN_LABEL_PX = 11

const LOGICAL = { height: 'block-size', width: 'inline-size' } as const

/** One side of a rule's box: the largest of its physical/logical size and min-size declarations. */
function targetSide(decls: Map<string, string>, axis: 'height' | 'width'): number | null {
  const names = [axis, `min-${axis}`, LOGICAL[axis], `min-${LOGICAL[axis]}`]

  const values = names
    .map(name => decls.get(name))
    .filter((value): value is string => value !== undefined)
    .map(value => px(value))
    .filter((value): value is number => value !== null)

  return values.length ? Math.max(...values) : null
}

describe('HADESK-322 redesign click targets', () => {
  const cases: { file: string; selector: string; axes: ('height' | 'width')[] }[] = [
    {
      file: 'app/chat/sidebar/portal/portal-sidebar.css',
      selector: '.portal-sidebar .portal-section-action',
      axes: ['width', 'height']
    },
    {
      file: 'app/chat/sidebar/portal/portal-sidebar.css',
      selector: '.portal-sidebar :is(.portal-agent-collapse, .portal-agent-new, .portal-agent-menu-trigger)',
      axes: ['width', 'height']
    },
    {
      file: 'app/redesign/portal-shell.css',
      selector: ":root[data-shell='portal'] .portal-tab-overflow-close",
      axes: ['width', 'height']
    },
    {
      file: 'app/capabilities/connectors/redesign/connections.css',
      selector: ":root[data-shell='portal'] .conn-search-clear",
      axes: ['width', 'height']
    },
    {
      file: 'app/capabilities/connectors/redesign/connections.css',
      selector: ":root[data-shell='portal'] .conn-filter-clear",
      axes: ['height']
    },
    {
      file: 'app/capabilities/connectors/redesign/connections.css',
      selector: ":root[data-shell='portal'] .conn-chips-clear",
      axes: ['height']
    },
    {
      file: 'app/capabilities/connectors/redesign/connections.css',
      selector:
        ":root[data-shell='portal'] .conn-cta-btn, :root[data-shell='portal'] :is(button, a)[data-size][data-variant][data-variant='secondary'].conn-cta-btn",
      axes: ['height']
    },
    {
      file: 'app/capabilities/connectors/redesign/connections-sheet.css',
      selector: ":root[data-shell='portal'] .conn-sheet-actions :is(button, a)[data-size][data-variant]",
      axes: ['height']
    }
  ]

  it.each(cases)('$selector is at least 24px', ({ axes, file, selector }) => {
    const decls = declarations(read(file), selector)

    for (const axis of axes) {
      const side = targetSide(decls, axis)

      expect(side, `${selector} ${axis}`).not.toBeNull()
      expect(side!, `${selector} ${axis}`).toBeGreaterThanOrEqual(MIN_TARGET_PX)
    }
  })

  it('stretches .portal-session-open to fill its 30-40px sidebar row', () => {
    const decls = declarations(read('app/chat/sidebar/portal/portal-sidebar.css'), '.portal-session-open')

    expect(decls.get('align-self')).toBe('stretch')
  })

  it('names the floor once, as a token', () => {
    expect(px('var(--portal-target-min)')).toBe(MIN_TARGET_PX)
  })

  it('keeps the global nav search button at 28px on touch and extends its hit area instead', () => {
    const controls = read('app/redesign/portal-controls.css')
    const touch = "html[data-hermes-desktop-host='browser'][data-shell='portal']"
    const expanded = `${touch} [data-slot='global-nav'][data-expanded='true'] .portal-nav-search-btn`

    // A 44px box takes the width "Hermes Agent" needs in the 200px header and outgrows the collapsed rail.
    const minHeight = declarations(
      controls,
      `${touch} :is(#root, body > :not(#root)) :is( :is(button, a)[data-size][data-variant]:not([data-variant='link'], [data-variant='grip'], .portal-nav-search-btn), [data-slot='select-trigger'], [role='tab'] )`
    )
    const minWidth = declarations(
      controls,
      `${touch} :is(button, a)[data-size^='icon'][data-variant]:not([data-variant='grip'], .portal-nav-search-btn)`
    )

    expect(minHeight.get('min-height')).toBe('var(--portal-touch-target)')
    expect(minWidth.get('min-width')).toBe('var(--portal-touch-target)')

    const box = declarations(controls, expanded)
    const hit = declarations(controls, `${expanded}::after`)

    expect(box.get('position')).toBe('relative')
    expect(box.get('overflow')).toBe('visible')
    expect(hit.get('position')).toBe('absolute')
    expect(hit.get('inset')).toBe('min(0px, calc((100% - var(--portal-touch-target)) / 2))')

    // Collapsed or mid-drag the button is hidden and must not take taps.
    const hidden = declarations(
      read('app/redesign/portal-shell.css'),
      ":root[data-shell='portal'] .portal-nav-search-btn[aria-hidden='true']"
    )

    expect(hidden.get('pointer-events')).toBe('none')
  })
})

describe('HADESK-322 redesign label floor', () => {
  it('keeps every text-size token at or above 11px', () => {
    const textSizes = [...TOKENS.keys()].filter(name =>
      /^--portal-(type-[\w-]+-size|sidebar-caption|settings-row-label-size)$/.test(name)
    )

    expect(textSizes).toContain('--portal-sidebar-caption')

    for (const name of textSizes) {
      const size = px(`var(${name})`)

      if (size !== null) {
        expect(size, name).toBeGreaterThanOrEqual(MIN_LABEL_PX)
      }
    }
  })
})

describe('HADESK-322 one focus ring for every redesign control', () => {
  const controls = readFileSync(join(SRC, 'app/redesign/portal-controls.css'), 'utf8')

  /** The body of the first `@layer base { … }` block that mentions :focus-visible. */
  function baseLayerFocusRule(): string | null {
    const css = stripComments(controls)

    for (const match of css.matchAll(/@layer\s+base\s*\{/g)) {
      let depth = 0

      for (let index = match.index + match[0].length - 1; index < css.length; index += 1) {
        if (css[index] === '{') {
          depth += 1
        } else if (css[index] === '}' && (depth -= 1) === 0) {
          const body = css.slice(match.index + match[0].length, index)

          if (body.includes(':focus-visible')) {
            return body
          }

          break
        }
      }
    }

    return null
  }

  it('gives plain buttons and links the brand ring from the base layer, under any utility', () => {
    const body = baseLayerFocusRule()

    expect(body, 'a @layer base :focus-visible fallback in portal-controls.css').not.toBeNull()
    expect(body).toMatch(/:root\[data-shell='portal'\]/)
    expect(body).toMatch(/\bbutton\b/)
    expect(body).toMatch(/a\[href\]/)
    expect(body).toMatch(/outline:\s*var\(--portal-focus-ring-width\)\s+solid\s+var\(--portal-focus-ring-color\)/)
    expect(body).toMatch(/outline-offset:\s*var\(--portal-focus-ring-offset\)/)
  })

  it('leaves the Agents page "Open in Settings" link without a private ring of its own', () => {
    // It inherits the shared fallback above instead of the browser's default ring.
    const agentCss = read('app/agent-settings/agent-settings.css')

    expect(agentCss).toContain('.agent-directory-settings-link {')
    expect(agentCss).not.toMatch(/\.agent-directory-settings-link:focus-visible/)
  })
})
