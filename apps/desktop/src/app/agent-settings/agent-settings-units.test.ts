import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

/** The agent pages' stylesheets state lengths in rem or through `--portal-*` tokens, so they follow
 *  the root size (the theme's base size) like the rest of the redesign. Only strokes stay in px:
 *  hairline borders, outlines and inset rings, plus the half-pixel anti-alias step of a gradient
 *  dot. Breakpoints in `@media` / `@container` preludes are not declarations and are not judged. */
const FILES = ['agent-settings.css', 'settings-editor.css'] as const

const read = (file: string) => readFileSync(resolve(process.cwd(), 'src/app/agent-settings', file), 'utf8')

const stripComments = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, '')

interface Declaration {
  prop: string
  value: string
}

const declarations = (css: string): Declaration[] =>
  [...stripComments(css).matchAll(/(?<=^|[;{])\s*(-{0,2}[a-z][a-z-]*)\s*:\s*([^;{}]+?)\s*(?=;|})/g)].map(match => ({
    prop: match[1].toLowerCase(),
    value: match[2].trim()
  }))

const PX = /(?<![\w.-])(\d*\.?\d+)px\b/g

/** Stroke widths and ring offsets: they draw lines, not space, so they stay device px. */
const isStroke = (prop: string) =>
  prop === 'outline' ||
  prop === 'outline-offset' ||
  prop === 'box-shadow' ||
  /^border(-(top|right|bottom|left|block|inline)(-(start|end))?)?(-width)?$/.test(prop)

const pxFindings = (css: string) =>
  declarations(css).flatMap(({ prop, value }) => {
    if (isStroke(prop)) {
      return []
    }

    // The gradient dot's edge: `calc(0.5rem + 0.5px)` softens the circle by half a device pixel.
    const lengths = [...value.replace(/\+\s*0\.5px/g, '').matchAll(PX)].filter(([, n]) => Number(n) !== 0)

    return lengths.length ? [`${prop}: ${value}`] : []
  })

describe.each(FILES)('%s units', file => {
  const css = read(file)

  it('states no px lengths outside strokes', () => {
    expect(pxFindings(css)).toEqual([])
  })

  it('reads font sizes, line heights and radii from tokens, never length literals', () => {
    const literal = /(?<![\w.-])\d*\.?\d+(px|rem|em)\b/

    const offenders = declarations(css).filter(
      ({ prop, value }) =>
        (prop === 'font-size' || prop === 'line-height' || /^border(-[a-z]+)*-radius$/.test(prop)) &&
        literal.test(value.replace(/var\([^)]*\)/g, ''))
    )

    expect(offenders).toEqual([])
  })
})

it('keeps hairline borders at 1px', () => {
  for (const file of FILES) {
    const borders = declarations(read(file)).filter(
      ({ prop, value }) => /^border(-(top|bottom|left|right))?$/.test(prop) && /\dpx/.test(value)
    )

    expect(borders.length).toBeGreaterThan(0)

    for (const { value } of borders) {
      expect(value).toMatch(/^1px (solid|dashed) var\(--portal-stroke-[a-z-]+\)$/)
    }
  }
})

it("pads the instructions editor's footer on the 4px scale (U20)", () => {
  const footer = stripComments(read('settings-editor.css')).match(/\.agent-settings-instructions-footer\s*\{([^}]*)\}/)

  expect(footer?.[1]).toContain('padding-block: 0.5rem;')
})

it('lays list rows on the shared settings row padding', () => {
  const css = stripComments(read('agent-settings.css'))

  for (const selector of ['.agent-overview-screen', '.agent-collection-row']) {
    const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const body = css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? ''

    expect(body).toContain('var(--portal-settings-row-pad)')
  }
})

it('seats the agent sheet below the native caption band', () => {
  const css = stripComments(read('agent-settings.css'))
  const desktop =
    /:root\[data-shell='portal'\]\[data-window-controls-end\][^{]*\.agent-sheet\[data-sheet-motion='right'\]\s*\{([^}]*)\}/.exec(
      css
    )
  const compact = /:root\[data-shell='portal'\]\[data-window-controls-end\]\s+\.agent-sheet\s*\{([^}]*)\}/.exec(css)

  // Desktop keeps the floating 5px gap under the band; compact sits flush (borderless full-bleed).
  expect(desktop?.[1]).toContain('inset-block-start: calc(var(--portal-sheet-inset-top) + 0.3125rem);')
  expect(compact?.[1]).toContain('inset-block-start: var(--portal-sheet-inset-top);')
})
