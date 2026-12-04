// HADESK-336: the tab-tools row must never slice its controls. `overflow: hidden` on the sticky
// controls cut `···`/Install from Git mid-glyph once the search, Filters, Sort, actions and the
// scope selector together outgrew the row, and clipped the search box's focus ring vertically.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const here = dirname(fileURLToPath(import.meta.url))

const STYLESHEETS = [
  readFileSync(join(here, 'redesign/portal-page-header.css'), 'utf8'),
  readFileSync(join(here, 'page-search-shell.css'), 'utf8')
]

interface CssRule {
  declarations: string
  selector: string
}

/**
 * Every declaration block, including rules nested in `@container`/`@media`. A first-match lookup
 * would miss a later duplicate or a narrow-width override re-introducing a clipping rule.
 */
const RULES: CssRule[] = STYLESHEETS.flatMap(css =>
  [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(match => ({
    declarations: match[2] ?? '',
    selector: (match[1] ?? '').trim()
  }))
)

const rulesFor = (fragment: string) => RULES.filter(rule => rule.selector.includes(fragment))

describe('sticky controls never clip (HADESK-336)', () => {
  it('never hides overflow on any block styling a sticky row or its controls', () => {
    const sticky = RULES.filter(
      ({ selector }) =>
        selector.includes('.portal-page-sticky-row') || selector.includes('.portal-page-sticky-controls')
    )

    expect(sticky.length).toBeGreaterThan(0)

    for (const { declarations, selector } of sticky) {
      expect(declarations, selector).not.toContain('overflow: hidden')
    }

    // The shared controls rule still opts out explicitly, so a later `overflow` shorthand can't
    // silently restore clipping.
    expect(
      sticky.some(
        ({ declarations, selector }) =>
          selector.includes('.portal-page-sticky-controls') && declarations.includes('overflow: visible')
      )
    ).toBe(true)
  })

  it('wraps the second row and its controls instead of clipping', () => {
    for (const selector of ['.portal-page-sticky-row-secondary', '.portal-page-sticky-controls-secondary']) {
      const matches = rulesFor(selector)

      expect(matches.length, `${selector} is declared`).toBeGreaterThan(0)

      for (const { declarations, selector: block } of matches) {
        expect(declarations, block).not.toContain('flex-wrap: nowrap')
      }

      expect(matches.some(({ declarations }) => declarations.includes('flex-wrap: wrap'))).toBe(true)
    }
  })

  it('starts the second row’s search at the row’s leading edge', () => {
    const search = rulesFor('.capability-search-v2')

    expect(search.length).toBeGreaterThan(0)
    expect(search.some(({ declarations }) => declarations.includes('justify-content: flex-start'))).toBe(true)
  })
})
