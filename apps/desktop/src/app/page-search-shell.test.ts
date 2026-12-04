// HADESK-336: the tab-tools row must never slice its controls. `overflow: hidden` on the sticky
// controls cut `···`/Install from Git mid-glyph once the search, Filters, Sort, actions and the
// scope selector together outgrew the row, and clipped the search box's focus ring vertically.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const here = dirname(fileURLToPath(import.meta.url))
const HEADER_CSS = readFileSync(join(here, 'redesign/portal-page-header.css'), 'utf8')
const SHELL_CSS = readFileSync(join(here, 'page-search-shell.css'), 'utf8')

/** The declaration block of the one rule whose selector ends in `selector {`. */
function ruleBody(css: string, selector: string): string {
  const start = css.indexOf(`${selector} {`)

  expect(start, `${selector} is declared`).toBeGreaterThanOrEqual(0)

  const end = css.indexOf('\n}', start)

  return css.slice(start, end)
}

describe('sticky controls never clip (HADESK-336)', () => {
  it('keeps the tools row unclipped, with vertical breathing room for focus rings', () => {
    const secondaryRow = ruleBody(
      HEADER_CSS,
      ":where(:root[data-shell='portal']) .portal-page-sticky-row-secondary"
    )

    expect(secondaryRow).toContain('flex-wrap: wrap')
    expect(secondaryRow).toContain('padding-block: 0.375rem')
    expect(secondaryRow).not.toContain('overflow: hidden')
  })

  it('lets the second row’s controls wrap instead of clipping', () => {
    const secondaryControls = ruleBody(
      HEADER_CSS,
      ":where(:root[data-shell='portal']) .portal-page-sticky-controls-secondary"
    )

    expect(secondaryControls).toContain('flex-wrap: wrap')
    expect(secondaryControls).not.toContain('overflow: hidden')
  })

  it('shares one non-clipping rule for every sticky bar (single and two-row pages)', () => {
    const controls = ruleBody(
      HEADER_CSS,
      ":where(:root[data-shell='portal']) .portal-page-sticky-controls"
    )

    expect(controls).toContain('overflow: visible')
    expect(controls).not.toContain('overflow: hidden')
  })

  it('starts the search at the row’s leading edge with a capped, shrinkable box', () => {
    const search = ruleBody(SHELL_CSS, ".page-redesigned .portal-page-sticky-controls .capability-search-v2")
    const field = ruleBody(
      SHELL_CSS,
      ".page-redesigned .portal-page-sticky-controls .capability-search-v2 > :first-child"
    )

    expect(search).toContain('justify-content: flex-start')
    expect(field).toContain('min-width: 8rem')
    expect(field).toContain('max-width: 24rem')
    expect(field).toContain('flex: 1 1 14rem')
  })
})
