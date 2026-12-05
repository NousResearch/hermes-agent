import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

/** jsdom applies no cascade, so the card-row contract is asserted on the source. Classic keeps its
 *  masonry lanes; these rules are what make a Portal row one height with a bottom-aligned footer. */
const cardCss = readFileSync(resolve(process.cwd(), 'src/app/capabilities/catalog/catalog.css'), 'utf8')
const discoveryCss = readFileSync(
  resolve(process.cwd(), 'src/app/capabilities/catalog/catalog-discovery.css'),
  'utf8'
)

const rule = (css: string, selector: string) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

  return css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? ''
}

it('lets a uniform grid row size every card and pin its footer to the row floor', () => {
  expect(rule(cardCss, '.catalog-grid')).toContain('grid-auto-rows: minmax(16rem, auto)')
  expect(rule(cardCss, '.catalog-grid > [data-catalog-card]')).toContain('height: 100%')
})

it('fills a bento cell even when the compact variant sizes to its content', () => {
  // The variant's own `height: auto` rules outrank the plain cell selector, so the fill rule names
  // the variant attribute: specificity (0,3,0) wins whichever way the rules are ordered.
  expect(rule(discoveryCss, '.catalog-bento > [data-catalog-card][data-catalog-variant]')).toContain(
    'height: 100%'
  )
  expect(rule(discoveryCss, '.catalog-bento > [data-catalog-card] .catalog-card-footer')).toContain(
    'margin-top: auto'
  )
})
