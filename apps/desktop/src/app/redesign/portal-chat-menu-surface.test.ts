import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

// The redesign's stylesheets load in the classic shell too, so a menu rule that is not scoped to the
// portal shell restyles classic's menus.

const ROOT = ":root[data-shell='portal']"

const MENU_SLOTS = [
  'dropdown-menu-content',
  'dropdown-menu-sub-content',
  'context-menu-content',
  'context-menu-sub-content'
]

/** Every style rule's selector (top level or inside an at-rule), comments stripped. */
const selectors = (css: string) =>
  [...css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/(?<=^|[{}])\s*([^{}@]+?)\s*\{[^{}]*\}/g)].map(match =>
    match[1]!.replace(/\s+/g, ' ').trim()
  )

it('gates every rule that touches a menu surface on the portal shell', () => {
  const menuSelectors = selectors(readFileSync(resolve(__dirname, 'portal-floating.css'), 'utf8')).filter(selector =>
    MENU_SLOTS.some(slot => selector.includes(`[data-slot='${slot}']`))
  )

  expect(menuSelectors.length).toBeGreaterThan(0)

  for (const selector of menuSelectors) {
    expect(selector).toContain(ROOT)
  }
})
