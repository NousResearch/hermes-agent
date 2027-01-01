import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

// The touch strip's geometry is a media-query layout the DOM cannot report, and a regression there
// covers the last Group chats row with the sash (HADESK-1546). Read the stylesheet instead, the way
// the other redesign stylesheet invariants do.
const CSS = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')
  .trim()
const TOUCH = '@media (hover: none), (pointer: coarse)'
const STRIP = ".portal-sidebar [data-slot='group-chats-section'][data-open='true']"

/** The body of the first block whose prelude is `prelude`, whitespace already collapsed. */
function blockOf(css: string, prelude: string) {
  const start = css.indexOf(`${prelude} {`)

  expect(start, `no ${prelude} block`).toBeGreaterThanOrEqual(0)

  let depth = 0

  for (let index = css.indexOf('{', start); index < css.length; index++) {
    depth += css[index] === '{' ? 1 : css[index] === '}' ? -1 : 0

    if (depth === 0) {
      return css.slice(css.indexOf('{', start) + 1, index)
    }
  }

  throw new Error(`unclosed ${prelude}`)
}

it('reserves the sash strip under every open Group chats, not only beside an open Pinned', () => {
  const touch = blockOf(CSS, TOUCH)

  // Touch puts the sash on the section's own bottom edge; the reservation must cover the row above
  // it whether Pinned is open, collapsed, or an empty shelf.
  expect(touch).toContain(
    `${STRIP} { min-height: calc(var(--portal-section-floor) + var(--portal-touch-target)); padding-block-end: var(--portal-touch-target); }`
  )
  expect(touch).not.toContain(`pinned-section'][data-open='true'] ~ ${STRIP}`)
})
