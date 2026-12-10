import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

// The redesign's "waiting on …" line rendered as broken glyphs on Windows (#163422): tw-shimmer masks
// painted text with itself, which squares its anti-aliasing. jsdom paints nothing, so this holds the
// rule that switches the mask and its sweep off for both live status rows.
const REDESIGN = readFileSync(resolve(process.cwd(), 'src/components/assistant-ui/thread/redesign.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')

const ROWS = ":root[data-shell='portal'] :is([data-slot='aui_turn-activity'], [data-slot='aui_response-loading'])"

const body = (selector: string) => REDESIGN.split(`${selector} {`)[1]?.split('}')[0] ?? ''

it('paints the live status words as plain, steady text', () => {
  expect(body(`${ROWS} .shimmer`)).toContain('-webkit-mask: none')
  expect(body(`${ROWS} .shimmer`)).toContain('animation: none')
  expect(body(`${ROWS} .shimmer`)).toContain('-webkit-text-fill-color: currentColor')
  expect(body(`${ROWS} .shimmer::before`)).toContain('content: none')
})
