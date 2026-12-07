import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, it } from 'vitest'

const HISTORY_CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'history.css'), 'utf8')
const DOCKED = ":root[data-shell='portal'] .agent-history-panel[data-slot='dialog-content'] {"

it('docks the History panels flush to the window edge without the floating dialog\u2019s shadow', () => {
  // Every redesign dialog casts the floating shadow; a docked full-bleed sheet is not floating (HADESK-556).
  const start = HISTORY_CSS.indexOf(DOCKED)

  expect(start).toBeGreaterThan(-1)
  const body = HISTORY_CSS.slice(start + DOCKED.length, HISTORY_CSS.indexOf('}', start))

  expect(body).toMatch(/(^|\n)\s*border-radius: 0;/)
  expect(body).toMatch(/(^|\n)\s*box-shadow: none;/)
})
