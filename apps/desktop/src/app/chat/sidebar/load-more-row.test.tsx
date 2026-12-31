import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SIDEBAR_CSS = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(selector: string) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = SIDEBAR_CSS.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start).toBeGreaterThan(-1)

  const open = SIDEBAR_CSS.indexOf('{', start)

  return SIDEBAR_CSS.slice(open + 1, SIDEBAR_CSS.indexOf('}', open))
}

describe('sidebar pagination layout', () => {
  it('never lets a fold row button grow in the sidebar’s flex column', () => {
    const more = ruleBody('.portal-session-more')

    expect(more).toMatch(/(^|\n)\s*flex:\s*none;/)
    expect(more).not.toMatch(/(^|\n)\s*flex:\s*1;/)
  })

  it('keeps an expanded Show more | Show less in flow, so it never paints over a chat row', () => {
    for (const selector of ['.portal-session-more-row', ".portal-session-more-row[data-expanded='true']"]) {
      const body = ruleBody(selector)

      expect(body).not.toMatch(/position:\s*sticky/)
      expect(body).not.toMatch(/(^|\n)\s*bottom:/)
      expect(body).not.toMatch(/z-index/)
    }
  })

  it('HADESK-238: keeps .portal-agent-sessions visible when an expanded agent has only collapsed projects', () => {
    expect(SIDEBAR_CSS).not.toMatch(/\.portal-agent-sessions:not\(:has\(\[data-session-key\]\)\)/)
    expect(
      ruleBody(".portal-agent-sessions:not(:has([data-session-key], [data-slot='portal-project-group']))")
    ).toMatch(/display:\s*none;/)
  })
})
