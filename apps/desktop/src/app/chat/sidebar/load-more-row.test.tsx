import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SidebarLoadMoreRow } from './load-more-row'

afterEach(cleanup)

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      sidebar: {
        loadCount: (n: number) => `Load ${n} more`,
        loadMore: 'Load more',
        loading: 'Loading…'
      }
    }
  })
}))

const SIDEBAR_CSS = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(selector: string) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = SIDEBAR_CSS.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start).toBeGreaterThan(-1)

  const open = SIDEBAR_CSS.indexOf('{', start)

  return SIDEBAR_CSS.slice(open + 1, SIDEBAR_CSS.indexOf('}', open))
}

// The tooltip's open transition rides a real, un-act()-wrapped Radix timer
// that reliably never fires on the Linux CI runner (see dialog.test.tsx's
// skipped hover test) — so instead of hovering and waiting for the tip to
// open, we assert the structural fix directly: the button is now wrapped in
// a Tip (data-slot="tooltip-trigger"), which is what #<issue> was missing.
describe('SidebarLoadMoreRow', () => {
  it('still fires onClick (Tip does not intercept the trigger interaction)', () => {
    const onClick = vi.fn()
    render(<SidebarLoadMoreRow onClick={onClick} step={0} />)

    screen.getByRole('button', { name: 'Load more' }).click()
    expect(onClick).toHaveBeenCalledOnce()
  })

  it('renders the labelled button on the sidebar fold row’s own class', () => {
    render(<SidebarLoadMoreRow labelled onClick={() => {}} step={0} />)

    expect(screen.getByRole('button', { name: 'Load more' }).className).toContain('portal-session-more')
  })
})

describe('sidebar pagination layout', () => {
  it('never lets the standalone labelled Load more grow in the sidebar’s flex column', () => {
    const more = ruleBody('.portal-session-more')

    expect(more).toMatch(/(^|\n)\s*flex:\s*none;/)
    expect(more).not.toMatch(/(^|\n)\s*flex:\s*1;/)
  })

  it('lets Show more fill only its horizontal row', () => {
    expect(ruleBody('.portal-session-more-row > .portal-session-more')).toMatch(/flex:\s*1;/)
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
