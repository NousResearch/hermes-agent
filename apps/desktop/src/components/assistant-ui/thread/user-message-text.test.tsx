import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { referenceRe, WIRE_REFERENCE_KINDS } from '@/components/assistant-ui/reference-kinds'

import { UserMessageText } from './user-message-text'

afterEach(cleanup)

/**
 * A sent reference must render as the chip the composer showed. These cover the
 * seam where that used to break: the value's quoting is directive syntax, and a
 * surface that reads it as markdown splits one reference into two wrong things.
 */
describe('a sent reference renders as the chip the composer showed', () => {
  it('chips a backtick-quoted @url: instead of splitting it into code', () => {
    render(
      <UserMessageText text="@url:`https://github.com/NousResearch/hermes-agent/pull/74790` urls lose formatting" />
    )

    expect(screen.queryByTitle('https://github.com/NousResearch/hermes-agent/pull/74790')).not.toBeNull()
    // The whole reference is one node — no bare `@url:` text left behind.
    expect(document.body.textContent).not.toContain('@url:')
  })

  it('chips a backtick-quoted @file: path with spaces', () => {
    render(<UserMessageText text="see @file:`apps/desktop/my notes.md` please" />)

    expect(screen.queryByTitle('apps/desktop/my notes.md')).not.toBeNull()
    expect(document.body.textContent).not.toContain('@file:')
  })

  it.each([
    ['@file:`/srv/reports/Q3 plan.pdf` Please review', ['Q3 plan.pdf'], ['/srv/reports/Q3 plan.pdf']],
    ['@file:/srv/a/報告.pdf @file:/srv/b/報告.pdf compare', ['報告.pdf', '報告.pdf'], ['/srv/a/報告.pdf', '/srv/b/報告.pdf']],
    ['@file:`C:\\Team docs\\plan.docx` ok', ['plan.docx'], ['C:\\Team docs\\plan.docx']],
    ['look in @folder:/srv/reports/2026/', ['2026'], ['/srv/reports/2026/']]
  ])('shows names, not paths, for %s', (text, names, paths) => {
    const { container } = render(<UserMessageText text={text} />)
    const chips = [...container.querySelectorAll('[data-slot="aui_directive-chip"]')]

    expect(chips.map(chip => chip.textContent)).toEqual(names)
    expect(chips.map(chip => chip.getAttribute('title'))).toEqual(paths)
    expect(chips.map(chip => chip.getAttribute('data-directive-id'))).toEqual(paths)
  })

  it('labels a large-paste file as pasted content, keeping its path on hover', () => {
    const path = '/home/u/.hermes/attachments/pasted_content_2026-09-27_21-33-42-827_55e028-2.txt'

    render(<UserMessageText text={`@file:${path}`} />)

    expect(screen.getByTitle(path).textContent).toBe('Pasted content')
  })

  it('chips every kind that travels in message text', () => {
    // The guard against WIRE_REFERENCE_KINDS and the pattern's own alternation
    // drifting apart: add a kind to one and this fails until both agree.
    for (const kind of WIRE_REFERENCE_KINDS) {
      expect(`@${kind}:\`some value\``.match(referenceRe()), kind).toHaveLength(1)
    }
  })

  it('still renders a genuine code span as code', () => {
    render(<UserMessageText text="run `npm test` first" />)

    const code = document.querySelector('[data-slot="aui_user-inline-code"]')

    expect(code?.textContent).toBe('npm test')
  })

  it('renders code and a reference side by side', () => {
    render(<UserMessageText text="run `npm test` on @file:`apps/desktop/a b.ts` now" />)

    expect(document.querySelector('[data-slot="aui_user-inline-code"]')?.textContent).toBe('npm test')
    expect(screen.queryByTitle('apps/desktop/a b.ts')).not.toBeNull()
  })

  it('renders a fenced code block inside a quoted reply without leaking quote markers into the code', () => {
    render(<UserMessageText text={'> Here is code\n> ```ts\n> const x = 1\n> ```\n\nMy response'} />)

    const quote = window.document.querySelector('[data-slot="aui_user-quote"]')
    const fence = quote?.querySelector('[data-slot="aui_user-fence"]')

    expect(quote).not.toBeNull()
    expect(fence?.textContent).toBe('const x = 1\n')
    expect(fence?.textContent).not.toContain('>')
    expect(window.document.body.textContent).toContain('My response')
  })

  it('renders nested quote levels recursively', () => {
    render(<UserMessageText text={'> Outer\n> > Inner\n> >\n> > More\n\nMy response'} />)

    const quotes = window.document.querySelectorAll('[data-slot="aui_user-quote"]')

    expect(quotes).toHaveLength(2)
    expect(quotes[0]?.contains(quotes[1]!)).toBe(true)
    expect(quotes[1]?.textContent).toBe('Inner\n\nMore')
    expect(window.document.body.textContent).toContain('My response')
  })

  it('renders inline code and a directive inside a quote', () => {
    render(<UserMessageText text={'> run `npm test` on @file:`apps/desktop/a b.ts`'} />)

    const quote = window.document.querySelector('[data-slot="aui_user-quote"]')

    expect(quote?.querySelector('[data-slot="aui_user-inline-code"]')?.textContent).toBe('npm test')
    expect(quote?.querySelector('[title="apps/desktop/a b.ts"]')).not.toBeNull()
    expect(quote?.textContent).not.toContain('@file:')
  })

  it('leaves a fenced block alone', () => {
    render(<UserMessageText text={'before\n```ts\nconst x = 1\n```\nafter'} />)

    const fence = document.querySelector('[data-slot="aui_user-fence"]')

    expect(fence?.textContent).toBe('const x = 1\n')
    // #70451: a wide user fence wraps inside the bubble instead of growing a
    // horizontal scrollbar under the transcript.
    expect(fence?.className).toContain('overflow-x-hidden')
    expect(fence?.className).toContain('whitespace-pre-wrap')
    expect(fence?.className).not.toContain('overflow-x-auto')
  })
})
