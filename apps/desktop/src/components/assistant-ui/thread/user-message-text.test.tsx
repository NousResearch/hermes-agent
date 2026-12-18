import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { referenceRe, WIRE_REFERENCE_KINDS } from '@/components/assistant-ui/reference-kinds'

import { splitQuotes, UserMessageText } from './user-message-text'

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

describe('quote-replies render as quote blocks', () => {
  it('splits a quote from the reply typed under it', () => {
    expect(splitQuotes('> the plan\n> is good\n\nwhy step 2?')).toEqual([
      { kind: 'quote', text: 'the plan\nis good' },
      { kind: 'prose', text: 'why step 2?' }
    ])
  })

  it('leaves text without quotes as one prose block', () => {
    expect(splitQuotes('a\n\nb')).toEqual([{ kind: 'prose', text: 'a\n\nb' }])
  })

  it('keeps a > line inside an unquoted code fence as code', () => {
    expect(splitQuotes('```sh\necho hi > out.txt\n```')).toEqual([
      { kind: 'prose', text: '```sh\necho hi > out.txt\n```' }
    ])
  })

  it('renders the quote in a blockquote and the reply outside it', () => {
    const { container } = render(<UserMessageText text={'> quoted answer\n\nmy follow-up'} />)

    const quote = container.querySelector('[data-slot="aui_user-quote"]')

    expect(quote?.textContent).toBe('quoted answer')
    expect(container.textContent).toContain('my follow-up')
    expect(container.textContent).not.toContain('>')
  })

  it('renders a quoted code fence as code inside the quote', () => {
    const { container } = render(<UserMessageText text={'> ```ts\n> const a = 1\n> ```\n\nwhy?'} />)

    const fence = container.querySelector('[data-slot="aui_user-quote"] [data-slot="aui_user-fence"]')

    expect(fence?.textContent).toBe('const a = 1\n')
  })

  it('nests quotes of quotes', () => {
    const { container } = render(<UserMessageText text={'> > original\n> reply\n\nmine'} />)

    expect(container.querySelectorAll('[data-slot="aui_user-quote"]')).toHaveLength(2)
  })
})
