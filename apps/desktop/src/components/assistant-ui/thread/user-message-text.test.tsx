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

describe('a sent message with quotes', () => {
  const quotes = (container: HTMLElement) =>
    Array.from(container.querySelectorAll('[data-slot="aui_user-quote"]')).map(q =>
      Array.from(q.children).map(line => line.textContent)
    )

  const fences = (container: HTMLElement) =>
    Array.from(container.querySelectorAll('[data-slot="aui_user-fence"]')).map(f => f.textContent)

  const order = (container: HTMLElement) =>
    Array.from(container.querySelector('[data-slot="aui_user-message-text"]')!.children).map(el =>
      el.getAttribute('data-slot') === 'aui_user-quote' ? 'quote' : el.getAttribute('data-slot') === 'aui_user-fence' ? 'fence' : 'text'
    )

  it('shows a lone ">" the user typed, and one between ordinary lines', () => {
    const lone = render(<UserMessageText text=">" />)

    expect(lone.container.textContent).toBe('>')
    expect(quotes(lone.container)).toEqual([])
    cleanup()

    const between = render(<UserMessageText text={'before\n>\nafter'} />)

    expect(between.container.textContent).toContain('>')
    expect(quotes(between.container)).toEqual([])
  })

  it('keeps a blank line inside one quote, with height', () => {
    const { container } = render(<UserMessageText text={'> a\n>\n> b'} />)

    expect(quotes(container)).toEqual([['a', '', 'b']])
    expect(container.querySelectorAll('[data-slot="aui_user-quote"] > span')[1].className).toContain('min-h-lh')
  })

  it('keeps a replied-to code fence inside its quote, then the comment', () => {
    const { container } = render(<UserMessageText text={'> ```js\n> foo()\n> ```\n\ncomment'} />)

    expect(quotes(container)).toEqual([['```js', 'foo()', '```']])
    expect(fences(container)).toEqual([])
    expect(order(container)).toEqual(['quote', 'text'])
    expect(container.textContent).toContain('comment')
  })

  it('lets a real top-level fence own its "> " lines', () => {
    const { container } = render(<UserMessageText text={'look:\n```md\n> not a quote\n```\nok'} />)

    expect(quotes(container)).toEqual([])
    expect(fences(container)).toEqual(['> not a quote\n'])
  })

  it('handles a quoted fence, a comment, a real fence and a stacked second quote in order', () => {
    const text = '> ```js\n> foo()\n> ```\n\nmy take\n\n```py\n> x\n```\n\n> second\n\nmore'
    const { container } = render(<UserMessageText text={text} />)

    expect(order(container)).toEqual(['quote', 'text', 'fence', 'quote', 'text'])
    expect(quotes(container)).toEqual([['```js', 'foo()', '```'], ['second']])
    expect(fences(container)).toEqual(['> x\n'])
  })
})
