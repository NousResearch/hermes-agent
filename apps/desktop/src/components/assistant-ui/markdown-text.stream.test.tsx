import type * as ReactStreamdown from '@assistant-ui/react-streamdown'
import { normalizeMathDelimiters, tailBoundedRemend } from '@assistant-ui/react-streamdown'
import { cleanup, render, waitFor } from '@testing-library/react'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

// Streaming render path contracts: what runs at urgent priority per flush, and
// that the streamed DOM is the DOM a fresh render of the same text produces.

vi.mock('@assistant-ui/react-streamdown', async importActual => {
  const actual = await importActual<typeof ReactStreamdown>()

  return {
    ...actual,
    normalizeMathDelimiters: vi.fn(actual.normalizeMathDelimiters),
    tailBoundedRemend: vi.fn(actual.tailBoundedRemend)
  }
})

vi.mock('@/lib/markdown-preprocess', async importActual => {
  const actual = await importActual<typeof MarkdownPreprocess>()

  return { ...actual, preprocessMarkdown: vi.fn(actual.preprocessMarkdown) }
})

// One remark transform per Block parse: the cost a re-rendered Block pays.
const { blockParses } = vi.hoisted(() => ({ blockParses: { count: 0, largest: 0 } }))

vi.mock('@/lib/remark-soft-breaks', async importActual => {
  const actual = await importActual<typeof RemarkSoftBreaks>()

  return {
    ...actual,
    remarkSoftBreaks: () => {
      const transform = actual.remarkSoftBreaks()

      return (tree: Parameters<typeof transform>[0], file: { value: string }) => {
        blockParses.largest = Math.max(blockParses.largest, file.value.length)
        blockParses.count += 1
        transform(tree)
      }
    }
  }
})

import { I18nProvider } from '@/i18n'
import { parseMarkdownIntoBlocksCached } from '@/lib/markdown-blocks'
import type * as MarkdownPreprocess from '@/lib/markdown-preprocess'
import { preprocessMarkdown } from '@/lib/markdown-preprocess'
import type * as RemarkSoftBreaks from '@/lib/remark-soft-breaks'

import { MarkdownTextContent } from './markdown-text'

// jsdom delivers no intersections. With no observer the highlight gate opens
// immediately, so settled fences reach the same highlighted DOM these
// streaming-equality assertions compared before the viewport gate existed
// (same seam as diff-lines.test.tsx).
vi.stubGlobal('IntersectionObserver', undefined)

type ActGlobal = typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }

const preprocessSpy = vi.mocked(preprocessMarkdown)

const CORPUS = [
  '<thinking>private chain of thought</thinking># Release notes',
  '',
  'Intro with **bold**, `inline code`, a [link](https://example.com) and $x^2$ math [1].',
  '',
  '- item one',
  '- item two',
  '  - nested',
  '',
  '1. first',
  '2. second',
  '',
  '| col a | col b |',
  '|---|---|',
  '| 1 | 2 |',
  '',
  '$$',
  '\\int_0^1 x\\,dx = \\tfrac12',
  '$$',
  '',
  '```python',
  'def f(x):',
  '    return x * 2',
  '```',
  '',
  'Paragraph between fences.',
  '',
  '```ts',
  'const answer: number = 42',
  'console.log(answer)',
  '```',
  '',
  '## Sources',
  '',
  '[1] https://example.com/source',
  ''
].join('\n')

function pause(ms = 20): Promise<void> {
  const { promise, resolve } = Promise.withResolvers<void>()
  setTimeout(resolve, ms)

  return promise
}

async function settled(container: HTMLElement, text: string) {
  // The deferred render has committed once the last visible words are painted.
  const tail = text.trim().split(/\s+/).at(-1) ?? ''
  await waitFor(() => expect(container.textContent).toContain(tail.replace(/[`*$|[\]]/g, '')))
}

async function freshHtml(text: string, isRunning: boolean): Promise<string> {
  const { container, unmount } = render(<MarkdownTextContent isRunning={isRunning} text={text} />)

  if (!isRunning) {
    await waitFor(() => expect(container.querySelectorAll('[data-testid="shiki-container"]').length).toBe(2))
  }

  await pause()
  const html = container.innerHTML
  unmount()

  return html
}

beforeAll(async () => {
  // Land the lazily imported highlighter chunk once, so every render below
  // sees it already loaded.
  ;(globalThis as ActGlobal).IS_REACT_ACT_ENVIRONMENT = false
  await freshHtml(CORPUS, false)
})

beforeEach(() => {
  ;(globalThis as ActGlobal).IS_REACT_ACT_ENVIRONMENT = false
  preprocessSpy.mockClear()
  vi.mocked(normalizeMathDelimiters).mockClear()
  vi.mocked(tailBoundedRemend).mockClear()
})

afterEach(() => {
  cleanup()
  ;(globalThis as ActGlobal).IS_REACT_ACT_ENVIRONMENT = true
})

describe('MarkdownTextContent streaming render path', () => {
  it('skips both full-text passes for plain prose and resumes repair when syntax arrives', async () => {
    const prose = 'A plain sentence. '.repeat(100) + 'Next'
    const { container, rerender } = render(<MarkdownTextContent isRunning text={prose} />)
    await waitFor(() => expect(container.textContent).toContain('Next'))
    expect(normalizeMathDelimiters).not.toHaveBeenCalled()
    expect(tailBoundedRemend).not.toHaveBeenCalled()

    rerender(<MarkdownTextContent isRunning text={prose + ' **important'} />)
    await waitFor(() => expect(container.textContent).toBe(prose + ' important'))

    rerender(<MarkdownTextContent isRunning text={prose + ' [/inline]x[/inline]'} />)
    await waitFor(() => expect(container.querySelector('.katex')).not.toBeNull())
  })

  it('keeps the full-text preprocess off the urgent render of a flush', async () => {
    const before = CORPUS.slice(0, 400)
    const after = CORPUS.slice(0, 480)
    // A bare root, not RTL's act()-wrapped rerender: act drains the deferred
    // lane inside the same call, which would hide which priority did the work.
    const container = window.document.body.appendChild(window.document.createElement('div'))
    const root = createRoot(container)
    flushSync(() => root.render(<MarkdownTextContent isRunning text={before} />))
    await settled(container, before)
    preprocessSpy.mockClear()

    // A flush lands as an urgent (sync-lane) update; flushSync returns after
    // committing that lane only.
    flushSync(() => root.render(<MarkdownTextContent isRunning text={after} />))

    expect(preprocessSpy.mock.calls.some(([text]) => text === after)).toBe(false)

    // ...and the deferred render still delivers it.
    await waitFor(() => expect(preprocessSpy.mock.calls.some(([text]) => text === after)).toBe(true))
    root.unmount()
    container.remove()
  })

  it('paints, at every streaming cut and after the stream ends, exactly what a fresh render paints', async () => {
    const { container, rerender } = render(<MarkdownTextContent isRunning text="" />)

    // Cuts land mid-fence, mid-table, mid-math and mid-reasoning-tag.
    for (const end of [20, 170, 260, 330, 380, 420, 470, CORPUS.length]) {
      const text = CORPUS.slice(0, end)
      rerender(<MarkdownTextContent isRunning text={text} />)
      await pause()
      const streamed = container.innerHTML
      expect(streamed).toBe(await freshHtml(text, true))
    }

    rerender(<MarkdownTextContent isRunning={false} text={CORPUS} />)
    await waitFor(() => expect(container.querySelectorAll('[data-testid="shiki-container"]').length).toBe(2))
    await pause()

    expect(container.innerHTML).toBe(await freshHtml(CORPUS, false))
    expect(container.textContent).not.toContain('private chain of thought')
  })

  it('recovers a listing that fell back while streaming without reparsing settled markdown', async () => {
    const text = 'Before the listing.\n\n```listing\n{"address":"123 Main St","url":"https://example.com/listing"}\n```'

    const content = (running: boolean) => (
      <I18nProvider>
        <MarkdownTextContent isRunning={running} text={text} />
      </I18nProvider>
    )

    // Warm the lazy renderer so the running mount actually reaches its fallback.
    const warm = render(content(false))
    await waitFor(() => expect(warm.container.querySelector('[data-slot="aui_listing-card"]')).not.toBeNull())
    warm.unmount()

    const { container, rerender } = render(content(true))
    await settled(container, 'example.com/listing')
    expect(container.querySelector('[data-slot="aui_listing-card"]')).toBeNull()
    blockParses.count = 0

    rerender(content(false))
    await waitFor(() => expect(container.querySelector('[data-slot="aui_listing-card"]')).not.toBeNull())
    expect(container.querySelector('a')?.getAttribute('href')).toBe('https://example.com/listing')
    expect(blockParses.count).toBe(0)
  })

  it('marks only an open tail code fence as data-streaming while keeping closed fences deferred until settlement', async () => {
    const withOpenTail = 'Open tail:\n\n```ts\nconst pending = 98765'
    const { container, rerender } = render(<MarkdownTextContent isRunning text={withOpenTail} />)
    await settled(container, 'pending = 98765')
    await pause()

    const openCards = [...container.querySelectorAll('[data-slot="code-card"]')]
    expect(openCards).toHaveLength(1)
    expect(openCards[0]?.getAttribute('data-streaming')).toBe('true')
    expect(container.querySelector('[data-testid="shiki-container"]')).toBeNull()

    const closedTwo = `${withOpenTail}\n\`\`\`\n\nFollowing prose.\n\n\`\`\`ts\nconst second = 54321\n\`\`\`\n\nMore prose.`
    rerender(<MarkdownTextContent isRunning text={closedTwo} />)
    await settled(container, 'More prose.')
    await pause()

    const closedCards = [...container.querySelectorAll('[data-slot="code-card"]')]
    expect(closedCards).toHaveLength(2)
    expect(closedCards.map(card => card.getAttribute('data-streaming'))).toEqual([null, null])
    expect(container.querySelector('[data-testid="shiki-container"]')).toBeNull()

    blockParses.count = 0
    rerender(<MarkdownTextContent isRunning={false} text={closedTwo} />)
    await waitFor(() => expect(container.querySelectorAll('[data-testid="shiki-container"]').length).toBe(2))
    expect(blockParses.count).toBe(0)
  })

  it('binds tuple plugins without JSON-serializing the sanitize schema on subsequent stream flushes', async () => {
    const base =
      'Intro\n\n<script>alert(1)</script>\n\n[bad](javascript:alert(1))\n\n$x^2$\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n'
    const { container, rerender } = render(<MarkdownTextContent isRunning text={`${base}token0`} />)
    await settled(container, 'token0')
    await pause()

    expect(container.querySelector('script')).toBeNull()
    expect(container.querySelector('a')?.getAttribute('href') ?? '').not.toContain('javascript:')
    expect(container.querySelector('table')).not.toBeNull()
    expect(container.querySelector('.katex')).not.toBeNull()

    const stringifySpy = vi.spyOn(JSON, 'stringify')
    try {
      for (let i = 1; i <= 5; i += 1) {
        rerender(<MarkdownTextContent isRunning text={`${base}token0${' word'.repeat(i)}`} />)
        await pause(10)
      }
      await settled(container, 'word')

      const schemaCalls = stringifySpy.mock.calls.filter(
        ([value]) => value !== null && typeof value === 'object' && 'tagNames' in (value as Record<string, unknown>)
      )
      expect(schemaCalls).toHaveLength(0)
    } finally {
      stringifySpy.mockRestore()
    }
  })

  it('ends a stream without re-parsing settled blocks, and highlights the code that streamed plain', async () => {
    // The reply ends inside its last block — a code fence — so the tail is the
    // block that streamed as plain code and must highlight at stream end.
    const text = `${CORPUS}\nOne more fence:\n\n\`\`\`ts\nconst tail = true\n\`\`\``
    const { container, rerender } = render(<MarkdownTextContent isRunning text={text} />)
    await settled(container, 'tail = true')
    await pause()

    expect(container.querySelector('[data-testid="shiki-container"]')).toBeNull()
    const cards = [...container.querySelectorAll('[data-slot="code-card"]')]
    expect(cards).toHaveLength(3)
    blockParses.count = 0

    rerender(<MarkdownTextContent isRunning={false} text={text} />)
    await waitFor(() => expect(container.querySelectorAll('[data-testid="shiki-container"]').length).toBe(3))

    // No Block re-parses its unchanged markdown, and every code card is the
    // same DOM node: highlighting swapped in place instead of remounting.
    expect(blockParses.count).toBe(0)
    expect([...container.querySelectorAll('[data-slot="code-card"]')]).toEqual(cards)
    expect(cards.at(-1)?.querySelector('[data-testid="shiki-container"]')?.textContent).toContain('const tail = true')
  })

  it.each([false, true])(
    'retains a settled renderer parse when another reply grows from it (streamed: %s)',
    async streamed => {
      const text = `Renderer retention ${streamed}.\n\n${'A complete paragraph.\n\n'.repeat(120)}Shared ending.`
      const { container, rerender } = render(<MarkdownTextContent isRunning={streamed} text={text} />)
      await settled(container, text)
      const first = parseMarkdownIntoBlocksCached(text)

      rerender(<MarkdownTextContent isRunning={false} text={text} />)
      await pause()

      const longer = `${text}\n\nAnother reply continues here.`
      const other = render(<MarkdownTextContent isRunning text={longer} />)
      await settled(other.container, longer)

      expect(parseMarkdownIntoBlocksCached(text)).toBe(first)
      expect(container.textContent).toContain('Shared ending.')
    }
  )

  it.each(['previewOnly', 'disableArtifacts', 'scratchpad'] as const)(
    'keeps substantial HTML as a source card through settlement in %s mode',
    async option => {
      const source =
        '<!doctype html><html><body><h1>Example</h1>' +
        '<p>A paragraph with enough text to offer as an artifact.</p>'.repeat(8) +
        '</body></html>'

      const text = `\`\`\`html\n${source}\n\`\`\``

      const content = (isRunning: boolean) => (
        <MarkdownTextContent isRunning={isRunning} text={text} {...{ [option]: true }} />
      )

      const { container, rerender } = render(content(true))

      await waitFor(() => expect(container.querySelector('[data-slot="code-card"]')?.textContent).toContain(source))
      expect(container.querySelector('[data-slot="aui_artifact-card"]')).toBeNull()

      rerender(content(false))

      await waitFor(() =>
        expect(container.querySelector('[data-testid="shiki-container"]')?.textContent).toContain(source)
      )
      expect(container.querySelector('[data-slot="code-card"]')).not.toBeNull()
      expect(container.querySelector('[data-slot="aui_artifact-card"]')).toBeNull()
    }
  )

  it.each([
    ['ordered list', '', '4. **Done** ', 'ol', 'li'],
    ['list', '', '- **Done** ', 'ul', 'li'],
    ['table', '| Task | Status |\n| :--- | ---: |\n', '| **Done** | ', 'table', 'tbody tr']
  ])('keeps completed %s rows out of the parser on append and settlement', async (kind, header, marker, box, row) => {
    const before = header + (marker + 'result '.repeat(40) + '\n').repeat(120) + marker + 'pen'
    const { container, rerender } = render(<MarkdownTextContent isRunning text={before} />)
    await settled(container, 'pen')
    const first = container.querySelector(row)
    expect(first?.textContent).toContain('Done')
    blockParses.largest = 0

    const text = before + 'ding'
    rerender(<MarkdownTextContent isRunning text={text} />)
    await settled(container, 'pending')
    expect(container.querySelectorAll(box)).toHaveLength(1)
    expect(container.querySelectorAll(row)).toHaveLength(121)
    expect(container.querySelector(row)).toBe(first)
    expect(container.querySelectorAll('[data-streamdown="strong"]')).toHaveLength(121)

    if (kind === 'ordered list') {
      expect(container.querySelector('ol')?.start).toBe(4)
    }

    if (kind === 'table') {
      expect(container.querySelectorAll('thead th')).toHaveLength(2)
      expect(container.querySelector('tbody tr:last-child td:last-child')?.textContent).toBe('pending')
    }

    expect(blockParses.largest).toBeLessThan(before.length / 2)

    blockParses.count = 0
    rerender(<MarkdownTextContent isRunning={false} text={text} />)
    await waitFor(() => expect(container.querySelector('[data-status="complete"]')).not.toBeNull())
    expect(blockParses.count).toBe(0)
    expect(container.querySelector(row)).toBe(first)
  })

  it.each([
    ['rtl', '- `npm ci` סיום המשימה '],
    ['ltr', '- `npm ci` finish the task ']
  ])('keeps the %s direction of a long list', async (dir, item) => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={(item.repeat(6) + '\n').repeat(90)} />)
    await waitFor(() => expect(container.querySelectorAll('ul > li')).toHaveLength(90))

    expect(container.querySelector('ul')?.getAttribute('dir')).toBe(dir)
  })

  it('restores whole-list numbering when an append breaks a long sequence', async () => {
    const items = Array.from({ length: 100 }, (_, i) => (i + 1) + '. ' + 'result '.repeat(15)).join('\n')
    const { container, rerender } = render(<MarkdownTextContent isRunning text={items} />)
    await waitFor(() => expect(container.querySelectorAll('ol > li')).toHaveLength(100))

    rerender(<MarkdownTextContent isRunning text={items + '\n150. last'} />)
    await settled(container, 'last')
    expect(container.querySelectorAll('ol')).toHaveLength(1)
    expect(container.querySelector('li:last-child')?.getAttribute('value')).toBe('150')
    expect(container.querySelector('li:first-child')?.getAttribute('value')).toBe('1')
  })
})
