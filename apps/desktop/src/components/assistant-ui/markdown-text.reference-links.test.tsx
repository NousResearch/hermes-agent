import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

// Streamdown renders every top-level block as its own Markdown document, so a
// reference link whose definition sits in another block used to paint as
// literal `[manual][3]`. The renderer now hands each block the definitions it
// borrows; nothing else in the reply may change.

const authoredLinks = () =>
  screen
    .queryAllByRole('link')
    .filter(link => link.getAttribute('href')?.startsWith('https://example.net/'))
    .map(link => [link.textContent, link.getAttribute('href')])

describe('cross-block reference links', () => {
  afterEach(cleanup)

  it('links a reference to a definition in a separate block, late or settled, and leaves other blocks alone', () => {
    const head = [
      'Read the [manual][3] first.',
      '',
      'An unrelated paragraph with [plain brackets].',
      '',
      '```',
      '[3] in code',
      '```',
      ''
    ].join('\n')
    const definition = '[3]: https://example.net/manual\n'

    // Streaming, before the definition arrives: authored text, no link.
    const { container, rerender } = render(<MarkdownTextContent isRunning text={head} />)

    expect(authoredLinks()).toEqual([])

    // The definition lands in a later block: the earlier paragraph links.
    rerender(<MarkdownTextContent isRunning text={`${head}\n${definition}`} />)
    expect(authoredLinks()).toEqual([['manual', 'https://example.net/manual']])

    rerender(<MarkdownTextContent isRunning={false} text={`${head}\n${definition}`} />)
    expect(authoredLinks()).toEqual([['manual', 'https://example.net/manual']])
    expect(screen.getByText(/Read the/).textContent).toBe('Read the manual first.')
    // Unaffected blocks paint exactly as written; the definition paints nothing.
    expect(screen.getByText(/unrelated paragraph/).textContent).toBe('An unrelated paragraph with [plain brackets].')
    expect(container.querySelector('pre')?.textContent).toContain('[3] in code')
    expect(container.textContent).not.toContain('https://example.net/manual')
  })

  it('never lends a definition written inside code, HTML or math', () => {
    const text = [
      'See [manual][3] and [guide][4] and [faq][5].',
      '',
      '```',
      '[3]: https://example.net/code',
      '```',
      '',
      '<pre>',
      '',
      '[4]: https://example.net/html',
      '',
      '</pre>',
      '',
      '$$',
      '[5]: https://example.net/math',
      '$$',
      ''
    ].join('\n')

    render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(authoredLinks()).toEqual([])
    expect(screen.getByText(/See/).querySelector('a')).toBeNull()
  })
})
