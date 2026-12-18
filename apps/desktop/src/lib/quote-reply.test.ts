import { describe, expect, it } from 'vitest'

import { quoteBlock } from './quote-reply'

describe('quoteBlock', () => {
  it('prefixes every line and keeps blank lines inside the quote', () => {
    expect(quoteBlock('first line\n\nsecond line')).toBe('> first line\n>\n> second line')
  })

  it('normalizes CRLF and trims surrounding whitespace', () => {
    expect(quoteBlock('  \r\nhello\r\nworld  \r\n')).toBe('> hello\n> world')
  })

  it('returns an empty string for whitespace-only text', () => {
    expect(quoteBlock(' \n\t ')).toBe('')
  })

  it('quotes a code fence line by line so it stays inside the quote', () => {
    expect(quoteBlock('```ts\nconst a = 1\n```')).toBe('> ```ts\n> const a = 1\n> ```')
  })

  it('excerpts long messages with an ellipsis', () => {
    const quoted = quoteBlock('x'.repeat(50), 10)

    expect(quoted).toBe(`> ${'x'.repeat(10)}…`)
  })
})
