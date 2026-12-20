import { afterEach, describe, expect, it } from 'vitest'

import {
  $quoteStack,
  addQuote,
  clearQuoteStack,
  composeQuotedMessage,
  formatBlockquote,
  formatQuoteEntry,
  type PendingQuote,
  removeQuote,
  selectionQuoteText,
  setQuoteComment
} from './quote-stack'

afterEach(() => {
  clearQuoteStack()
})

function quote(overrides: Partial<PendingQuote> & Pick<PendingQuote, 'text'>): PendingQuote {
  return { comment: '', id: `q-${Math.random().toString(36).slice(2)}`, messageId: null, ...overrides }
}

describe('formatBlockquote', () => {
  it('prefixes every non-blank line with "> " and keeps blank lines as bare ">"', () => {
    expect(formatBlockquote('alpha\n\nbeta')).toBe('> alpha\n>\n> beta')
  })

  it('keeps a single line as one quoted line', () => {
    expect(formatBlockquote('just one line')).toBe('> just one line')
  })
})

describe('selectionQuoteText', () => {
  it('returns the trimmed selected text only', () => {
    expect(selectionQuoteText(() => ({ toString: () => '  selected fragment  ' }))).toBe('selected fragment')
  })

  it('returns empty string when there is no selection', () => {
    expect(selectionQuoteText(() => null)).toBe('')
  })

  it('returns empty string for a collapsed (empty) selection', () => {
    expect(selectionQuoteText(() => ({ toString: () => '' }))).toBe('')
  })
})

describe('quote stack store', () => {
  it('addQuote appends in order and starts with an empty comment', () => {
    const first = addQuote('m1', 'one')
    const second = addQuote('m2', 'two')

    expect($quoteStack.get()).toEqual([
      { comment: '', id: first.id, messageId: 'm1', text: 'one' },
      { comment: '', id: second.id, messageId: 'm2', text: 'two' }
    ])
  })

  it('setQuoteComment updates only the targeted quote', () => {
    const first = addQuote('m1', 'one')
    addQuote('m2', 'two')
    setQuoteComment(first.id, 'note')

    expect($quoteStack.get()[0]?.comment).toBe('note')
    expect($quoteStack.get()[1]?.comment).toBe('')
  })

  it('removeQuote drops only the targeted quote', () => {
    const first = addQuote('m1', 'one')
    addQuote('m2', 'two')
    removeQuote(first.id)

    expect($quoteStack.get().map(q => q.text)).toEqual(['two'])
  })
})

describe('composeQuotedMessage — scenario: partial selection is quoted, not the whole message', () => {
  it('quotes only the selected fragment, never the rest of the message', () => {
    // A message with three lines; the user selects only the middle one.
    const message = 'Line one.\nLine two is the target.\nLine three.'
    const selected = 'Line two is the target.'
    expect(message).toContain(selected)

    const fragment = selectionQuoteText(() => ({ toString: () => selected }))
    addQuote('m1', fragment)

    const composed = composeQuotedMessage($quoteStack.get(), '')

    expect(composed).toContain('> Line two is the target.')
    expect(composed).not.toContain('Line one.')
    expect(composed).not.toContain('Line three.')
  })
})

describe('composeQuotedMessage — scenario: two quotes, two comments, one shared request', () => {
  it('folds everything into one message, preserving order and quote↔comment association', () => {
    const first = addQuote('m1', 'first fragment')
    setQuoteComment(first.id, 'comment about first')
    const second = addQuote('m2', 'second fragment')
    setQuoteComment(second.id, 'comment about second')

    const composed = composeQuotedMessage($quoteStack.get(), 'general request')

    // One single outgoing message (a string), not several.
    expect(typeof composed).toBe('string')

    const iFirst = composed.indexOf('first fragment')
    const iCommentFirst = composed.indexOf('comment about first')
    const iSecond = composed.indexOf('second fragment')
    const iCommentSecond = composed.indexOf('comment about second')
    const iRequest = composed.indexOf('general request')

    // All five pieces are present.
    expect(iFirst).toBeGreaterThanOrEqual(0)
    expect(iCommentFirst).toBeGreaterThanOrEqual(0)
    expect(iSecond).toBeGreaterThanOrEqual(0)
    expect(iCommentSecond).toBeGreaterThanOrEqual(0)
    expect(iRequest).toBeGreaterThanOrEqual(0)

    // Quote order is preserved.
    expect(iFirst).toBeLessThan(iSecond)

    // Each comment stays glued to its own quote: comment1 after quote1 but
    // before quote2; comment2 after quote2.
    expect(iFirst).toBeLessThan(iCommentFirst)
    expect(iCommentFirst).toBeLessThan(iSecond)
    expect(iSecond).toBeLessThan(iCommentSecond)

    // The shared request is the instruction and comes last.
    expect(iCommentSecond).toBeLessThan(iRequest)

    // Both fragments are quoted as Markdown blockquotes.
    expect(composed).toContain('> first fragment')
    expect(composed).toContain('> second fragment')
  })

  it('keeps a quote without a comment as a bare blockquote', () => {
    addQuote('m1', 'quoted only')

    const composed = composeQuotedMessage($quoteStack.get(), 'do the thing')

    expect(composed).toBe('> quoted only\n\ndo the thing')
  })

  it('returns just the request when the stack is empty', () => {
    expect(composeQuotedMessage([], 'only a request')).toBe('only a request')
  })

  it('returns an empty string when there is nothing to send', () => {
    expect(composeQuotedMessage([], '   ')).toBe('')
  })
})

describe('formatQuoteEntry', () => {
  it('places the comment as a separate paragraph after the blockquote', () => {
    expect(formatQuoteEntry(quote({ comment: 'my note', text: 'the fragment' }))).toBe(
      '> the fragment\n\nmy note'
    )
  })

  it('omits the paragraph when there is no comment', () => {
    expect(formatQuoteEntry(quote({ text: 'the fragment' }))).toBe('> the fragment')
  })
})