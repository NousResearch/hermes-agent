/**
 * The `quote:compose` middleware is the send-path contract of the quote
 * feature: what the user collects in the tray plus the one typed request must
 * leave as ONE message, and the unsent draft (typed words, attachments) must
 * survive the fold untouched.
 */
import { afterEach, describe, expect, it } from 'vitest'

import { runComposerMiddleware } from '@/app/chat/composer/contrib'
import type { ComposerAttachment } from '@/store/composer'

import { registerQuoteMiddleware } from './quote-middleware'
import { $quoteStack, addQuote, clearQuoteStack, setQuoteComment } from './quote-stack'

describe('quote:compose — the send-path contract', () => {
  let dispose: null | (() => void) = null

  afterEach(() => {
    dispose?.()
    dispose = null
    clearQuoteStack()
  })

  it('is a pass-through while the stack is empty', async () => {
    dispose = registerQuoteMiddleware()

    const draft = { text: 'plain request' }
    expect(await runComposerMiddleware(draft)).toEqual(draft)
  })

  it('folds two quotes, two comments and one shared request into ONE message, then consumes the stack', async () => {
    dispose = registerQuoteMiddleware()

    const first = addQuote('m1', 'first fragment')
    setQuoteComment(first.id, 'comment about first')
    const second = addQuote('m2', 'second fragment')
    setQuoteComment(second.id, 'comment about second')

    const composed = await runComposerMiddleware({ text: 'general request' })

    expect(composed).not.toBeNull()
    const text = composed!.text

    // One single outgoing message carrying every piece, in order: each quote
    // glued to its own comment, quotes in collection order, the shared request
    // last as the instruction.
    expect(text.indexOf('first fragment')).toBeLessThan(text.indexOf('second fragment'))
    expect(text.indexOf('comment about first')).toBeLessThan(text.indexOf('second fragment'))
    expect(text.indexOf('second fragment')).toBeLessThan(text.indexOf('comment about second'))
    expect(text.indexOf('comment about second')).toBeLessThan(text.indexOf('general request'))
    expect(text).toContain('> first fragment')
    expect(text).toContain('> second fragment')

    // The stack is consumed by this send; the tray clears with it.
    expect($quoteStack.get()).toHaveLength(0)
  })

  it('preserves the unsent draft around the composed message', async () => {
    dispose = registerQuoteMiddleware()
    addQuote('m1', 'fragment')

    const attachments: ComposerAttachment[] = [{ id: 'att-1', kind: 'file', label: 'report.pdf' }]
    const composed = await runComposerMiddleware({ attachments, text: 'the request', userText: 'the request' })

    // Attachments and the user's own words field ride through untouched; only
    // the agent copy (`text`) gains the quotes.
    expect(composed?.attachments).toBe(attachments)
    expect(composed?.userText).toBe('the request')
    expect(composed?.text).toContain('the request')
  })
})