import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { chatMessagesEquivalent } from './message-equivalence'

// A quote reply's header is hydrated from `display_metadata.reply_to` on every
// replay as a fresh object, so the transcript comparison must see its fields:
// a changed quote repaints, an equal quote does not.
describe('a quote reply in the transcript comparison', () => {
  const replyTo = { author: 'user' as const, excerpt: 'the earlier question', messageId: 'user-1', rowId: 4 }
  const row = {
    id: 'user-quote',
    parts: [{ text: 'my answer', type: 'text' }],
    replyTo,
    role: 'user'
  } as ChatMessage

  it('is a change when only the quote differs', () => {
    expect(chatMessagesEquivalent(row, { ...row, replyTo: { ...replyTo, excerpt: 'another question' } })).toBe(false)
    expect(chatMessagesEquivalent(row, { ...row, replyTo: { ...replyTo, rowId: 9 } })).toBe(false)
  })

  it('is equivalent when the quotes are equal', () => {
    expect(chatMessagesEquivalent(row, { ...row, replyTo: { ...replyTo } })).toBe(true)
  })
})
