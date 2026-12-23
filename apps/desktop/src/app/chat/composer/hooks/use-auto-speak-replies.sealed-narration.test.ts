/** Narration before a running tool is finished text, read without waiting for the next reply. */
import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { textStillStreaming } from './use-auto-speak-replies'

const reply = (parts: unknown[]): ChatMessage[] =>
  [
    { id: 'u', role: 'user', parts: [{ type: 'text', text: 'audit it' }] },
    { id: 'a', role: 'assistant', pending: true, parts }
  ] as unknown as ChatMessage[]

describe('textStillStreaming', () => {
  it('is streaming while the newest part is text', () => {
    expect(textStillStreaming(reply([{ type: 'text', text: 'Probing live:' }]), true, false)).toBe(true)
  })

  it('is sealed once a tool call follows the narration', () => {
    const messages = reply([
      { type: 'text', text: 'Probing live:' },
      { type: 'tool-call', toolCallId: 't1', toolName: 'execute_code', args: {} }
    ])

    expect(textStillStreaming(messages, true, false)).toBe(false)
  })

  it('is sealed while a tool call is being drafted, and when the turn is not pending', () => {
    const messages = reply([{ type: 'text', text: 'Probing live:' }])

    expect(textStillStreaming(messages, true, true, 'Probing live:')).toBe(false)
    expect(textStillStreaming(messages, false, false)).toBe(false)
  })

  it('does not seal a half-arrived sentence just because a tool call is being drafted', () => {
    const messages = reply([{ type: 'text', text: 'and the 5 failing test' }])

    expect(textStillStreaming(messages, true, true, 'and the 5 failing test')).toBe(true)
  })
})
