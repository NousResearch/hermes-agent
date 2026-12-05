import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import {
  buildSideChatPrompt,
  SIDE_CHAT_CHAR_LIMIT,
  SIDE_CHAT_MESSAGE_LIMIT,
  sideChatTranscript
} from './side-chat-prompt'

function message(role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { id: `${role}-${text.slice(0, 8)}`, parts: [{ text, type: 'text' }], role, ...extra }
}

describe('sideChatTranscript', () => {
  it('keeps the conversation in order and labels each turn', () => {
    const transcript = sideChatTranscript([message('user', 'hello'), message('assistant', 'hi there')])

    expect(transcript).toBe('User: hello\n\nAssistant: hi there')
  })

  it('drops whole tool turns that carry no text', () => {
    const transcript = sideChatTranscript([
      message('user', 'run it'),
      { id: 'tool', parts: [{ type: 'tool-call', toolName: 'terminal' } as never], role: 'assistant' },
      message('assistant', 'done')
    ])

    expect(transcript).toBe('User: run it\n\nAssistant: done')
  })

  it('keeps the newest messages when the transcript outgrows the character budget', () => {
    const long = 'x'.repeat(4_000)
    const messages = [1, 2, 3, 4].map(index => message('assistant', `${index}:${long}`))

    const transcript = sideChatTranscript(messages)

    // Only the tail survives, and the cut is announced so the model knows it
    // is reading a window rather than the whole conversation.
    expect(transcript).toMatch(/^\(\d+ earlier messages? omitted\)/)
    expect(transcript).toContain('4:')
    expect(transcript).not.toContain('1:')
    expect(transcript.length).toBeLessThan(messages.reduce((sum, m) => sum + 4_000, 0))
  })

  it('caps the message count even when every message is short', () => {
    const messages = Array.from({ length: SIDE_CHAT_MESSAGE_LIMIT + 5 }, (_, index) => message('user', `m${index}`))

    const transcript = sideChatTranscript(messages)

    expect(transcript).toContain(`m${SIDE_CHAT_MESSAGE_LIMIT + 4}`)
    expect(transcript).not.toContain('User: m0\n')
  })

  it('returns nothing for an empty or textless conversation', () => {
    expect(sideChatTranscript([])).toBe('')
    expect(sideChatTranscript([message('assistant', '   ')])).toBe('')
  })
})

describe('buildSideChatPrompt', () => {
  it('is just the question when there is no context to share', () => {
    expect(buildSideChatPrompt('  why is it slow?  ', [])).toBe('why is it slow?')
  })

  it('frames the transcript as context the model should read but not answer', () => {
    const prompt = buildSideChatPrompt('why is it slow?', [message('user', 'the build takes 4 minutes')])

    expect(prompt).toContain('<main-conversation>')
    expect(prompt).toContain('User: the build takes 4 minutes')
    expect(prompt).toContain('</main-conversation>')
    expect(prompt.trimEnd().endsWith('why is it slow?')).toBe(true)
    expect(prompt).not.toContain(SIDE_CHAT_CHAR_LIMIT.toString())
  })
})
