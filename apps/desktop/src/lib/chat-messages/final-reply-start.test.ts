import { describe, expect, it } from 'vitest'

import { assistantTextPart, textPart } from './parts'
import { collectTurnSpeech } from './turn-speech'
import type { ChatMessage } from './types'

const NOTE = 'Starting all of them in parallel:'
const FINAL = "Here's the item-by-item status, then two decisions I need from you."

describe("a finished turn's final reply", () => {
  it('starts at the folded bubble’s last text part', () => {
    const messages = [
      { id: 'u1', role: 'user', parts: [textPart('go')] },
      {
        id: 'a1',
        role: 'assistant',
        parts: [assistantTextPart(NOTE), { type: 'tool-call', toolCallId: 't', toolName: 'x', args: {} }, assistantTextPart(FINAL)]
      }
    ] as unknown as ChatMessage[]

    const speech = collectTurnSpeech(messages, 'u1')

    expect(speech).not.toBeNull()
    expect(speech!.text.slice(speech!.finalStart)).toBe(FINAL)
  })

  it('is the last bubble when each note is its own bubble', () => {
    const messages = [
      { id: 'u1', role: 'user', parts: [textPart('go')] },
      { id: 'a1', role: 'assistant', parts: [assistantTextPart(NOTE)] },
      { id: 'a2', role: 'assistant', parts: [assistantTextPart(FINAL)] }
    ] as unknown as ChatMessage[]

    const speech = collectTurnSpeech(messages, 'u1')

    expect(speech!.text.slice(speech!.finalStart)).toBe(FINAL)
  })
})
