import { describe, expect, it } from 'vitest'

import { assistantTextPart, textPart } from './parts'
import { collectTurnSpeech } from './turn-speech'
import type { ChatMessage } from './types'

const STEP1 = 'The device is now authorized. Let me verify shell access.'
const STEP2 = 'Scope was already confirmed in the last session.'
const STEP3 = 'Starting the real pull now.'
const tool = (id: string) => ({ type: 'tool-call', toolCallId: id, toolName: 'terminal', args: {} })

describe('a live tool-call bubble', () => {
  it('marks where each step after a tool call starts', () => {
    const messages = [
      { id: 'u1', role: 'user', parts: [textPart('go')] },
      {
        id: 'assistant-stream-1',
        role: 'assistant',
        pending: true,
        parts: [assistantTextPart(STEP1), tool('t1'), assistantTextPart(STEP2), tool('t2'), assistantTextPart(STEP3)]
      }
    ] as unknown as ChatMessage[]

    const speech = collectTurnSpeech(messages, 'u1')!

    expect(speech.starts!.map(start => speech.text.slice(start))).toEqual([
      `${STEP1}${STEP2}${STEP3}`,
      `${STEP2}${STEP3}`,
      STEP3
    ])
  })

  it('adds no step start for a bubble with no tool call', () => {
    const messages = [
      { id: 'u1', role: 'user', parts: [textPart('go')] },
      { id: 'a1', role: 'assistant', parts: [assistantTextPart(STEP1), assistantTextPart(STEP2)] }
    ] as unknown as ChatMessage[]

    expect(collectTurnSpeech(messages, 'u1')!.starts).toEqual([0])
  })
})
