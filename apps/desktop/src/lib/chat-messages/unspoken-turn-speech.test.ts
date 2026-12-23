import { describe, expect, it } from 'vitest'

import { assistantTextPart, textPart } from './parts'
import { collectTurnSpeech } from './turn-speech'
import type { ChatMessage } from './types'

// ~250 chars, two sentences: long enough that a doubling is unmistakable.
const TURN =
  'Here is the plan. First we inspect the collector, then we patch the tail decision, ' +
  'then we run the suites and repack the artifact so the running app picks it up on next launch. ' +
  'The last sentence closes the reply and is as long as the ones before it.'

const LIVE_ID = 'assistant-stream-1791145888684-191'
const DURABLE_ID = '1791145888.684-191-assistant'

function row(id: string, role: 'user' | 'assistant', text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { id, role, parts: [role === 'assistant' ? assistantTextPart(text) : textPart(text)], ...extra } as ChatMessage
}

const occurrences = (haystack: string, needle: string) => haystack.split(needle).length - 1

describe('collectTurnSpeech: one occurrence of each span per turn', () => {
  it('does not join a live row and its adjacent durable twin', () => {
    const speech = collectTurnSpeech(
      [row('u1', 'user', 'go'), row(LIVE_ID, 'assistant', TURN, { pending: true }), row(DURABLE_ID, 'assistant', TURN)],
      'u1'
    )

    expect(speech).not.toBeNull()
    expect(speech!.text).toBe(TURN)
    expect((speech!.text.length / TURN.length).toFixed(2)).toBe('1.00')
  })

  it('does not re-insert the twin when a narration bubble sits between live and durable', () => {
    const narration = 'Let me check the file first.'

    const speech = collectTurnSpeech(
      [
        row('u1', 'user', 'go'),
        row(LIVE_ID, 'assistant', TURN, { pending: true }),
        row('1791145888.684-192-assistant', 'assistant', narration),
        row(DURABLE_ID, 'assistant', TURN)
      ],
      'u1'
    )

    expect(speech).not.toBeNull()
    // The turn is [the answer][the narration], each spoken once — never the
    // answer twice.
    expect(occurrences(speech!.text, TURN)).toBe(1)
    expect(speech!.text.length / (TURN.length + narration.length)).toBeLessThan(1.3)
  })

  it('collapses the identical row delivered twice', () => {
    const speech = collectTurnSpeech(
      [row('u1', 'user', 'go'), row(DURABLE_ID, 'assistant', TURN), row(DURABLE_ID, 'assistant', TURN)],
      'u1'
    )

    expect(speech!.text).toBe(TURN)
  })
})
