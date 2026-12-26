import { describe, expect, it } from 'vitest'

import { assistantTextPart, textPart } from './parts'
import { collectTurnSpeech } from './turn-speech'
import type { ChatMessage } from './types'

function row(id: string, role: 'user' | 'assistant', text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { id, role, parts: [role === 'assistant' ? assistantTextPart(text) : textPart(text)], ...extra } as ChatMessage
}

// Distinct, non-overlapping bodies so a containment test is meaningful.
const REPLY_1 = 'Turn one answer: the collector is bounded to the turn that owns the anchor.'
const REPLY_2 = 'Turn two answer: this reply belongs to a LATER user turn and must not be spoken here.'
const REPLY_3 = 'Turn three answer: likewise a later turn, never part of turn one.'
const REPLY_4 = 'Turn four answer: still a later turn.'

const seed = (): ChatMessage[] => [row('u0', 'user', 'seed'), row('a0', 'assistant', 'seed reply')]

const turn = (n: number, reply: string): ChatMessage[] => [
  row(`u${n}`, 'user', `go ${n}`),
  row(`assistant-stream-${n}000-${n}`, 'assistant', reply)
]

/** Snapshot the SAME binding (anchor `a0`) as the conversation grows. */
const snapshot = (messages: ChatMessage[]) =>
  collectTurnSpeech(messages, 'a0')

describe('a settled turn keeps its original text span', () => {
  it('the first tick returns turn one, and NOT later turns', () => {
    const first = snapshot([...seed(), ...turn(1, REPLY_1)])

    expect(first).not.toBeNull()
    expect(first!.text).toBe(REPLY_1)
    expect(first!.id).toBe('assistant-stream-1000-1')
  })

  it('does NOT grow across ticks as N more turns arrive', () => {
    const messages = [...seed(), ...turn(1, REPLY_1), ...turn(2, REPLY_2), ...turn(3, REPLY_3), ...turn(4, REPLY_4)]

    const first = snapshot([...seed(), ...turn(1, REPLY_1)])
    const later = snapshot(messages)

    // The turn's text is a FIXED span: the same length after N more turns.
    expect(later).not.toBeNull()
    expect(later!.text.length).toBe(first!.text.length)
    expect(later!.text).toBe(REPLY_1)

    // …and it must not contain any later turn's content.
    expect(later!.text).not.toContain(REPLY_2)
    expect(later!.text).not.toContain(REPLY_3)
    expect(later!.text).not.toContain(REPLY_4)
  })

  it('keeps the binding id pinned to the turn it opened with', () => {
    const first = snapshot([...seed(), ...turn(1, REPLY_1)])
    const later = snapshot([...seed(), ...turn(1, REPLY_1), ...turn(2, REPLY_2), ...turn(3, REPLY_3)])

    expect(later!.id).toBe(first!.id)
  })

  it('still collects every bubble of ONE turn (narration + answer), across a tool row', () => {
    const narration = 'Let me check the file first.'

    const messages = [
      ...seed(),
      row('u1', 'user', 'go 1'),
      row('assistant-stream-1000-1', 'assistant', narration, { pending: true }),
      row('tool-1', 'assistant', ''),
      row('assistant-stream-1000-2', 'assistant', REPLY_1)
    ]

    const speech = snapshot(messages)

    expect(speech).not.toBeNull()
    expect(speech!.text).toBe(`${narration}\n\n${REPLY_1}`)
  })

  it('does not leak the NEXT turn while the current turn is still streaming', () => {
    const messages = [
      ...seed(),
      ...turn(1, REPLY_1),
      row('u2', 'user', 'go 2'),
      // turn two has started (its user row landed) but has no assistant bubble yet
    ]

    const speech = snapshot(messages)

    expect(speech).not.toBeNull()
    expect(speech!.text).toBe(REPLY_1)
  })
})
