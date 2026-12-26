import { describe, expect, it } from 'vitest'

import { assistantTextPart, textPart } from './parts'
import { collectTurnSpeech, selectTurnToSpeak } from './turn-speech'
import type { ChatMessage } from './types'

function row(id: string, role: 'user' | 'assistant', text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { id, role, parts: [role === 'assistant' ? assistantTextPart(text) : textPart(text)], ...extra } as ChatMessage
}

const OLD = 'Old turn answer: about the gateway being unreachable from this host.'
const NEW = 'New turn answer: about the ledger cursor that must not move.'
const NEWEST = 'Newest turn answer: the one the listener is waiting to hear.'

describe('read-aloud turn selection — newest-first, never starved', () => {
  it('two unspoken turns — the NEWEST is selected', () => {
    const messages = [
      row('u1', 'user', 'first question'),
      row('a1', 'assistant', OLD),
      row('u2', 'user', 'second question'),
      row('a2', 'assistant', NEW)
    ]

    // Today's call site. It happens to return the newest turn here, but nothing
    // asserts it and nothing states the policy — this is the claim under test.
    const today = collectTurnSpeech(messages, null)
    expect(today?.id).toBe('a2')

    const selected = selectTurnToSpeak(messages, null)
    expect(selected?.id).toBe('a2')
    expect(selected?.text).toBe(NEW)
  })

  it('the newest turn is UNANSWERED — an older turn must still be read', () => {
    const messages = [row('u1', 'user', 'first question'), row('a1', 'assistant', OLD), row('u2', 'user', 'second question')]

    // THE HOLE, pinned: the raw null-anchor call lands on `u2`, whose turn has no
    // assistant text, so it returns NULL and the hook breaks — nothing is read at all.
    expect(collectTurnSpeech(messages, null)).toBeNull()

    // THE POLICY: fall through to the newest turn that CAN speak.
    const selected = selectTurnToSpeak(messages, null)
    expect(selected?.id).toBe('a1')
    expect(selected?.text).toBe(OLD)
  })

  it('an older PARTIALLY spoken turn never wins over an unspoken NEWER turn', () => {
    // `a1` is half-heard (the ledger holds a mid-turn cursor); `a2` is new and unspoken.
    // Newest-first: `a2`. The ledger — not this selector — decides that a2's already
    // committed prefix is not re-emitted.
    const messages = [
      row('u1', 'user', 'first question'),
      row('a1', 'assistant', OLD),
      row('u2', 'user', 'second question'),
      row('a2', 'assistant', NEW),
      row('u3', 'user', 'third question'),
      row('a3', 'assistant', NEWEST)
    ]

    const selected = selectTurnToSpeak(messages, null)
    expect(selected?.id).toBe('a3')
    expect(selected?.text).toBe(NEWEST)
  })

  it('a fully unanswered newest turn with NO older text still reads nothing', () => {
    const messages = [row('u1', 'user', 'only question')]
    expect(selectTurnToSpeak(messages, null)).toBeNull()
  })
})
