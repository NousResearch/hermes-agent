import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { INTERRUPT_UNKNOWN_REASON } from '@/lib/chat-messages/interrupt-reason'

import { withEndedTurnNotice, withInterruptedEmptyNotice } from './session-no-reply'

const STOPPED = 'Operation interrupted: stopped by user.'

const userMessage = (): ChatMessage => ({
  id: 'u1',
  parts: [],
  role: 'user'
})

describe('interrupted empty-turn notice', () => {
  it('appends a non-retryable assistant notice with the shared fallback line', () => {
    const messages = withInterruptedEmptyNotice([userMessage()])
    const notice = messages.at(-1)

    expect(messages).toHaveLength(2)
    expect(notice?.role).toBe('assistant')
    expect(notice?.error).toBe(INTERRUPT_UNKNOWN_REASON)
    expect(notice?.interrupted).toBe(true)
    expect(notice?.errorSurface).toEqual({ code: 'interrupted', layer: 'runtime', retryable: false })
  })

  it('uses the user-stop copy only for a deliberate user stop', () => {
    const messages = withInterruptedEmptyNotice([userMessage()], true)
    expect(messages.at(-1)?.error).toBe(STOPPED)
    expect(messages.at(-1)?.interrupted).toBe(true)
  })

  it('attaches the notice to an existing assistant tail without duplicating it', () => {
    const assistant: ChatMessage = { id: 'a1', parts: [], role: 'assistant' }
    const messages = withInterruptedEmptyNotice([userMessage(), assistant], true)
    const notice = messages.at(-1)

    expect(messages).toHaveLength(2)
    expect(notice?.id).toBe('a1')
    expect(notice?.error).toBe(STOPPED)
    expect(notice?.interrupted).toBe(true)
  })

  it('keeps the retryable no-reply card for an uninterrupted turn', () => {
    const messages = withEndedTurnNotice([userMessage()], false)
    const notice = messages.at(-1)

    expect(notice?.error).toBe('Hermes ended this turn without a reply.')
    expect(notice?.errorSurface?.code).toBe('no_reply')
    expect(notice?.errorSurface?.retryable).toBe(true)
    expect(notice?.interrupted).toBeUndefined()
  })

  it('uses the interrupted notice when flagged interrupted as a user stop', () => {
    const messages = withEndedTurnNotice([userMessage()], true, true)
    expect(messages.at(-1)?.error).toBe(STOPPED)
    expect(messages.at(-1)?.interrupted).toBe(true)
  })

  it('uses the unknown fallback for an interrupted settle without a user-stop cause', () => {
    const messages = withEndedTurnNotice([userMessage()], true)
    expect(messages.at(-1)?.error).toBe(INTERRUPT_UNKNOWN_REASON)
    expect(messages.at(-1)?.interrupted).toBe(true)
  })
})
