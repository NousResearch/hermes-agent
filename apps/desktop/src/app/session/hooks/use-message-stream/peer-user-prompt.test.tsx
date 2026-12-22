import { cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { chatMessageText, textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import { renderMessageStream } from './test-harness'

const SID = 'sess-peer-live'
const STORED = 'stored-peer-live'

afterEach(() => {
  cleanup()
})

function seededState(messages: ClientSessionState['messages'] = []): Map<string, ClientSessionState> {
  return new Map([
    [
      SID,
      {
        ...createClientSessionState(),
        storedSessionId: STORED,
        messages
      }
    ]
  ])
}

describe('peer client user messages on an open Desktop session', () => {
  it('renders a Mobile user message and screenshots live at message.start and binds rowId with zero post-turn hydration', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('Earlier question')] },
      { id: '2-assistant', role: 'assistant', rowId: 2, parts: [textPart('Earlier answer')] }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-mobile-1',
        user_submission_id: 'mob-1',
        user_text: 'Why is this failing?',
        user_attachment_refs: ['@image:/tmp/hermes/error-1.png', '@image:/tmp/hermes/error-2.png']
      }
    })

    // User bubble + screenshots appear immediately before any assistant delta lands.
    const liveUsers = h.state().messages.filter(m => m.role === 'user')
    expect(liveUsers).toHaveLength(2)
    expect(liveUsers[1].id).toBe('user-mob-1')
    expect(chatMessageText(liveUsers[1])).toBe('Why is this failing?')
    expect(liveUsers[1].attachmentRefs).toEqual(['@image:/tmp/hermes/error-1.png', '@image:/tmp/hermes/error-2.png'])

    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Looking at your screenshots…' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Looking at your screenshots, the token expired.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 4,
          row_ids: [3, 4],
          submission_id: 'mob-1',
          user_row_id: 3,
          user_row_ids: [3]
        }
      }
    })

    const settledUsers = h.state().messages.filter(m => m.role === 'user')
    expect(settledUsers).toHaveLength(2)
    expect(settledUsers[1].rowId).toBe(3)
    expect(hydrate).not.toHaveBeenCalled()
  })

  it('does not duplicate Desktop’s own optimistic bubble or hydrate on normal local sends', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      {
        id: 'user-desk-1',
        role: 'user',
        parts: [textPart('Local prompt')],
        attachmentRefs: ['@image:/tmp/local.png']
      }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-desk-1',
        user_submission_id: 'desk-1',
        user_text: 'Local prompt',
        user_attachment_refs: ['@image:/tmp/local.png']
      }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)

    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Done.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Done.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 11,
          row_ids: [10, 11],
          submission_id: 'desk-1',
          user_row_id: 10,
          user_row_ids: [10]
        }
      }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)
    expect(h.state().messages[0].rowId).toBe(10)
    expect(hydrate).not.toHaveBeenCalled()
  })

  it('hydrates on message.complete when a peer mid-turn steer or legacy gateway left a persisted user row off screen', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: 'user-desk-1', role: 'user', parts: [textPart('First prompt')] }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({ session_id: SID, type: 'message.start', payload: { turn_id: 'turn-steer-1' } })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Switched gears per your steer.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Switched gears per your steer.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 22,
          row_ids: [20, 21, 22],
          submission_id: 'desk-1',
          user_row_id: 20,
          user_row_ids: [20, 21]
        }
      }
    })

    expect(hydrate).toHaveBeenCalledWith(3, STORED, SID)
  })

  it('defers oversized peer prompts to post-turn hydration without bloating message.start', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('Prev')] },
      { id: '2-assistant', role: 'assistant', rowId: 2, parts: [textPart('Prev reply')] }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-big', user_submission_id: 'mob-big', user_prompt_deferred: true }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Processed paste.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: { text: 'Processed paste.' }
    })

    expect(hydrate).toHaveBeenCalledWith(3, STORED, SID)
  })

  it('keeps the preceding stopped mark intact when a peer human prompt starts the next turn', () => {
    const states = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('First')] },
      { id: '2-assistant', role: 'assistant', rowId: 2, interrupted: true, parts: [textPart('Partial')] }
    ])
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-after-stop', user_submission_id: 'mob-2', user_text: 'New mobile message' }
    })

    const prevAssistant = h.state().messages.find(m => m.id === '2-assistant')
    expect(prevAssistant?.continued).toBeUndefined()
    expect(h.state().messages.at(-1)?.role).toBe('user')
  })
})
