import { cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { chatMessageText, textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { noteSentSubmission } from '@/store/sent-submissions'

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

/** The owner's receipt for a committed edit, regenerate, restore or undo, as every attached window gets it. */
const rewoundTo = (rowId: number) =>
  ({
    session_id: SID,
    type: 'session.updated',
    payload: { operation: 'rewind', revision: 6, session_id: SID, target_message: { id: rowId } }
  }) as never

describe('peer client user messages on an open Desktop session', () => {
  it('binds a peer queue drain without treating its submission id as a projected queue row', () => {
    const h = renderMessageStream(SID, { states: seededState() })
    const submission = 'queued-123-abc'
    const start = { turn_id: 'drain', user_submission_id: submission, user_text: 'Next' }

    h.handleEvent({ session_id: SID, type: 'message.start', payload: start })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Done' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Done',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 2,
          row_ids: [1, 2],
          submission_id: submission,
          user_row_id: 1,
          user_row_ids: [1]
        }
      }
    })

    expect(h.state().messages[0].rowId).toBe(1)
    expect(h.state().busy).toBe(false)
  })

  it('does not duplicate the user prompt when regenerating a turn with a trailing /btw system notice', () => {
    const states = seededState([
      { id: 'user-old', role: 'user', rowId: 1, parts: [textPart('Explain this')] },
      { id: 'assistant-old', role: 'assistant', rowId: 2, hidden: true, parts: [textPart('Old answer')] },
      { id: 'btw-complete-1', role: 'system', parts: [textPart('/btw note')] }
    ])
    const seeded = states.get(SID)
    if (seeded) {
      states.set(SID, { ...seeded, awaitingResponse: true, turnLive: false })
    }
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-regen-1',
        user_submission_id: 'regen-1',
        user_text: 'Explain this'
      }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)
  })

  const storedTurns: ClientSessionState['messages'] = [
    { id: '1-user', role: 'user', rowId: 1, parts: [textPart('First question')] },
    { id: '2-assistant', role: 'assistant', rowId: 2, parts: [textPart('First answer')] },
    { id: '3-user', role: 'user', rowId: 3, parts: [textPart('Second question')] },
    { id: '4-assistant', role: 'assistant', rowId: 4, parts: [textPart('Second answer')] }
  ]

  it.each([
    { event: 'the first prompt', knownRevision: 5, survivors: [], target: 1 },
    { event: 'a later prompt', knownRevision: 5, survivors: [1, 2], target: 3 },
    { event: 'a prompt whose revision a session.info brought first', knownRevision: 6, survivors: [], target: 1 },
    { event: 'a prompt, delivered again after newer turns', knownRevision: 7, survivors: [1, 2, 3, 4], target: 1 }
  ])('follows a rewind by another window to $event', ({ knownRevision, survivors, target }) => {
    const states = seededState(storedTurns)
    states.set(SID, { ...states.get(SID)!, revision: knownRevision })
    const h = renderMessageStream(SID, { states })

    h.handleEvent(rewoundTo(target))

    expect(h.state().messages.map(message => message.rowId)).toEqual(survivors)
  })

  const newPrompt = { id: 'user-new', role: 'user' as const, parts: [textPart('New question')] }

  it.each([
    { messages: [{ ...newPrompt, rowId: 1 }], name: 'made the change and waits for its turn', sending: true },
    { messages: [...storedTurns, newPrompt], name: 'is sending a prompt of its own', sending: true },
    {
      messages: [
        newPrompt,
        {
          id: 'stopped',
          role: 'assistant' as const,
          parts: [textPart('Second ans')],
          persistedTurn: { complete: false, row_ids: [3, 4], user_row_id: 3 }
        }
      ],
      name: 'stopped a running reply for the change',
      sending: false
    }
  ])('keeps only the new prompt in a window that $name', ({ messages, sending }) => {
    const states = seededState(messages)
    states.set(SID, { ...states.get(SID)!, awaitingResponse: sending })
    const h = renderMessageStream(SID, { states })

    h.handleEvent(rewoundTo(1))

    expect(h.state().messages.map(message => message.id)).toEqual(['user-new'])
  })

  it('keeps a prompt that failed to send after a rewind by another window, but no stored prompt whose turn failed', () => {
    const card = (id: string) => ({ id, role: 'assistant' as const, parts: [], error: 'offline' })
    const messages = [...storedTurns.slice(0, 3), card('stored-card'), newPrompt, card('unsent-card')]
    const h = renderMessageStream(SID, { states: seededState(messages) })

    h.handleEvent(rewoundTo(3))

    expect(h.state().messages.map(message => message.id)).toEqual(['1-user', '2-assistant', 'user-new', 'unsent-card'])
  })

  it('drops a stored prompt whose turn failed before its receipt after a rewind by another window', () => {
    const h = renderMessageStream(SID, { states: seededState([...storedTurns.slice(0, 2), newPrompt]) })

    h.handleEvent({ payload: { error: 'no credentials', status: 'error', text: '' }, session_id: SID, type: 'message.complete' } as never)
    expect(h.state().messages.at(-1)?.error).toBe('no credentials')
    h.handleEvent(rewoundTo(1))

    expect(h.state().messages).toEqual([])
  })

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

  it('does not duplicate a local send whose ACK already stamped rowId or a Regenerate/Edit rewind', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = new Map<string, ClientSessionState>([
      [
        SID,
        {
          ...createClientSessionState(),
          storedSessionId: STORED,
          awaitingResponse: true,
          turnLive: false,
          messages: [{ id: 'history-synthetic-user-row-5', role: 'user', rowId: 5, parts: [textPart('Retry this')] }]
        }
      ]
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    // Standalone tui_gateway & Regenerate emit user_text without user_submission_id while awaitingResponse=true.
    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-regen-1', user_text: 'Retry this' }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)
  })

  it('does not duplicate a hydrated user bubble when message.start replays with matching submissionId', () => {
    const states = seededState([
      {
        id: 'history-synthetic-user-row-8',
        role: 'user',
        rowId: 8,
        submissionId: 'mob-replayed-8',
        parts: [textPart('Already hydrated')]
      }
    ])
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-replay-8',
        user_submission_id: 'mob-replayed-8',
        user_text: 'Already hydrated'
      }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)
  })

  it('hydrates a legacy gateway peer turn even when a prior assistant reply triggers afterHiddenPrompt', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('First')] },
      { id: '2-assistant', role: 'assistant', rowId: 2, parts: [textPart('First reply')] }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    // Legacy gateway emits bare message.start, so opensHiddenTurn stamps afterHiddenPrompt on the reply,
    // but persisted_turn.user_row_ids explicitly names the visible peer user row [3].
    h.handleEvent({ session_id: SID, type: 'message.start', payload: { turn_id: 'turn-legacy-3' } })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Answering mobile.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Answering mobile.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 4,
          row_ids: [3, 4],
          user_row_id: 3,
          user_row_ids: [3]
        }
      }
    })

    expect(hydrate).toHaveBeenCalledWith(3, STORED, SID)
  })

  it('does not unnecessarily hydrate Desktop’s own oversized prompt and preserves stopped marks for deferred peer turns', () => {
    const localHydrate = vi.fn(async () => undefined)
    const localStates = seededState([
      { id: 'user-desk-big', role: 'user', parts: [textPart('huge local prompt')] }
    ])
    const local = renderMessageStream(SID, { hydrateFromStoredSession: localHydrate, states: localStates })

    local.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-desk-big', user_submission_id: 'desk-big', user_prompt_deferred: true }
    })
    local.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Got it.' } })
    local.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Got it.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 31,
          row_ids: [30, 31],
          submission_id: 'desk-big',
          user_row_id: 30,
          user_row_ids: [30]
        }
      }
    })

    expect(localHydrate).not.toHaveBeenCalled()

    const peerStates = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('Earlier')] },
      { id: '2-assistant', role: 'assistant', rowId: 2, interrupted: true, parts: [textPart('Stopped')] }
    ])
    const peer = renderMessageStream(SID, { states: peerStates })

    peer.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-peer-big', user_submission_id: 'mob-big', user_prompt_deferred: true }
    })

    expect(peer.state().messages.find(m => m.id === '2-assistant')?.continued).toBeUndefined()
  })

  it('does not duplicate a hydrated prompt when a late message.start arrives for an adopted running turn', () => {
    const states = seededState([
      { id: '1-user', role: 'user', rowId: 1, parts: [textPart('Adopted question')] }
    ])
    const seeded = states.get(SID)
    if (seeded) {
      states.set(SID, { ...seeded, adoptedRunningTurn: true, busy: true, turnLive: true })
    }
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-adopted-late',
        user_submission_id: 'mob-adopted',
        user_text: 'Adopted question'
      }
    })

    expect(h.state().messages.filter(m => m.role === 'user')).toHaveLength(1)
  })

  it('hydrates a deferred combined batch even when the first send already has an optimistic bubble', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: 'user-desk-batch-1', role: 'user', parts: [textPart('first queued send')] }
    ])
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-desk-batch',
        user_submission_id: 'desk-batch-1',
        user_prompt_deferred: true,
        user_prompt_batch: true
      }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Answered both sends.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Answered both sends.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 51,
          row_ids: [50, 51],
          submission_id: 'desk-batch-1',
          user_row_id: 50,
          user_row_ids: [50]
        }
      }
    })

    // The single stored row joins every send; binding it to the first send's
    // bubble must not stand in for the stored joined prompt.
    expect(hydrate).toHaveBeenCalledWith(3, STORED, SID)
  })

  it('draws messages queued behind a turn above their own reply while it runs, then reads the stored row', () => {
    const hydrate = vi.fn(async () => undefined)
    const h = renderMessageStream(SID, {
      hydrateFromStoredSession: hydrate,
      states: seededState([
        { id: 'user-first', role: 'user', rowId: 1, parts: [textPart('First')] },
        { id: 'assistant-first', role: 'assistant', rowId: 2, parts: [textPart('First answer.')] }
      ])
    })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-queued',
        user_submission_id: 'desk-queued-1',
        user_text: 'Second\n\nThird',
        user_prompt_deferred: true,
        user_prompt_batch: true
      }
    })
    h.handleEvent({ session_id: SID, type: 'message.interim', payload: { text: 'Looking.' } })

    expect(h.state().messages.map(message => [message.role, chatMessageText(message)])).toEqual([
      ['user', 'First'],
      ['assistant', 'First answer.'],
      ['user', 'Second\n\nThird'],
      ['assistant', 'Looking.']
    ])

    h.handleEvent({ session_id: SID, type: 'message.complete', payload: { text: 'Second answer.' } })
    expect(hydrate).toHaveBeenCalledWith(3, STORED, SID)
  })

  it('shows the next peer prompt when an older unbound user bubble from a different submission sits at the tail', () => {
    const states = seededState([
      { id: 'user-old-sub', role: 'user', parts: [textPart('Earlier heartbeat-settled prompt')] }
    ])
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-next-peer',
        user_submission_id: 'new-sub',
        user_text: 'Fresh mobile prompt'
      }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Answered.' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Answered.',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 4,
          row_ids: [3, 4],
          submission_id: 'new-sub',
          user_row_id: 3,
          user_row_ids: [3]
        }
      }
    })

    const users = h.state().messages.filter(m => m.role === 'user')
    expect(users).toHaveLength(2)
    expect(users[0].rowId).toBeUndefined()
    expect(users[1].id).toBe('user-new-sub')
    expect(users[1].rowId).toBe(3)
  })

  it('appends a Mobile prompt that starts ahead of a pending Desktop send without stealing the Desktop bubble rowId', () => {
    const states = seededState([
      { id: 'user-desk', submissionId: 'desk', role: 'user', parts: [textPart('Desktop draft')] }
    ])
    const seeded = states.get(SID)
    if (seeded) {
      states.set(SID, { ...seeded, awaitingResponse: true, turnLive: false })
    }
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-mob-first',
        user_submission_id: 'mob-first',
        user_text: 'Mobile landed first'
      }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Mobile reply' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Mobile reply',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 4,
          row_ids: [3, 4],
          submission_id: 'mob-first',
          user_row_id: 3,
          user_row_ids: [3]
        }
      }
    })

    const users = h.state().messages.filter(m => m.role === 'user')
    expect(users).toHaveLength(2)
    expect(users[0].id).toBe('user-desk')
    expect(users[0].rowId).toBeUndefined()
    expect(users[1].id).toBe('user-mob-first')
    expect(users[1].rowId).toBe(3)
  })

  it('does not bind a deferred peer turn rowId onto an unrelated local optimistic Desktop bubble', () => {
    const hydrate = vi.fn(async () => undefined)
    const states = seededState([
      { id: 'user-desk', submissionId: 'desk', role: 'user', parts: [textPart('Desktop draft')] }
    ])
    const seeded = states.get(SID)
    if (seeded) {
      states.set(SID, { ...seeded, awaitingResponse: true, turnLive: false })
    }
    const h = renderMessageStream(SID, { hydrateFromStoredSession: hydrate, states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: {
        turn_id: 'turn-mob-deferred',
        user_submission_id: 'mob-deferred',
        user_prompt_deferred: true
      }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'Deferred reply' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'Deferred reply',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 6,
          row_ids: [5, 6],
          submission_id: 'mob-deferred',
          user_row_id: 5,
          user_row_ids: [5]
        }
      }
    })

    expect(h.state().messages.find(m => m.id === 'user-desk')?.rowId).toBeUndefined()
    expect(hydrate).toHaveBeenCalledTimes(1)
  })

  // Stored order is start order. `acked`: the send's receipt already bound its stored row.
  it.each([{ acked: false }, { acked: true }])(
    'draws a turn another window ran first above the message sent from here (acked: $acked)',
    ({ acked }) => {
      const states = seededState([
        { id: '1-user', role: 'user', rowId: 1, parts: [textPart('U1')] },
        { id: '2-assistant', role: 'assistant', rowId: 2, parts: [textPart('A1')] },
        { id: 'user-mine', submissionId: 'mine', role: 'user', parts: [textPart('U3')], ...(acked && { rowId: 5 }) }
      ])

      states.set(SID, { ...states.get(SID)!, awaitingResponse: true, busy: true })
      noteSentSubmission('mine')

      const h = renderMessageStream(SID, { states })
      const shown = () => h.state().messages.map(message => chatMessageText(message))

      const receipt = (user: number, submission: string) => ({
        complete: true,
        final_assistant_row_id: user + 1,
        row_ids: [user, user + 1],
        submission_id: submission,
        user_row_id: user,
        user_row_ids: [user]
      })

      h.handleEvent({
        session_id: SID,
        type: 'message.start',
        payload: { turn_id: 'turn-theirs', user_submission_id: 'theirs', user_text: 'U2' }
      })
      expect(shown()).toEqual(['U1', 'A1', 'U2', 'U3'])

      h.handleEvent({ session_id: SID, type: 'message.interim', payload: { text: 'A2 so far' } })
      expect(shown()).toEqual(['U1', 'A1', 'U2', 'A2 so far', 'U3'])

      h.handleEvent({
        session_id: SID,
        type: 'message.complete',
        payload: { text: 'A2', persisted_turn: receipt(3, 'theirs') }
      })
      expect(shown()).toEqual(['U1', 'A1', 'U2', 'A2', 'U3'])

      h.handleEvent({
        session_id: SID,
        type: 'message.start',
        payload: { turn_id: 'turn-mine', user_submission_id: 'mine', user_text: 'U3' }
      })
      h.handleEvent({
        session_id: SID,
        type: 'message.complete',
        payload: { text: 'A3', persisted_turn: receipt(5, 'mine') }
      })

      expect(shown()).toEqual(['U1', 'A1', 'U2', 'A2', 'U3', 'A3'])
      expect(h.state().messages.find(message => message.id === 'user-theirs')?.rowId).toBe(3)
      expect(h.state().messages.find(message => message.id === 'user-mine')?.rowId).toBe(5)
    }
  )

  // A window that missed a turn can read it from stored history before the missed events are read back.
  it('draws a missed turn once when stored history already shows it', () => {
    const h = renderMessageStream(SID, {
      states: seededState([
        { id: 'row-3', role: 'user', rowId: 3, submissionId: 'theirs', parts: [textPart('U2')] },
        { id: 'row-4', role: 'assistant', rowId: 4, parts: [textPart('A2')] },
        { id: 'user-mine', role: 'user', submissionId: 'mine', parts: [textPart('U3')] }
      ])
    })

    h.states.set(SID, { ...h.state(), awaitingResponse: true, busy: true })
    noteSentSubmission('mine')

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 'turn-theirs', user_submission_id: 'theirs', user_text: 'U2' }
    })
    h.handleEvent({ session_id: SID, type: 'message.delta', payload: { text: 'A2' } })
    h.handleEvent({
      session_id: SID,
      type: 'message.complete',
      payload: {
        text: 'A2',
        persisted_turn: {
          complete: true,
          final_assistant_row_id: 4,
          row_ids: [3, 4],
          submission_id: 'theirs',
          user_row_id: 3,
          user_row_ids: [3]
        }
      }
    })

    expect(h.state().messages.map(message => message.id)).toEqual(['row-3', 'row-4', 'user-mine'])
  })
})
