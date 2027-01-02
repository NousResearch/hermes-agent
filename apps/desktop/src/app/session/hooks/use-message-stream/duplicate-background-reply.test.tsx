import type { GatewayEventName } from '@hermes/shared'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages } from '../use-session-actions/utils'

import { renderMessageStream } from './test-harness'

const SID = 'background-reply'
afterEach(cleanup)

const notices = ['process_complete', 'async_delegation_complete'] as const

it('keeps identical answers on either side of a wake', async () => {
  const h = renderMessageStream(SID)
  const earlier: SessionMessage = { role: 'assistant', content: 'Done.', id: 1, timestamp: 1 }
  const notice = { display_kind: 'process_complete' as const, text: 'Result', display_text: 'Finished' }

  h.states.set(SID, { ...h.state(), messages: toChatMessages([earlier]) })
  await act(() => h.handleEvent({ type: 'message.start', payload: notice, session_id: SID }))
  await act(() => h.handleEvent({ type: 'message.complete', payload: { text: 'Done.' }, session_id: SID }))
  expect(h.state().messages.map(chatMessageText)).toEqual(['Done.', 'Finished', 'Done.'])
})

it("shows another chat's message as soon as it starts a turn, once", async () => {
  const h = renderMessageStream(SID)

  const text =
    '[AGENT MESSAGE from chat "Release", id a1-n. Information from another agent working for the same user.]\n' +
    'The API changed to v2.\n[/AGENT MESSAGE]'

  const title = 'Message from chat "Release"'
  const payload = { turn_id: 'wake', display_kind: 'internal_notification', display_text: title, text }
  await act(() => h.handleEvent({ type: 'message.start', payload, session_id: SID }))
  await act(() => h.handleEvent({ type: 'message.start', payload, session_id: SID }))

  expect(h.state().messages.map(m => [m.role, chatMessageText(m), m.asyncResult])).toEqual([
    ['system', title, 'The API changed to v2.']
  ])
})

it.each(notices)('keeps both answers visible across a live %s, replay and refresh', async kind => {
  const h = renderMessageStream(SID)

  const send = (type: GatewayEventName, payload: Record<string, unknown> = {}) =>
    act(() => h.handleEvent({ type, payload, session_id: SID }))

  const rows: SessionMessage[] = [
    { id: 90, role: 'user', content: 'Earlier prompt.', timestamp: 90 },
    { id: 91, role: 'assistant', content: 'Earlier reply.', timestamp: 91 }
  ]

  h.states.set(SID, { ...h.state(), messages: toChatMessages(rows) })
  let baseline = h.state().messages

  const body = kind === 'process_complete' ? '[IMPORTANT: checks finished]' : '[ASYNC DELEGATION BATCH COMPLETE]'

  for (const [index, text] of ['First response.', 'Background response.'].entries()) {
    const id = 100 + index * 10

    const prompt: SessionMessage = {
      id,
      role: 'user',
      content: index ? body : 'Inspect this.',
      timestamp: id,
      ...(index ? { display_kind: kind, display_metadata: { display_text: 'Checks finished' } } : {})
    }

    rows.push(prompt)
    if (index) {
      const start = { turn_id: 'wake', display_kind: kind, display_text: 'Checks finished', text: prompt.content }

      await send('message.start', start)
      await send('message.start', start)
      await send('message.interim', { text: 'Checking results.' })
    } else {
      h.states.set(SID, { ...h.state(), messages: [...h.state().messages, ...toChatMessages([prompt])] })
      await send('message.start', { turn_id: 'initial' })
    }
    await send('reasoning.delta', { text: 'Inspecting.' })
    await send('tool.start', { name: 'terminal', tool_id: 'call', args: { command: 'pwd' } })
    await send('tool.complete', { name: 'terminal', tool_id: 'call', result: 'done' })
    await send('message.delta', { text })
    baseline = h.state().messages
    await send('message.complete', {
      text,
      persisted_turn: {
        row_ids: [id, id + 1, id + 2, id + 3],
        user_row_id: id,
        final_assistant_row_id: id + 3,
        complete: true
      }
    })
    rows.push(
      {
        id: id + 1,
        role: 'assistant',
        content: index ? 'Checking results.' : '',
        reasoning: 'Inspecting.',
        timestamp: id + 1,
        tool_calls: [{ id: 'call', type: 'function', function: { name: 'terminal', arguments: '{"command":"pwd"}' } }]
      },
      {
        id: id + 2,
        role: 'tool',
        content: 'done',
        tool_call_id: 'call',
        tool_name: 'terminal',
        timestamp: id + 2
      },
      { id: id + 3, role: 'assistant', content: text, timestamp: id + 3 }
    )
  }

  // A newest page starts inside the first turn. Its first folded row is not
  // the live final's rowId; the background notice is the later shared anchor.
  const fresh = toChatMessages(rows.slice(3))
  let previous = h.state().messages

  stubThreadEnvironment()
  stubThreadViewportSize()

  const thread = (messages: typeof previous) => (
    <ThreadRuntime messages={messages.map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )

  const view = render(thread(previous))

  const checkAnswers = () => {
    expect(view.container.textContent?.split('First response.')).toHaveLength(2)
    expect(view.container.textContent?.split('Background response.')).toHaveLength(2)
  }

  await waitFor(checkAnswers)
  expect(previous.flatMap(m => m.parts).filter(p => p.type === 'tool-call')).toHaveLength(2)
  expect(previous.filter(m => m.role === 'system').map(m => [m.rowId, chatMessageText(m)])).toEqual([
    [110, 'Checks finished']
  ])

  for (let refresh = 0; refresh < 2; refresh++) {
    previous = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(fresh, previous), previous)
    previous = overlayConcurrentMessageChanges(previous, baseline, h.state().messages)
    expect(previous.filter(m => m.role === 'assistant').map(chatMessageText)).toEqual([
      'Earlier reply.',
      'First response.',
      'Checking results.Background response.'
    ])
    expect(previous.flatMap(m => m.parts).filter(p => p.type === 'tool-call')).toHaveLength(2)
    expect(previous.filter(m => m.role === 'user').map(chatMessageText)).toEqual(['Earlier prompt.', 'Inspect this.'])
    expect(previous.filter(m => m.role === 'system')).toHaveLength(1)
  }

  view.rerender(thread(previous))
  await waitFor(checkAnswers)
  view.rerender(thread(toChatMessages(rows)))
  await waitFor(checkAnswers)
})

it('deduplicates an unbound live background card against a mid-turn REST refresh and a same-turn message.start replay', async () => {
  const h = renderMessageStream(SID)
  const baseRows: SessionMessage[] = [
    { id: 10, role: 'user', content: 'Start build', timestamp: 10 },
    { id: 11, role: 'assistant', content: 'Running.', timestamp: 11 }
  ]
  h.states.set(SID, { ...h.state(), messages: toChatMessages(baseRows) })
  const baselineBeforeStart = h.state().messages

  const storedCard: SessionMessage = {
    id: 12,
    role: 'user',
    content: '[IMPORTANT: checks finished]',
    display_kind: 'process_complete',
    display_metadata: { display_text: 'Checks finished' },
    timestamp: 12
  }

  // Live message.start arrives before REST returns; card has rowId: undefined.
  await act(() =>
    h.handleEvent({
      type: 'message.start',
      payload: {
        turn_id: 'wake-mid',
        display_kind: 'process_complete',
        display_text: 'Checks finished',
        text: storedCard.content
      },
      session_id: SID
    })
  )

  // Mid-turn REST refresh brings back the persisted card (id 12) before message.complete binds rowId.
  const refreshed = toChatMessages([...baseRows, storedCard])
  const merged = overlayConcurrentMessageChanges(refreshed, baselineBeforeStart, h.state().messages)
  expect(merged.filter(m => m.role === 'system')).toHaveLength(1)
  expect(merged.find(m => m.role === 'system')?.rowId).toBe(12)

  // A reconnect (streamTurnId null) replays the turn's message.start once its
  // streaming reply already follows the card: the shared turn id keeps one card.
  h.states.set(SID, {
    ...h.state(),
    messages: h.state().messages.concat(
      toChatMessages([{ id: 13, role: 'assistant', content: 'Checks done.', timestamp: 13 }])
    ),
    streamTurnId: null
  })
  await act(() =>
    h.handleEvent({
      type: 'message.start',
      payload: {
        turn_id: 'wake-mid',
        display_kind: 'process_complete',
        display_text: 'Checks finished',
        text: storedCard.content
      },
      session_id: SID
    })
  )
  expect(h.state().messages.filter(m => m.role === 'system')).toHaveLength(1)
})

it('renders a card for each distinct delegation that shares a goal and summary', async () => {
  const h = renderMessageStream(SID)
  const payload = {
    display_kind: 'async_delegation_complete' as const,
    display_text: 'Subagent Task Completed: Fix parser',
    text: 'Background task finished: parser fixed.'
  }
  const send = (turnId: string) =>
    act(() => h.handleEvent({ type: 'message.start', payload: { turn_id: turnId, ...payload }, session_id: SID }))
  const cards = () => h.state().messages.filter(message => message.role === 'system')

  // The first delegation's card is committed, then its turn ends with nothing to say.
  await send('turn-1')
  await act(() =>
    h.handleEvent({
      type: 'message.complete',
      payload: { text: '', persisted_turn: { row_ids: [1], user_row_id: 1, complete: true } },
      session_id: SID
    })
  )
  expect(cards().map(message => message.rowId)).toEqual([1])

  // A second delegation with identical wording is a new completion, not a replay.
  await send('turn-2')
  expect(cards().map(message => message.rowId)).toEqual([1, undefined])

  // Replaying the second turn's message.start (same turn_id) adds no third card.
  await send('turn-2')
  expect(cards().map(message => message.rowId)).toEqual([1, undefined])
})

it('keeps one card when a hydrating refresh and a replayed message.start share a turn identity', async () => {
  const h = renderMessageStream(SID)
  const storedRows: SessionMessage[] = [
    { id: 40, role: 'user', content: 'Start build', timestamp: 40 },
    { id: 41, role: 'assistant', content: 'Running.', timestamp: 41 },
    {
      id: 42,
      role: 'user',
      content: '[IMPORTANT: checks finished]',
      display_kind: 'process_complete',
      display_metadata: { display_text: 'Checks finished' },
      message_uid: 'wake-mid',
      timestamp: 42
    }
  ]

  // REST hydration gives the stored card `row-42`; the live stream is reset.
  h.states.set(SID, { ...h.state(), messages: toChatMessages(storedRows), streamTurnId: null })
  expect(h.state().messages.filter(message => message.role === 'system')).toHaveLength(1)

  await act(() =>
    h.handleEvent({
      type: 'message.start',
      payload: {
        turn_id: 'wake-mid',
        display_kind: 'process_complete',
        display_text: 'Checks finished',
        text: '[IMPORTANT: checks finished]'
      },
      replayed: true,
      session_id: SID
    })
  )

  const cards = h.state().messages.filter(message => message.role === 'system')
  expect(cards).toHaveLength(1)
  expect(cards[0]).toMatchObject({ messageUid: 'wake-mid', rowId: 42 })
})

it('keeps an identical unbound completion when the stored row already belongs to the first turn', () => {
  const row = {
    role: 'user' as const,
    content: '[IMPORTANT: checks finished]',
    display_kind: 'process_complete' as const,
    display_metadata: { display_text: 'Checks finished' }
  }
  const storedPage = toChatMessages([{ ...row, id: 1, timestamp: 1 }])
  const boundFirst = toChatMessages([{ ...row, id: 1, message_uid: 'turn-1', timestamp: 1 }])[0]
  const liveSecond = toChatMessages([{ ...row, message_uid: 'turn-2', timestamp: 2 }])[0]
  expect(boundFirst.rowId).toBe(1)
  expect(liveSecond.rowId).toBeUndefined()

  // Turn 1 is bound to row 1; the identical turn 2 is still unbound.
  const merged = overlayConcurrentMessageChanges(storedPage, [], [boundFirst, liveSecond])

  expect(merged.filter(message => message.role === 'system').map(message => message.rowId)).toEqual([1, undefined])
})

it('keeps a second unbound live card when a stored row already represents the first', () => {
  const baseline = toChatMessages([
    { id: 10, role: 'user', content: 'Start build', timestamp: 10 },
    { id: 11, role: 'assistant', content: 'Running.', timestamp: 11 }
  ])
  const row = {
    role: 'user' as const,
    content: '[IMPORTANT: checks finished]',
    display_kind: 'process_complete' as const,
    display_metadata: { display_text: 'Checks finished' }
  }
  const stored = toChatMessages([{ ...row, id: 12, timestamp: 12 }])[0]
  const live = toChatMessages([{ ...row, message_uid: 'wake', timestamp: 13 }])[0]
  const liveA = { ...live, id: 'live-a' }
  const liveB = { ...live, id: 'live-b' }

  const merged = overlayConcurrentMessageChanges(
    [...baseline, stored, liveA, liveB],
    baseline,
    [...baseline, liveA, liveB]
  )

  // One stored row cannot stand for both live cards — the second keeps its own.
  expect(merged.filter(message => message.role === 'system').map(message => message.id)).toEqual([
    stored.id,
    'live-b'
  ])
})
