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

it('deduplicates an unbound live background card against a mid-turn REST refresh and warm-resume message.start replay', async () => {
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

  // Warm resume / reconnect (streamTurnId null) replaying message.start onto hydrated history keeps 1 card.
  h.states.set(SID, { ...h.state(), messages: refreshed, streamTurnId: null })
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
