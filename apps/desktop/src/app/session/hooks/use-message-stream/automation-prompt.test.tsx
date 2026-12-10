import type { GatewayEventName } from '@hermes/shared'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { preserveLocalPendingTurnMessages } from '../use-session-actions/utils'

import { automationPromptRows } from './automation-prompt'
import { type MessageStreamHarness, renderMessageStream } from './test-harness'

// A background process that finished while a turn ran wakes its notice turn the moment that turn
// ends. Its message.start carries the async-result card; the desktop drew none, so the woken turn
// streamed on as part of the reply before it, its first thought landed after the answer, and the
// settled response showed only "Worked for …" until a transcript read brought the stored row in.

const SID = 'automation-prompt'
const NOTICE = '[IMPORTANT: Background process proc_1 completed normally (exit code 0).\nOutput:\nrendered]'
const CARD = 'Background Process Finished: render'

afterEach(cleanup)

let h: MessageStreamHarness

const send = (type: GatewayEventName, payload: Record<string, unknown> = {}) =>
  act(() => h.handleEvent({ type, payload, session_id: SID }))

async function answerThenNotice() {
  h = renderMessageStream(SID)
  h.states.set(SID, {
    ...h.state(),
    messages: toChatMessages([{ id: 100, role: 'user', content: 'Render it.', timestamp: 100 }])
  })

  await send('message.start', { turn_id: 'turn-1' })
  await send('reasoning.delta', { text: 'Rendering.' })
  await send('tool.start', { name: 'terminal', tool_id: 'call-1', args: { command: 'render' } })
  await send('tool.complete', { name: 'terminal', tool_id: 'call-1', result: 'started' })
  await send('message.delta', { text: 'The render is done.' })
  await send('message.complete', { text: 'The render is done.' })
  await send('session.info', { running: false })

  await send('message.start', { turn_id: 'turn-2', display_kind: 'process_complete', display_text: CARD, text: NOTICE })
  await send('reasoning.delta', { text: 'Already reported.' })
  await send('message.delta', { text: 'Nothing new in that notice.' })
  await send('message.complete', { text: 'Nothing new in that notice.' })
  await send('session.info', { running: false })
}

async function rendered(messages: ChatMessage[]): Promise<string> {
  stubThreadEnvironment()
  stubThreadViewportSize()

  const view = render(
    <ThreadRuntime messages={messages.map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )

  await waitFor(() => expect(view.container.textContent).toContain('Nothing new in that notice.'))

  return view.container.textContent ?? ''
}

const count = (text: string, part: string) => text.split(part).length - 1

describe('automation turn prompt', () => {
  it('keeps the answer before a woken notice turn out of the "Worked for" fold', async () => {
    await answerThenNotice()

    const text = await rendered(h.state().messages)

    expect(count(text, 'The render is done.')).toBe(1)
    expect(count(text, CARD)).toBe(1)
    expect(count(text, 'Nothing new in that notice.')).toBe(1)
  })

  it('draws the notice once when the stored transcript arrives', async () => {
    await answerThenNotice()

    const stored = toChatMessages([
      { id: 100, role: 'user', content: 'Render it.', timestamp: 100 },
      {
        id: 101,
        role: 'assistant',
        content: '',
        reasoning: 'Rendering.',
        timestamp: 101,
        tool_calls: [
          { id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{"command":"render"}' } }
        ]
      },
      { id: 102, role: 'tool', content: 'started', tool_call_id: 'call-1', tool_name: 'terminal', timestamp: 102 },
      { id: 103, role: 'assistant', content: 'The render is done.', timestamp: 103 },
      {
        id: 104,
        role: 'user',
        content: NOTICE,
        display_kind: 'process_complete',
        display_metadata: JSON.stringify({ gateway_input_owner: 'owner', display_text: CARD }),
        timestamp: 104
      },
      { id: 105, role: 'assistant', content: 'Nothing new in that notice.', timestamp: 105 }
    ] as SessionMessage[])

    const previous = h.state().messages
    const refreshed = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(stored, previous), previous)

    expect(refreshed.filter(m => m.role === 'user').map(chatMessageText)).toEqual(
      stored.filter(m => m.role === 'user').map(chatMessageText)
    )

    const text = await rendered(refreshed)

    expect(count(text, 'The render is done.')).toBe(1)
    expect(count(text, CARD)).toBe(1)
    expect(count(text, 'Nothing new in that notice.')).toBe(1)
  })

  it('adds no row for a plain start or when the prompt is already on screen', () => {
    const prompt = toChatMessages([{ id: 1, role: 'user', content: 'Hi.', timestamp: 1 }])
    const replied = toChatMessages([
      { id: 1, role: 'user', content: 'Hi.', timestamp: 1 },
      { id: 2, role: 'assistant', content: 'Hello.', timestamp: 2 }
    ])

    const card = { display_kind: 'process_complete', display_text: CARD, text: NOTICE }

    expect(automationPromptRows(replied, { turn_id: 't' }, 't')).toEqual([])
    expect(automationPromptRows(replied, { display_kind: 'process_complete', display_text: ' ' }, 't')).toEqual([])
    expect(automationPromptRows(prompt, card, 't')).toEqual([])
    expect(automationPromptRows(replied, card, 't')).toHaveLength(1)
  })
})
