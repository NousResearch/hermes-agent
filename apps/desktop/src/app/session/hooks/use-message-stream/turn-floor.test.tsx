import type { GatewayEvent } from '@hermes/shared'
import { cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { type ChatMessage, chatMessageText, textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { noteSentSubmission } from '@/store/sent-submissions'

import { renderMessageStream } from './test-harness'

const SID = 'sess-floor'
const mine: ChatMessage = { id: 'user-mine', role: 'user', submissionId: 'mine', parts: [textPart('Mine')] }
const stored: ChatMessage[] = [
  { id: 'row-1', role: 'user', rowId: 1, parts: [textPart('Earlier')] },
  { id: 'row-2', role: 'user', rowId: 2, parts: [textPart('Steer')] },
  { id: 'row-3', role: 'assistant', rowId: 3, parts: [textPart('Answer')] }
]
const livePrompt: ChatMessage = { id: 'user-a', role: 'user', parts: [textPart('Earlier')] }
const liveReply: ChatMessage = { id: 'assistant-stream-1', role: 'assistant', parts: [textPart('Answer')] }

afterEach(cleanup)

describe('a turn drawn above a waiting send without a prompt of its own', () => {
  it.each([
    [
      'its receipt names',
      [
        { ...livePrompt, rowId: 1 },
        { ...liveReply, rowId: 3 }
      ]
    ],
    ['only its prompt names', [{ ...livePrompt, rowId: 1 }, liveReply]],
    ['nothing names', [livePrompt, liveReply]]
  ] as [string, ChatMessage[]][])('leaves the exchange before it alone after a re-read (%s)', (_name, before) => {
    const states = new Map<string, ClientSessionState>([
      [
        SID,
        {
          ...createClientSessionState(),
          storedSessionId: 'stored',
          messages: [...before, mine],
          awaitingResponse: true,
          busy: true
        }
      ]
    ])

    noteSentSubmission('mine')
    const h = renderMessageStream(SID, { states })
    const send = (type: string, payload: Record<string, unknown>) =>
      h.handleEvent({ session_id: SID, type, payload } as GatewayEvent)

    send('message.start', { turn_id: 't2', user_submission_id: 'peer', user_prompt_deferred: true })
    send('message.interim', { text: 'Draft' })
    states.set(SID, { ...h.state(), messages: [...stored, ...h.state().messages.slice(2)] })
    send('message.complete', { status: 'error', error: 'refused', failure_reason: 'content_policy_blocked' })

    expect(h.state().messages.map(message => chatMessageText(message))).toEqual(['Earlier', 'Steer', 'Answer', 'Mine'])
  })

  it('keeps none of the messages before it beside the transcript', () => {
    const states = new Map<string, ClientSessionState>([
      [
        SID,
        {
          ...createClientSessionState(),
          storedSessionId: 'stored',
          messages: [...stored, mine],
          awaitingResponse: true,
          busy: true
        }
      ]
    ])

    noteSentSubmission('mine')
    const h = renderMessageStream(SID, { states })

    h.handleEvent({
      session_id: SID,
      type: 'message.start',
      payload: { turn_id: 't2', user_submission_id: 'peer', user_prompt_deferred: true }
    } as GatewayEvent)

    const { messages, ...kept } = h.state()

    expect(messages).toHaveLength(4)
    expect(JSON.stringify(kept)).not.toContain('Earlier')
  })
})
