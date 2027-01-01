import type { GatewayEvent } from '@hermes/shared'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, chatMessageText, textPart } from '@/lib/chat-messages'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $busy } from '@/store/session'
import { dropSessionState, publishSessionState } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

const SID = RUNTIME_SESSION_ID
const earlier: ChatMessage[] = [
  { id: 'u1', role: 'user', rowId: 1, parts: [textPart('Earlier')] },
  { id: 'a1', role: 'assistant', rowId: 2, parts: [textPart('Answer')] }
]
const theirs = { turn_id: 't2', user_submission_id: 'peer', user_text: 'Theirs' }

let runs = 0

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  $queuedPromptsBySession.set({})
  $busy.set(false)
})

afterEach(() => {
  cleanup()
  dropSessionState(SID)
  $queuedPromptsBySession.set({})
  $busy.set(false)
})

async function sentAndWaiting(history = earlier) {
  let handle: HarnessHandle | null = null
  let mine = ''
  const run = ++runs

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'prompt.submit') {
      mine = String(params?.submission_id)
    }

    return (
      method === 'session.redirect'
        ? { status: 'redirected', submission_id: 'correction' }
        : method === 'session.steer'
          ? { status: 'queued' }
          : {}
    ) as never
  })

  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      seedMessages={history}
    />
  )
  const h = handle!
  await h.submitText('Mine')
  expect(mine).not.toBe('')

  const send = (type: string, payload: Record<string, unknown>, frame: Record<string, unknown> = {}) =>
    h.handleEvent({ session_id: SID, type, payload, ...frame } as GatewayEvent)

  const admission = `adm-${run}`
  const stamp = { admission_id: admission, authority_epoch: 1, execution_generation: 3 }

  return {
    h,
    send,
    turn: (type: string, payload: Record<string, unknown>) => send(type, payload, stamp),
    listed: (row: Record<string, unknown>) =>
      send('session.info', {
        stored_session_id: SID,
        running: false,
        execution_generation: 2,
        pending_submissions: [{ admission_id: admission, status: 'queued', user: 'hidden words', ...row }]
      }),
    shown: () =>
      h
        .state()
        .messages.slice(history.length)
        .map(message => chatMessageText(message))
  }
}

describe('a turn that starts ahead of a message sent here', () => {
  it.each([
    [0, 'file.attach'],
    [60_000, 'file.attach'],
    [60_000, 'prompt.submit']
  ] as const)(
    'keeps a listed hidden turn above an attachment send after %i ms during %s',
    async (waited, startDuring) => {
      let h!: HarnessHandle
      const stamp = {
        session_id: SID,
        admission_id: `hidden-while-staging-${waited}-${startDuring}`,
        authority_epoch: 1,
        execution_generation: 3
      }
      const requestGateway = vi.fn(async (method: string) => {
        if (method === 'file.attach') {
          vi.setSystemTime(Date.now() + waited)
          h.handleEvent({
            session_id: SID,
            type: 'session.info',
            payload: {
              stored_session_id: SID,
              running: false,
              execution_generation: 2,
              pending_submissions: [
                { admission_id: stamp.admission_id, input_id: 'other', status: 'queued', display_kind: 'hidden' }
              ]
            }
          } as GatewayEvent)
        }
        if (method === startDuring) {
          h.handleEvent({ ...stamp, type: 'message.start', payload: { turn_id: 'other' } })
          h.handleEvent({ ...stamp, type: 'message.complete', payload: { text: 'Reply' } })
        }

        return (method === 'file.attach' ? { attached: true, ref_text: '@file:notes.txt' } : {}) as never
      })

      await actRender(
        <Harness
          onReady={handle => (h = handle)}
          refreshSessions={async () => undefined}
          requestGateway={requestGateway}
        />
      )
      const ok = await h.submitText('Mine', {
        attachments: [{ id: 'notes', kind: 'file', label: 'notes.txt', path: '/work/notes.txt' }]
      })

      vi.useRealTimers()
      expect(ok).toBe(true)
      expect(h.state().messages.map(message => chatMessageText(message))).toEqual(['Reply', 'Mine'])
    }
  )

  it('goes above that message when a notice landed below it', async () => {
    const chat = await sentAndWaiting()

    chat.send('review.summary', { text: 'Memory updated' })
    chat.send('message.start', theirs)
    expect(chat.shown()).toEqual(['review:Memory updated', 'Theirs', 'Mine'])

    chat.send('message.complete', { text: 'Reply' })
    expect(chat.shown()).toEqual(['review:Memory updated', 'Theirs', 'Reply', 'Mine'])
  })

  it('keeps a correction typed into it inside it', async () => {
    const chat = await sentAndWaiting()

    chat.send('message.start', theirs)
    chat.send('message.interim', { text: 'Draft' })
    expect(await chat.h.redirectPrompt('Correction')).toBe(true)
    chat.send('message.complete', {
      text: 'Corrected',
      persisted_turn: {
        complete: true,
        final_assistant_row_id: 6,
        row_ids: [3, 4, 5, 6],
        submission_id: 'peer',
        user_row_id: 3,
        user_row_ids: [3, 5]
      }
    })

    expect(chat.shown()).toEqual(['Theirs', 'Draft', 'Correction', 'Corrected', 'Mine'])
    expect(chat.h.state().messages.find(message => chatMessageText(message) === 'Correction')?.rowId).toBe(5)
  })

  it('keeps the notice of a typed /steer inside it', async () => {
    const chat = await sentAndWaiting()

    chat.send('message.start', theirs)
    chat.send('message.delta', { text: 'Draft' })
    publishSessionState(SID, chat.h.state())
    await chat.h.submitText('/steer use the other file')
    const notice = chat.shown().find(text => text.includes('use the other file'))
    expect(notice).toBeDefined()

    chat.send('message.complete', { text: 'Corrected' })
    expect(chat.shown()).toEqual(['Theirs', 'Draft', notice, 'Corrected', 'Mine'])
  })

  it.each([
    ['a goal continuation', { automation: true, input_id: '["goal-continuation","route","1:n"]' }],
    ['a hidden turn another window sent', { display_kind: 'hidden', input_id: 'peer-hidden' }]
  ])('goes above that message when it is %s', async (_name, row) => {
    const chat = await sentAndWaiting()

    chat.listed(row)
    chat.turn('message.start', { turn_id: 't2' })
    chat.turn('message.complete', { text: 'Goal reply' })

    expect(chat.shown()).toEqual(['Goal reply', 'Mine'])
  })

  it.each([
    [
      'a background result, which older gateways batch with it',
      { automation: true, input_id: '["completion","proc","1"]' }
    ],
    ['unknown', null]
  ])('stays below that message when the unnamed turn is %s', async (_name, listed) => {
    const chat = await sentAndWaiting()

    if (listed) {
      chat.listed(listed)
    }

    chat.turn('message.start', { turn_id: 't2' })
    chat.turn('message.complete', { text: 'Reply' })

    expect(chat.shown()).toEqual(['Mine', 'Reply'])
  })

  it('stays below that message when it is a batch that may carry it', async () => {
    const chat = await sentAndWaiting()

    chat.send('review.summary', { text: 'Memory updated' })
    chat.send('message.start', { ...theirs, user_prompt_batch: true, user_prompt_deferred: true })
    chat.send('message.complete', { text: 'Reply' })

    expect(chat.shown()).toEqual(['Mine', 'review:Memory updated', 'Theirs', 'Reply'])
  })

  it('draws its prompt below an earlier prompt that got no reply', async () => {
    const chat = await sentAndWaiting(earlier.slice(0, 1))

    chat.send('review.summary', { text: 'Memory updated' })
    chat.send('message.start', theirs)

    expect(chat.shown()).toEqual(['review:Memory updated', 'Theirs', 'Mine'])
  })

  it.each([
    ['a hidden turn', earlier, { turn_id: 't2' }],
    ['a hidden turn in an empty chat', [], { turn_id: 't2' }],
    [
      'a turn whose long prompt is not sent',
      earlier,
      { turn_id: 't2', user_submission_id: 'peer', user_prompt_deferred: true }
    ]
  ])('drops only the reply of %s when it is refused', async (_name, history, start) => {
    const chat = await sentAndWaiting(history)

    chat.listed({ display_kind: 'hidden', input_id: 'peer-hidden' })
    chat.turn('message.start', start)
    chat.turn('message.delta', { text: 'Draft' })
    chat.turn('message.complete', {
      status: 'error',
      error: 'refused',
      failure_reason: 'content_policy_blocked',
      error_surface: { layer: 'provider', code: 'content_policy_blocked', retryable: false }
    })

    expect(chat.h.state().messages.map(message => chatMessageText(message))).toEqual([
      ...history.map(message => chatMessageText(message)),
      'Mine'
    ])
  })

  it('keeps the reply of a hidden turn apart from the same reply before it', async () => {
    const chat = await sentAndWaiting()

    chat.listed({ display_kind: 'hidden', input_id: 'peer-hidden' })
    chat.turn('message.start', { turn_id: 't2' })
    chat.turn('message.complete', { text: 'Answer' })

    expect(chat.shown()).toEqual(['Answer', 'Mine'])
  })

  it('keeps the reply of a stopped hidden turn apart from the reply before it', async () => {
    const chat = await sentAndWaiting()

    chat.listed({ display_kind: 'hidden', input_id: 'peer-hidden' })
    chat.turn('message.start', { turn_id: 't2' })
    await chat.h.cancelRun()
    chat.turn('message.complete', { status: 'interrupted', text: 'Answer, continued' })

    expect(chat.shown()).toEqual(['Answer, continued', 'Mine'])
  })

  it('records how long a stopped hidden turn ran', async () => {
    const chat = await sentAndWaiting()

    chat.listed({ display_kind: 'hidden', input_id: 'peer-hidden' })
    chat.turn('message.start', { turn_id: 't2' })
    chat.turn('message.interim', { text: 'Draft' })
    await chat.h.cancelRun()

    expect(chat.shown()).toEqual(['Draft', 'Mine'])
    expect(chat.h.state().messages[2].durationS).toBeGreaterThan(0)
  })
})
