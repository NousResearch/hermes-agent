import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { hermesApi } from '@/api/client'
import { responseTurnWorkFoldSignature } from '@/components/assistant-ui/thread/response-group'
import { type ChatMessage, finalizeInterruptedMessages, textPart, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState, toRuntimeMessage } from '@/lib/chat-runtime'
import { readDesktopFileDataUrl } from '@/lib/desktop-fs'
import { $connection } from '@/store/session'

import {
  appendMidTurnUserMessage,
  applyReloadOptimistic,
  applyRewindOptimistic,
  finalizeStoppedMessages,
  finalizeUserInterruptedMessages,
  planBoundRestore,
  planConfirmedEdit,
  planConfirmedReload,
  planEdit,
  planEditAfterConfirm,
  planReload,
  planRestore,
  rebindSurvivorRowIds,
  revalidateEditPlan,
  runRewindSubmit,
  storedRowForTurn,
  survivorRowIdsFrom,
  truncateSubmitParams
} from './rewind'
import { stoppedTurnState } from './stop-turn'

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn()
}))

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  readDesktopFileDataUrl: vi.fn()
}))

// Recovery resolves the stored session's profile through a gateway ladder the
// unit test does not have: a bare resume is the behavior under test.
vi.mock('../use-session-actions/utils', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveSessionProfile: vi.fn(async () => undefined)
}))

const row = (id: string, role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role,
  parts: [textPart(text)],
  ...extra
})

type MidTurnState = { interimBoundaryPending: boolean; messages: ChatMessage[]; streamId: null | string }

describe('appendMidTurnUserMessage', () => {
  // #73793: a message typed while a turn streams must land AFTER the assistant
  // output the user had already watched arrive — never spliced above it.
  it('appends the mid-turn message after the live assistant output, sealed in place', () => {
    const state: MidTurnState = {
      interimBoundaryPending: false,
      streamId: 'assistant-stream-1',
      messages: [
        row('user-1', 'user', 'long task'),
        row('assistant-stream-1', 'assistant', 'two screens of output', { pending: true })
      ]
    }

    const next = appendMidTurnUserMessage(state, row('user-2', 'user', 'urgently'))

    expect(next.messages.map(message => message.id)).toEqual(['user-1', 'assistant-stream-1', 'user-2'])
    // The sealed bubble stops streaming; the turn's next delta seeds a fresh
    // bubble BELOW the correction instead of mutating the one above it.
    expect(next.messages[1]).toMatchObject({ pending: false, interim: true })
    expect(next.streamId).toBeNull()
    expect(next.interimBoundaryPending).toBe(true)
  })

  // #83151: the retired insert-before splice fell back to the LAST assistant
  // row anywhere in the transcript when the stream id was stale, landing the
  // new prompt mid-thread. A stale/missing stream id must append at the tail.
  it('appends at the live tail when the stream id is stale or missing', () => {
    const state: MidTurnState = {
      interimBoundaryPending: false,
      streamId: 'assistant-stream-stale',
      messages: [
        row('user-1', 'user', 'old prompt'),
        row('assistant-1', 'assistant', 'old committed reply'),
        row('user-2', 'user', 'newer prompt'),
        row('assistant-2', 'assistant', 'newer committed reply')
      ]
    }

    const next = appendMidTurnUserMessage(state, row('user-3', 'user', 'mid-turn note'))

    expect(next.messages.map(message => message.id)).toEqual([
      'user-1',
      'assistant-1',
      'user-2',
      'assistant-2',
      'user-3'
    ])
    expect(next.messages.at(-1)?.id).toBe('user-3')
    expect(next.interimBoundaryPending).toBe(false)
  })

  it('drops an empty pending stream placeholder instead of sealing it', () => {
    const state: MidTurnState = {
      interimBoundaryPending: false,
      streamId: 'assistant-stream-1',
      messages: [
        row('user-1', 'user', 'task'),
        { id: 'assistant-stream-1', role: 'assistant', parts: [], pending: true }
      ]
    }

    const next = appendMidTurnUserMessage(state, row('user-2', 'user', 'correction'))

    expect(next.messages.map(message => message.id)).toEqual(['user-1', 'user-2'])
    expect(next.streamId).toBeNull()
    expect(next.interimBoundaryPending).toBe(false)
  })
})

describe('truncateSubmitParams', () => {
  it('omits truncation fields when no ordinal is set', () => {
    expect(truncateSubmitParams(undefined)).toEqual({})
  })

  it('confirms intent for every ordinal, and the empty edge only for ordinal 0', () => {
    expect(truncateSubmitParams(0)).toEqual({
      confirm_truncate: true,
      truncate_before_user_ordinal: 0,
      confirm_empty_truncate: true
    })
    expect(truncateSubmitParams(1)).toEqual({
      confirm_truncate: true,
      truncate_before_user_ordinal: 1
    })
  })

  it('includes truncate_before_row_id when passed', () => {
    expect(truncateSubmitParams(1, 'msg-123', 456)).toEqual({
      confirm_truncate: true,
      truncate_before_user_ordinal: 1,
      truncate_before_message_id: 'msg-123',
      truncate_before_row_id: 456
    })
    expect(truncateSubmitParams(undefined, undefined, 456)).toEqual({
      confirm_truncate: true,
      truncate_before_row_id: 456
    })
  })

  it('drops renderer-synthetic message ids but keeps durable row ids', () => {
    const [stored, legacy] = toChatMessages([
      { role: 'user', content: 'first', row_id: 456 },
      { role: 'user', content: 'second', timestamp: 1723456789.25 }
    ])
    expect(truncateSubmitParams(1, legacy.id)).toEqual({ confirm_truncate: true, truncate_before_user_ordinal: 1 })
    expect(truncateSubmitParams(1, stored.id, stored.rowId)).toEqual({
      confirm_truncate: true,
      truncate_before_user_ordinal: 1,
      truncate_before_row_id: 456
    })
    expect(truncateSubmitParams(0, 'user-1723456789-0', undefined)).toEqual({
      confirm_truncate: true,
      truncate_before_user_ordinal: 0,
      confirm_empty_truncate: true
    })
  })
})

describe('survivorRowIdsFrom', () => {
  it('returns undefined when the field is absent or not an array (older gateway)', () => {
    expect(survivorRowIdsFrom(undefined)).toBeUndefined()
    expect(survivorRowIdsFrom({ status: 'streaming' })).toBeUndefined()
    expect(survivorRowIdsFrom({ survivor_user_row_ids: 'nope' })).toBeUndefined()
  })

  it('keeps integer ids and nulls anything else', () => {
    expect(survivorRowIdsFrom({ survivor_user_row_ids: [7, null, 9.5, '11', 12] })).toEqual([7, null, null, null, 12])
  })

  it('prefers the explicit old-to-new row id map', () => {
    const parsed = survivorRowIdsFrom({
      survivor_user_row_ids: [100, 200],
      survivor_row_id_map: { '11': 101, '21': 201, '31': null }
    })

    expect(parsed).toEqual(
      new Map([
        [11, 101],
        [21, 201],
        [31, null]
      ])
    )
  })
})

describe('rebindSurvivorRowIds', () => {
  const user = (id: string, rowId?: number, hidden?: boolean): ChatMessage => ({
    id,
    role: 'user',
    parts: [textPart(`text ${id}`)],
    ...(rowId !== undefined ? { rowId } : {}),
    ...(hidden ? { hidden } : {})
  })

  const assistant = (id: string, rowId?: number): ChatMessage => ({
    id,
    role: 'assistant',
    parts: [textPart(`reply ${id}`)],
    ...(rowId !== undefined ? { rowId } : {})
  })

  it('rebinds surviving visible user turns positionally and clears the resubmitted turn', () => {
    // Post-rewind state: two survivors + the resubmitted turn (stale rowId 5).
    const messages = [user('u0', 1), assistant('a0', 2), user('u1', 3), assistant('a1', 4), user('u2', 5)]
    const rebound = rebindSurvivorRowIds(messages, [7, 9])

    expect(rebound[0].rowId).toBe(7)
    expect(rebound[2].rowId).toBe(9)
    // Resubmitted turn is past the survivor list — its durable id doesn't
    // exist yet, and keeping the stale one would 4018 the next rewind.
    expect(rebound[4].rowId).toBeUndefined()
    // Assistant rows are untouched (only user turns are rewind targets).
    expect(rebound[1].rowId).toBe(2)
  })

  it('clears the cached id for null entries instead of keeping a stale one', () => {
    const messages = [user('u0', 1), user('u1', 3)]
    const rebound = rebindSurvivorRowIds(messages, [null, 9])

    expect(rebound[0].rowId).toBeUndefined()
    expect(rebound[1].rowId).toBe(9)
  })

  it('skips hidden user turns — same visible-user filter as the ordinal math', () => {
    const messages = [user('u0', 1), user('hidden', 2, true), user('u1', 3)]
    const rebound = rebindSurvivorRowIds(messages, [7, 9])

    expect(rebound[0].rowId).toBe(7)
    expect(rebound[1].rowId).toBe(2) // hidden: untouched
    expect(rebound[2].rowId).toBe(9)
  })

  it('preserves object identity when nothing changes', () => {
    const messages = [user('u0', 7)]

    expect(rebindSurvivorRowIds(messages, [7])[0]).toBe(messages[0])
  })

  it('rebinds a paged tail by previous row id instead of global position', () => {
    const messages = [
      user('archived-u250', 800),
      user('tail-u298', 901),
      assistant('tail-a298', 902),
      user('edited', 903)
    ]

    const rebound = rebindSurvivorRowIds(
      messages,
      new Map([
        [901, 1001],
        [902, 1002],
        [903, null]
      ])
    )

    expect(rebound[0]).toBe(messages[0])
    expect(rebound[0].rowId).toBe(800)
    expect(rebound[1].rowId).toBe(1001)
    expect(rebound[2].rowId).toBe(1002)
    expect(rebound[3].rowId).toBeUndefined()
  })
})

describe('finalizeInterruptedMessages', () => {
  it('records when a stopped assistant turn and its active part ended', () => {
    const [message] = finalizeInterruptedMessages(
      [
        {
          id: 'assistant-live',
          role: 'assistant',
          parts: [{ type: 'text', text: 'partial answer', timestamp: 10 }],
          pending: true,
          timestamp: 10
        }
      ],
      'assistant-live',
      11.25
    )

    expect(message.completedAt).toBe(11.25)
    expect(message.parts[0].completedAt).toBe(11.25)
    expect(message.pending).toBe(false)
  })

  it('keeps and closes a tool-only assistant turn when it is stopped', () => {
    const [message] = finalizeInterruptedMessages(
      [
        {
          id: 'assistant-tool',
          role: 'assistant',
          parts: [
            {
              args: {} as never,
              argsText: '{}',
              timestamp: 10,
              toolCallId: 'call-1',
              toolName: 'terminal',
              type: 'tool-call'
            }
          ],
          pending: true,
          timestamp: 10
        }
      ],
      'assistant-tool',
      11.25
    )

    expect(message.parts).toHaveLength(1)
    expect(message.parts[0].completedAt).toBe(11.25)
    expect(message.completedAt).toBe(11.25)
  })
})

describe('finalizeUserInterruptedMessages', () => {
  const toolTurn = (): ChatMessage => ({
    id: 'assistant-tool',
    role: 'assistant',
    parts: [
      {
        args: {} as never,
        argsText: '{}',
        completedAt: 10.5,
        result: 'listed',
        timestamp: 10,
        toolCallId: 'call-done',
        toolName: 'terminal',
        type: 'tool-call'
      },
      {
        args: {} as never,
        argsText: '{}',
        timestamp: 10.5,
        toolCallId: 'call-open',
        toolName: 'terminal',
        type: 'tool-call'
      }
    ],
    pending: true,
    timestamp: 10
  })

  it('marks only the tool calls still waiting on a result as interrupted', () => {
    const [message] = finalizeUserInterruptedMessages([toolTurn()], 'assistant-tool', 11.25)
    const [done, open] = message.parts

    expect(done.interrupted).toBeUndefined()
    expect(open.interrupted).toBe(true)
    expect(open.completedAt).toBe(11.25)
    expect(message.pending).toBe(false)
  })

  it('leaves settled turns alone', () => {
    const settled = { ...toolTurn(), pending: false }
    const [message] = finalizeUserInterruptedMessages([settled], null, 11.25)

    expect(message.parts[1].interrupted).toBeUndefined()
  })

  it('flags the live reply as interrupted on stop, but not on a redirect finalize', () => {
    const [stopped] = finalizeStoppedMessages([toolTurn()], 'assistant-tool', 11.25)
    const [redirected] = finalizeUserInterruptedMessages([toolTurn()], 'assistant-tool', 11.25)

    expect(stopped.interrupted).toBe(true)
    expect(stopped.parts[1].interrupted).toBe(true)
    expect(redirected.interrupted).toBeUndefined()
  })

  it('does not mark calls sealed by the non-user settle path', () => {
    const [message] = finalizeInterruptedMessages([toolTurn()], 'assistant-tool', 11.25)

    expect(message.parts[1].interrupted).toBeUndefined()
  })

  it('marks open tool calls when a mid-turn message seals the live stream', () => {
    const state: MidTurnState = { interimBoundaryPending: false, messages: [toolTurn()], streamId: 'assistant-tool' }
    const next = appendMidTurnUserMessage(state, row('user-2', 'user', 'start mode 2'))

    expect(next.messages[0].parts[1].interrupted).toBe(true)
  })
})

describe('failed-turn-aware ordinal space', () => {
  const user = (id: string, rowId?: number): ChatMessage => ({
    id,
    role: 'user',
    parts: [textPart(`text ${id}`)],
    ...(rowId !== undefined ? { rowId } : {})
  })

  const assistant = (id: string, rowId?: number): ChatMessage => ({
    id,
    role: 'assistant',
    parts: [textPart(`reply ${id}`)],
    ...(rowId !== undefined ? { rowId } : {})
  })

  const failedAssistant = (id: string): ChatMessage => ({
    id,
    role: 'assistant',
    parts: [textPart(`err ${id}`)],
    error: 'provider down'
  })

  it('planEdit/planReload skip failed turns when counting ordinals (#41275)', () => {
    // u0 failed (never persisted), u1/u2 succeeded. Backend counts u1 before
    // u2, so editing u2 must aim at ordinal 1, not 2.
    const messages: ChatMessage[] = [
      user('u0', undefined),
      failedAssistant('a0'),
      user('u1', 11),
      assistant('a1', 12),
      user('u2', 13),
      assistant('a2', 14)
    ]

    const reload = planReload(messages, 'a2')

    expect(reload?.truncateOrdinal).toBe(1)
    expect(reload?.truncateRowId).toBe(13)
  })

  it('planEdit still flags failed turns via the shared helper', () => {
    const messages: ChatMessage[] = [user('u0', 11), assistant('a0', 12), user('u1', undefined), failedAssistant('a1')]

    const plan = planEdit(messages, {
      role: 'user',
      sourceId: 'u1',
      parentId: null,
      content: [{ type: 'text', text: 'better text' }]
    } as never)

    expect(plan?.isFailedTurn).toBe(true)
    expect(plan?.truncateOrdinal).toBeUndefined()
  })

  it('rewinds a stored prompt whose turn failed instead of appending a copy below the card', () => {
    // The gateway stores the prompt before its turn runs (#111868), so a rejected
    // key leaves a real row. Retry must replace that turn, not add a second one.
    const messages: ChatMessage[] = [
      user('u0', 11),
      assistant('a0', 12),
      user('u1', 13),
      { ...failedAssistant('a1'), errorSurface: { code: 'auth', layer: 'auth', retryable: false } }
    ]

    const plan = planReload(messages, 'a1')

    expect(plan).toMatchObject({ truncateOrdinal: 1, truncateRowId: 13 })

    const optimistic = applyReloadOptimistic(createClientSessionState(null, messages), plan!)

    expect(optimistic.messages.map(m => m.id)).toEqual(['u0', 'a0', `user-${plan!.submissionId}`])
  })

  it('planReload degrades a failed turn to a plain resubmit (#86623)', () => {
    const messages: ChatMessage[] = [user('u0', 11), assistant('a0', 12), user('u1', undefined), failedAssistant('a1')]

    const reload = planReload(messages, 'a1')

    expect(reload?.text).toBe('text u1')
    expect(reload?.truncateOrdinal).toBeUndefined()
    expect(reload?.truncateRowId).toBeUndefined()
    expect(reload?.truncateMessageId).toBeUndefined()
  })

  it('rewinds only the admitted free-limit prompt, never its earlier identical neighbor', async () => {
    const messages = [
      row('u0', 'user', 'same question', { rowId: 11 }),
      assistant('a0', 12),
      row('u1', 'user', 'same question', { rowId: 13 }),
      row('a1', 'assistant', '', {
        error: '429',
        errorSurface: { code: 'free_plan_limit', layer: 'provider', retryable: true }
      })
    ]
    const confirm = vi.fn(async () => false)
    const plan = await planConfirmedReload(messages, 'a1', confirm)
    expect(confirm).not.toHaveBeenCalled()
    expect(plan).toMatchObject({ truncateOrdinal: 1, truncateRowId: 13, confirmDeepTruncate: false })
    const optimistic = applyReloadOptimistic(createClientSessionState(null, messages), plan!)
    expect(optimistic.messages.map(m => m.id)).toEqual(['u0', 'a0', `user-${plan!.submissionId}`])
    expect(optimistic.messages.at(-1)?.rowId).toBeUndefined()
    expect(optimistic.pendingBranchGroup).toBeNull()

    const request = vi.fn().mockResolvedValue({ status: 'streaming' })
    await runRewindSubmit(
      request,
      'session',
      plan!.text,
      plan!.truncateOrdinal,
      plan!.truncateMessageId,
      false,
      undefined,
      plan!.truncateRowId,
      undefined,
      plan!.confirmDeepTruncate,
      plan!.submissionId
    )

    const [method, params] = request.mock.calls[0]
    expect(params.submission_id).toBe(optimistic.messages.at(-1)?.submissionId)
    expect(method).toBe('prompt.submit')
    expect(params.truncate_before_row_id).toBe(13)
    expect(params.confirm_deep_truncate).toBeUndefined()
    expect(params.truncate_before_user_ordinal).toBeUndefined()
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('planRestore degrades a failed turn to a plain resubmit', () => {
    const messages: ChatMessage[] = [user('u0', 11), assistant('a0', 12), user('u1', undefined), failedAssistant('a1')]

    const plan = planRestore(messages, 'u1')

    expect(plan.truncateOrdinal).toBeUndefined()
    expect(plan.truncateRowId).toBeUndefined()
    expect(plan.truncateMessageId).toBeUndefined()
  })

  it('rebindSurvivorRowIds skips failed turns — they hold no survivor slot', () => {
    // A prompt that never reached the gateway has no stored row, so no row id.
    const messages: ChatMessage[] = [user('u0', undefined), failedAssistant('a0'), user('u1', 3), assistant('a1', 4)]
    const rebound = rebindSurvivorRowIds(messages, [9])

    // u0 failed: untouched. u1 is survivor ordinal 0.
    expect(rebound[0].rowId).toBeUndefined()
    expect(rebound[2].rowId).toBe(9)
  })
})

describe('storedRowForTurn (#177124)', () => {
  const bubble = (id: string, text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id,
    parts: [textPart(text)],
    role: 'user',
    ...extra
  })

  const stored = (row_id: number, text: string, extra: object = {}) => ({ role: 'user' as const, row_id, text, ...extra })
  const sentAs = (id: string, ...batch: string[]) => ({
    display_metadata: { submission_id: id, ...(batch.length ? { submission_ids: [id, ...batch] } : {}) }
  })
  const withFile = (text: string) =>
    `@file:notes.txt\n\n${text}\n\n--- Attached Context ---\n\n📄 @file:notes.txt (2 tokens)\n\`\`\`\nbody\n\`\`\``

  it('cannot rewind a display-only row, even by submission id', () => {
    const archived = stored(11, 'same', { ...sentAs('first'), archived: true })
    const turn = [bubble('u1', 'same', { submissionId: 'first' })]

    expect(storedRowForTurn([archived], turn, 0)).toBeUndefined()
    expect(storedRowForTurn([archived, stored(13, 'same')], turn, 0)).toBeUndefined()
  })

  it('does not mistake an older live row for a pending repeat after compaction', () => {
    const history = [stored(11, 'same', { archived: true }), stored(13, 'same')]
    const chat = [bubble('live', 'same'), bubble('pending', 'same', { submissionId: 'new' })]

    expect(storedRowForTurn(history, chat, 1)).toBeUndefined()
  })

  it('can still bind a unique live submission with its own archived copy', () => {
    const chat = [bubble('live', 'same', { submissionId: 's' })]
    const history = [stored(11, 'same', { ...sentAs('s'), archived: true }), stored(13, 'same', sentAs('s'))]

    expect(storedRowForTurn(history, chat, 0)).toBe(13)
    expect(storedRowForTurn([...history, stored(15, 'same', sentAs('s'))], chat, 0)).toBeUndefined()
  })

  it('does not use an archived anchor to bind a pending repeat by text', () => {
    const turns = [bubble('u1', 'same'), bubble('u2', 'same')]
    const history = [stored(11, 'same', { archived: true }), stored(13, 'same')]

    expect(storedRowForTurn(history, turns, 0)).toBeUndefined()
    expect(storedRowForTurn(history, turns, 1)).toBeUndefined()
    expect(storedRowForTurn(history, turns.slice(0, 1), 0)).toBeUndefined()
    expect(storedRowForTurn([...history].reverse(), turns, 0)).toBeUndefined()
    expect(storedRowForTurn([...history].reverse(), turns, 1)).toBeUndefined()

    const pending = bubble('u2', 'same', { submissionId: 'new' })
    const first = bubble('u1', 'same', { rowId: 11 })
    // Row 13 might be a retained copy of row 11, not the pending send.
    expect(storedRowForTurn(history, [first, pending], 1)).toBeUndefined()
  })

  it('checks for an archived copy even outside the nearest anchors', () => {
    const chat = [
      bubble('u1', 'same', { rowId: 11 }),
      bubble('u2', 'middle', { rowId: 12 }),
      bubble('u3', 'same', { submissionId: 'new' })
    ]
    const earlier = [stored(11, 'same', { archived: true }), stored(12, 'middle', { archived: true })]

    expect(storedRowForTurn([...earlier, stored(13, 'same')], chat, 2)).toBeUndefined()
    expect(storedRowForTurn([...earlier, stored(13, 'same', sentAs('new'))], chat, 2)).toBe(13)
  })

  it('does not let a different archived anchor hide a repeat when the first row has fallen out', () => {
    const chat = [
      bubble('u1', 'same', { rowId: 11 }),
      bubble('u2', 'middle', { rowId: 12 }),
      bubble('u3', 'same', { submissionId: 'new' })
    ]
    const history = [stored(12, 'middle', { archived: true }), stored(13, 'same')]

    expect(storedRowForTurn(history, chat, 2)).toBeUndefined()
    expect(storedRowForTurn(history, chat.slice(1), 1)).toBe(13)
  })

  // "same", "middle", then "same" with a file, whose bubble has not learned its row yet.
  const chat = [
    bubble('u1', 'same', { rowId: 11 }),
    bubble('u2', 'middle', { rowId: 13 }),
    bubble('user-3', 'same', { attachmentRefs: ['@file:notes.txt'], submissionId: 's3' })
  ]
  const earlier = [stored(11, 'same', sentAs('s1')), stored(13, 'middle', sentAs('s2'))]

  it('takes the row that carries the send, never an earlier one with the same words', () => {
    const target = stored(15, withFile('same'), sentAs('s3'))

    expect(storedRowForTurn([...earlier, target], chat, 2)).toBe(15)
    // Not stored yet: the first "same" is the only text match, and it is a different message.
    expect(storedRowForTurn(earlier, chat, 2)).toBeUndefined()
    // A row that also answers for another send would drop that one too.
    expect(storedRowForTurn([...earlier, stored(15, 'same', sentAs('s3', 's4'))], chat, 2)).toBeUndefined()
  })

  it('without stored ids, matches the words on screen only between known neighbours', () => {
    const old = [stored(11, 'same'), stored(13, 'middle')]

    expect(storedRowForTurn([...old, stored(15, withFile('same'))], chat, 2)).toBe(15)
    expect(storedRowForTurn(old, chat, 2)).toBeUndefined()

    // Two unknown copies: the order decides when both are stored, and nothing does when one is missing.
    const unknown = [bubble('user-a', 'same'), bubble('user-b', 'same')]
    expect(storedRowForTurn([stored(11, 'same'), stored(13, 'same')], unknown, 0)).toBe(11)
    expect(storedRowForTurn([stored(11, 'same'), stored(13, 'same')], unknown, 1)).toBe(13)
    expect(storedRowForTurn([stored(11, 'same')], unknown, 1)).toBeUndefined()
  })
})

describe('a chat that changes while the stored row is looked up', () => {
  const chat = [
    row('u1', 'user', 'first', { rowId: 11 }),
    row('user-live', 'user', 'target', { submissionId: 'live' }),
    row('user-later', 'user', 'later', { submissionId: 'later' })
  ]

  // The lookup answers with row 21 for the target, after the transcript became *after*.
  const during = (after: ChatMessage[]) => {
    let messages = chat

    const requestGateway = (async () => {
      messages = after

      return { messages: [{ display_metadata: { submission_id: 'live' }, role: 'user', row_id: 21, text: 'target' }] }
    }) as never

    return { current: () => messages, gateway: { requestGateway, sessionId: 'rt' } }
  }

  const edited = { content: [{ text: 'fixed', type: 'text' }], role: 'user', sourceId: 'user-live' } as never

  const editDuring = (after: ChatMessage[]) =>
    planEditAfterConfirm({
      ...during(after),
      confirmDeep: async () => true,
      edited,
      planning: chat,
      stillOwned: () => true
    })

  const restoreDuring = (after: ChatMessage[]) => {
    const { current, gateway } = during(after)

    return planBoundRestore(gateway, current, 'user-live')
  }

  it('drops nothing the user did not agree to: an added or replaced later turn refuses', async () => {
    const unseen = row('user-new', 'user', 'unseen', { submissionId: 'new' })

    for (const after of [[...chat, unseen], [chat[0], chat[1], unseen]]) {
      expect(await restoreDuring(after)).toBeNull()
      expect(await editDuring(after)).toBe('editFailed')
    }
  })

  it('follows the prompt when its stored copy replaces it, and resends under a new identity', async () => {
    const after = [
      chat[0],
      row('row-21', 'user', 'target', { rowId: 21, submissionId: 'live' }),
      row('row-22', 'assistant', 'reply', { rowId: 22 }),
      chat[2]
    ]

    const restored = await restoreDuring(after)
    expect(restored).toMatchObject({ messages: after, plan: { sourceIndex: 1, truncateRowId: 21 } })
    expect(restored?.plan.restoredMessage).toMatchObject({ rowId: undefined, submissionId: restored?.plan.submissionId })

    const plan = await editDuring(after)
    expect(plan).toMatchObject({ messages: after, plan: { sourceIndex: 1, text: 'fixed', truncateRowId: 21 } })
    expect((plan as Exclude<typeof plan, null | string>).plan.editedMessage.rowId).toBeUndefined()
  })
})

describe('runRewindSubmit durable-address discipline (#87059)', () => {
  interface Call {
    method: string
    params?: Record<string, unknown>
  }

  const historyMessages = [
    { role: 'user', text: 'first prompt', row_id: 11 },
    { role: 'assistant', text: 'ok', row_id: 12 },
    { role: 'user', text: 'typo prompt', row_id: 13 }
  ]

  const makeGateway = (calls: Call[]) =>
    (async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'session.history') {
        return { messages: historyMessages }
      }

      return { status: 'streaming' }
    }) as <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

  // #176205: a regenerate that finds a turn running (this window missed it) must not stop that turn.
  it.each([
    ['never', false],
    [false, true]
  ] as const)('a busy gateway is interrupted for interruptFirst=%s: %s', async (interruptFirst, interrupts) => {
    const methods: string[] = []

    const gateway = vi.fn(async (method: string) => {
      methods.push(method)

      if (method === 'prompt.submit' && methods.filter(name => name === 'prompt.submit').length === 1) {
        throw new Error('session_busy')
      }

      return { status: 'streaming' }
    }) as unknown as Parameters<typeof runRewindSubmit>[0]

    await runRewindSubmit(gateway, 'sid', 'again', undefined, undefined, interruptFirst)

    expect(methods).toEqual(['prompt.submit', ...(interrupts ? ['session.interrupt'] : []), 'prompt.submit'])
  })

  it('sends nothing for a cut whose stored row was never bound', async () => {
    const calls: Call[] = []

    await expect(runRewindSubmit(makeGateway(calls), 'sid', 'fixed prompt', 5, 'user-live', true)).rejects.toThrow()
    expect(calls).toEqual([])
  })

  it('leaves a bound durable rowId untouched (no extra history call) and drops the client ordinal', async () => {
    const calls: Call[] = []

    await runRewindSubmit(
      makeGateway(calls),
      'sid',
      'fixed prompt',
      1,
      undefined,
      false,
      undefined,
      13,
      [11, 12, 13]
    )

    expect(calls.some(call => call.method === 'session.history')).toBe(false)

    const submit = calls.find(call => call.method === 'prompt.submit')

    expect(submit?.params?.truncate_before_row_id).toBe(13)
    expect(submit?.params?.truncate_before_user_ordinal).toBeUndefined()
    expect(submit?.params?.confirm_empty_truncate).toBe(true)
    expect(submit?.params?.rebind_survivor_row_ids).toEqual([11, 12, 13])
  })

  it('drops the client ordinal when the cut is addressed by durable message id alone', async () => {
    const calls: Call[] = []

    await runRewindSubmit(
      makeGateway(calls),
      'sid',
      'fixed prompt',
      1,
      'durable-platform-msg-1',
      false,
      undefined,
      undefined)

    const submit = calls.find(call => call.method === 'prompt.submit')

    expect(submit?.params?.confirm_truncate).toBe(true)
    expect(submit?.params?.truncate_before_message_id).toBe('durable-platform-msg-1')
    expect(submit?.params?.truncate_before_user_ordinal).toBeUndefined()
  })

  it('still confirms an empty truncate when the dropped ordinal was 0', async () => {
    const calls: Call[] = []

    await runRewindSubmit(
      makeGateway(calls),
      'sid',
      'fixed prompt',
      0,
      'durable-platform-msg-1',
      false,
      undefined,
      13)

    const submit = calls.find(call => call.method === 'prompt.submit')

    expect(submit?.params?.confirm_truncate).toBe(true)
    expect(submit?.params?.confirm_empty_truncate).toBe(true)
    expect(submit?.params?.truncate_before_row_id).toBe(13)
    expect(submit?.params?.truncate_before_user_ordinal).toBeUndefined()
  })

  it('retries once without confirm_deep_truncate when an older backend rejects only that field', async () => {
    const request = vi
      .fn()
      .mockRejectedValueOnce(
        new JsonRpcGatewayError(
          'invalid params for prompt.submit: confirm_deep_truncate: Extra inputs are not permitted',
          { code: 4000 }
        )
      )
      .mockResolvedValueOnce({ status: 'streaming' })

    await runRewindSubmit(
      request as never,
      'sid',
      'fixed prompt',
      1,
      undefined,
      false,
      undefined,
      13,
      undefined,
      true
    )

    expect(request).toHaveBeenCalledTimes(2)
    expect(request.mock.calls[0][1]).toMatchObject({
      confirm_deep_truncate: true,
      confirm_truncate: true,
      truncate_before_row_id: 13
    })
    expect(request.mock.calls[1][1]).toMatchObject({
      confirm_truncate: true,
      truncate_before_row_id: 13
    })
    expect(request.mock.calls[1][1]).not.toHaveProperty('confirm_deep_truncate')
  })

  it('does not retry a different 4000 admission failure', async () => {
    const failure = new JsonRpcGatewayError(
      'invalid params for prompt.submit: some_other_field: Extra inputs are not permitted',
      { code: 4000 }
    )

    const request = vi.fn().mockRejectedValue(failure)

    await expect(
      runRewindSubmit(
        request as never,
        'sid',
        'fixed prompt',
        1,
        undefined,
        false,
        undefined,
        13,
        undefined,
        true
      )
    ).rejects.toBe(failure)
    expect(request).toHaveBeenCalledTimes(1)
  })

  const DEEP_CONFIRM_REJECTED =
    'invalid params for prompt.submit: confirm_deep_truncate: Extra inputs are not permitted'

  it.each([
    ['another code with the same message', DEEP_CONFIRM_REJECTED, 4018, true],
    ['a 4000 that only mentions the field', 'prompt.submit failed near confirm_deep_truncate', 4000, true],
    ['a submit that never sent the field', DEEP_CONFIRM_REJECTED, 4000, false]
  ])('does not retry %s', async (_label, message, code, confirmDeep) => {
    const failure = new JsonRpcGatewayError(message, { code })
    const request = vi.fn().mockRejectedValue(failure)

    await expect(
      runRewindSubmit(
        request as never,
        'sid',
        'fixed prompt',
        1,
        undefined,
        false,
        undefined,
        13,
        undefined,
        confirmDeep
      )
    ).rejects.toBe(failure)
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('a busy retry after the fallback leaves the rejected field out', async () => {
    const request = vi
      .fn()
      .mockRejectedValueOnce(new JsonRpcGatewayError(DEEP_CONFIRM_REJECTED, { code: 4000 }))
      .mockRejectedValueOnce(new JsonRpcGatewayError('session busy', { code: 4009 }))
      .mockResolvedValue({ status: 'streaming' })

    await runRewindSubmit(
      request as never,
      'sid',
      'fixed prompt',
      1,
      undefined,
      false,
      undefined,
      13,
      undefined,
      true
    )

    // Field rejected, then busy without it, then accepted: no second rejected round trip.
    const submits = request.mock.calls.filter(([method]) => method === 'prompt.submit').map(([, params]) => params)

    expect(submits).toHaveLength(3)
    expect(submits[2]).toMatchObject({ confirm_truncate: true, truncate_before_row_id: 13 })
    expect(submits[2]).not.toHaveProperty('confirm_deep_truncate')
  })
})

describe('optimistic rewind/reload turn-clock seeding (#86795)', () => {
  // The no-payload settle gate in gateway-event/session-info.ts holds a running=false
  // heartbeat off while an optimistically armed turn waits for the backend —
  // but only for a bounded grace window measured from turnStartedAt. These
  // transforms are the arm sites for restore/edit/regenerate, so they must
  // seed the clock (and reset turnLive): an armed state without a clock is
  // settled by the first heartbeat, and a STALE clock from a previous turn
  // would let a heartbeat settle the fresh arm immediately.
  const seeded = (extra: Partial<ReturnType<typeof createClientSessionState>>) => ({
    ...createClientSessionState(null, [row('u1', 'user', 'first'), row('a1', 'assistant', 'answer')]),
    ...extra
  })

  it('applyRewindOptimistic arms busy with a fresh turn clock', () => {
    const before = Date.now()
    const next = applyRewindOptimistic(seeded({ turnLive: true, turnStartedAt: before - 60_000 }), 0)

    expect(next.busy).toBe(true)
    expect(next.awaitingResponse).toBe(true)
    expect(next.turnLive).toBe(false)
    expect(next.turnStartedAt).toBeGreaterThanOrEqual(before)
  })

  it.each(['edit', 'restore'])('timestamps the resent prompt at the start of the new turn on %s', verb => {
    const source = row('u2', 'user', 'original', { rowId: 13, timestamp: 100 })
    const state = seeded({})
    const edited = verb === 'edit' ? { ...source, parts: [textPart('edited')] } : undefined
    const messages = [...state.messages, source, row('a2', 'assistant', 'old reply')]
    const next = applyRewindOptimistic({ ...state, messages }, 2, edited)

    expect(next.messages).toEqual([...state.messages, { ...(edited ?? source), timestamp: next.turnStartedAt! / 1000 }])
    expect(source.timestamp).toBe(100)
  })

  it('a refreshed or stopped rerun counts from the resend, not the first send (#178248)', () => {
    const old = [row('u1', 'user', 'first', { rowId: 11, timestamp: 100 }), row('a1', 'assistant', 'old reply')]
    const rerun = applyReloadOptimistic(seeded({ messages: old }), planReload(old, null)!)

    expect(rerun.messages[0]).toMatchObject({ parts: [{ text: 'first' }], role: 'user', timestamp: rerun.turnStartedAt! / 1000 })
    expect(old[0].timestamp).toBe(100)

    const live = { ...rerun, messages: [...rerun.messages, row('a2', 'assistant', 'partial', { pending: true })], streamId: 'a2' }
    const length = (state: typeof live) => stoppedTurnState(state).messages.at(-1)!.durationS

    expect(length({ ...live, turnStartedAt: Date.now() - 5_000 })).toBe(5)
    // Joined midway: the start is the gateway's stamp, whose clock may differ from this one.
    expect(length({ ...live, adoptedRunningTurn: true, turnStartedAt: Date.now() - 5_000 })).toBeUndefined()
  })

  it('the reply a refresh replaces keeps the length its row shows (#178248)', () => {
    const call = { args: {}, completedAt: 150, result: 'ok', timestamp: 105, toolCallId: 'c1', toolName: 'terminal', type: 'tool-call' }
    const stored = [
      row('u1', 'user', 'first', { rowId: 11, timestamp: 100 }),
      row('a1', 'assistant', '', { completedAt: 160, parts: [call as never, textPart('old reply')], rowId: 12, timestamp: 150 })
    ]

    const shown = (messages: ChatMessage[]) =>
      JSON.parse(responseTurnWorkFoldSignature(messages.map(toRuntimeMessage), ['a1'], 'u1'))[0].durationS

    const rerun = applyReloadOptimistic(seeded({ messages: stored }), planReload(stored, null)!)

    expect(shown(stored)).toBe(60)
    expect(rerun.messages[1]).toMatchObject({ hidden: true, id: 'a1' })
    expect(shown(rerun.messages.map(message => ({ ...message, hidden: false })))).toBe(60)
  })

  it('applyReloadOptimistic arms busy with a fresh turn clock', () => {
    const state = seeded({ turnLive: true, turnStartedAt: Date.now() - 60_000 })
    const plan = planReload(state.messages, null)
    const before = Date.now()

    expect(plan).not.toBeNull()

    const next = applyReloadOptimistic(state, plan!)

    expect(next.busy).toBe(true)
    expect(next.turnLive).toBe(false)
    expect(next.turnStartedAt).toBeGreaterThanOrEqual(before)
  })
})

describe('planConfirmedReload (#133716)', () => {
  const transcript = [
    row('u1', 'user', 'old prompt', { rowId: 11 }),
    row('a1', 'assistant', 'old reply'),
    row('u2', 'user', 'latest prompt', { rowId: 13 }),
    row('a2', 'assistant', 'latest reply')
  ]

  const submitPlan = async (plan: Awaited<ReturnType<typeof planConfirmedReload>>) => {
    const submits: Record<string, unknown>[] = []

    const gateway = (async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit') {
        submits.push(params ?? {})
      }

      return { status: 'streaming' }
    }) as <T>(method: string, params?: Record<string, unknown>) => Promise<T>

    if (plan) {
      await runRewindSubmit(
        gateway,
        'sid',
        plan.text,
        plan.truncateOrdinal,
        plan.truncateMessageId,
        false,
        undefined,
        plan.truncateRowId,
        undefined,
        plan.confirmDeepTruncate
      )
    }

    return submits[0]
  }

  it('confirms a stale/deep regenerate before archiving later user turns; tail regenerate is unchanged', async () => {
    let asked = 0

    const askAndDecline = async () => {
      asked += 1

      return false
    }

    expect(await submitPlan(await planConfirmedReload(transcript, 'a1', askAndDecline))).toBeUndefined()
    expect(asked).toBe(1)

    expect(await submitPlan(await planConfirmedReload(transcript, 'a1', async () => true))).toMatchObject({
      truncate_before_row_id: 11,
      confirm_deep_truncate: true
    })

    const tail = await submitPlan(await planConfirmedReload(transcript, 'a2', askAndDecline))

    expect(asked).toBe(1)
    expect(tail).toMatchObject({ confirm_truncate: true, truncate_before_row_id: 13 })
    expect(tail?.confirm_deep_truncate).toBeUndefined()

    // A failed later turn is still a persisted user row the gateway counts.
    const failedLater = [...transcript.slice(0, 3), { ...transcript[3], error: 'provider down' }]

    expect(await submitPlan(await planConfirmedReload(failedLater, 'a1', askAndDecline))).toBeUndefined()
    expect(asked).toBe(2)
  })
})

describe('edit and server-refusal confirms (#133716 review)', () => {
  const transcript = [
    row('u1', 'user', 'old prompt', { rowId: 11 }),
    row('a1', 'assistant', 'old reply'),
    row('u2', 'user', 'latest prompt', { rowId: 13 }),
    row('a2', 'assistant', 'latest reply')
  ]

  const editOf = (sourceId: string) =>
    ({ role: 'user', sourceId, parentId: null, content: [{ type: 'text', text: 'edited' }] }) as never

  it('asks before an edit that archives later user turns; a tail edit sends no deep confirm', async () => {
    let asked = 0

    const decline = async () => {
      asked += 1

      return false
    }

    expect(await planConfirmedEdit(transcript, editOf('u1'), decline)).toBeNull()
    expect(asked).toBe(1)
    expect(await planConfirmedEdit(transcript, editOf('u1'), async () => true)).toMatchObject({
      confirmDeepTruncate: true,
      truncateRowId: 11
    })

    expect(await planConfirmedEdit(transcript, editOf('u2'), decline)).toMatchObject({ confirmDeepTruncate: false })
    expect(asked).toBe(1)
  })
})

describe('revalidateEditPlan (#133716)', () => {
  const planned = [
    row('u1', 'user', 'old prompt', { rowId: 11 }),
    row('a1', 'assistant', 'old reply'),
    row('u2', 'user', 'latest prompt', { rowId: 13 }),
    row('a2', 'assistant', 'latest reply')
  ]

  const edit = { role: 'user', sourceId: 'u1', parentId: null, content: [{ type: 'text', text: 'edited' }] } as never

  it('follows a transcript a stream grew; refuses one that gained a later user turn', () => {
    const plan = { ...planEdit(planned, edit)!, confirmDeepTruncate: true }
    const streamed = [...planned, row('a2b', 'assistant', 'more')]

    expect(revalidateEditPlan(plan, planned, streamed, edit)).toMatchObject({
      confirmDeepTruncate: true,
      truncateRowId: 11
    })
    expect(
      revalidateEditPlan(plan, planned, [...streamed, row('u3', 'user', 'unseen', { rowId: 15 })], edit)
    ).toBeNull()
  })
})

describe('a later turn a delivered result started (#173933)', () => {
  // A declared notice hydrates as a system row; an empty body still marks the turn it started.
  const noticeTurn = [
    row('n1', 'system', 'Card finished', { asyncResult: '', asyncResultKind: 'log', rowId: 13 }),
    row('b1', 'assistant', 'notice reply', { rowId: 14 })
  ]

  const transcript = [
    row('u1', 'user', 'old prompt', { rowId: 11 }),
    row('a1', 'assistant', 'old reply', { rowId: 12 }),
    ...noticeTurn
  ]

  const edit = { role: 'user', sourceId: 'u1', parentId: null, content: [{ type: 'text', text: 'edited' }] } as never

  it('confirms before a regenerate or edit archives it, and never counts it as a prompt of the user', async () => {
    const decline = vi.fn(async () => false)

    expect(await planConfirmedReload(transcript, 'a1', decline)).toBeNull()
    expect(await planConfirmedEdit(transcript, edit, decline)).toBeNull()
    expect(decline).toHaveBeenCalledTimes(2)

    // It landed while the edit's confirm was open: the answer did not cover it.
    const planned = transcript.slice(0, 2)
    const plan = { ...planEdit(planned, edit)!, confirmDeepTruncate: true }

    expect(revalidateEditPlan(plan, planned, transcript, edit)).toBeNull()

    // The backend addresses prompts by the user rows alone, and a tail regenerate still asks nothing.
    const followUp = [...transcript, row('u2', 'user', 'next', { rowId: 15 }), row('a2', 'assistant', 'reply')]

    expect(await planConfirmedReload(followUp, 'a2', decline)).toMatchObject({ truncateOrdinal: 1 })
    expect(decline).toHaveBeenCalledTimes(2)
  })

  it('ends the turn before it: its error blocks no earlier regenerate, and the cut drops it whole', () => {
    const messages = [
      ...transcript.slice(0, 3),
      row('b1', 'assistant', 'partial', {
        errorSurface: { code: 'stream_drop', layer: 'streaming', retryable: false, toolsMayHaveRun: true },
        rowId: 14
      })
    ]

    const plan = planReload(messages, 'a1')

    expect(plan).toMatchObject({ text: 'old prompt', truncateRowId: 11, userIndex: 0 })

    // The backend cut archives every row after the prompt: only that prompt's own answer stays, as a branch.
    const next = applyReloadOptimistic(createClientSessionState(null, messages), plan!)

    expect(next.messages).toHaveLength(2)
    expect(next.messages[0]).toMatchObject({ rowId: undefined, submissionId: plan!.submissionId })
    expect(next.messages[1]).toMatchObject({ id: 'a1', branchGroupId: plan!.branchGroupId, hidden: true })
    expect(next.pendingBranchGroup).toBe(plan!.branchGroupId)
  })
})

describe('failed-turn notice retry payload', () => {
  beforeEach(() => $connection.set(null))
  afterEach(() => {
    $connection.set(null)
    vi.unstubAllGlobals()
    vi.clearAllMocks()
  })

  const failedTurnPlan = () => {
    const messages: ChatMessage[] = [
      row('u1', 'user', 'look at these', { attachmentRefs: ['@file:/tmp/brief.pdf', '@image:/tmp/shot.png'] }),
      row('a1', 'assistant', '', { error: 'provider down' })
    ]

    return planReload(messages, 'a1')!
  }

  const imageRetryPlan = () =>
    planReload(
      [
        row('u1', 'user', '', { attachmentRefs: ['@image:/tmp/shot.png'] }),
        row('a1', 'assistant', '', { error: 'no vision' })
      ],
      'a1'
    )!

  const submitCall = (request: Mock) =>
    request.mock.calls.find(([method]) => method === 'prompt.submit')

  it('stages a legacy image in the pending queue and keeps it out of attachments', async () => {
    const plan = failedTurnPlan()

    expect(plan.attachmentRefs).toEqual(['@file:/tmp/brief.pdf', '@image:/tmp/shot.png'])
    expect(plan.text).toBe('look at these')

    const request = vi.fn(async (method: string) => {
      if (method === 'image.attach') {
        return { attached: true, path: '/gateway/cache/images/shot.png' }
      }

      return { status: 'streaming' }
    })

    await runRewindSubmit(
      request as never,
      'session',
      plan.text,
      plan.truncateOrdinal,
      plan.truncateMessageId,
      false,
      undefined,
      plan.truncateRowId,
      undefined,
      plan.confirmDeepTruncate,
      plan.submissionId,
      plan.attachmentRefs
    )

    expect(request.mock.calls.map(([method]) => method)).toContain('image.attach')

    const [, params] = submitCall(request)!
    expect(params.text).toBe('@file:/tmp/brief.pdf\n@image:/tmp/shot.png\n\nlook at these')
    expect(params).not.toHaveProperty('attachments')
  })

  it('uploads a canonical image read through the session FS route', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    vi.mocked(readDesktopFileDataUrl).mockResolvedValue('data:image/png;base64,AAAA')
    vi.mocked(hermesApi).mockResolvedValue({ path: '/profile/cache/images/shot.png', mime_type: 'image/png' })

    const plan = failedTurnPlan()
    const request = vi.fn(async () => ({ status: 'streaming' }))

    await runRewindSubmit(
      request as never,
      'session',
      plan.text,
      plan.truncateOrdinal,
      plan.truncateMessageId,
      false,
      undefined,
      plan.truncateRowId,
      undefined,
      plan.confirmDeepTruncate,
      plan.submissionId,
      plan.attachmentRefs
    )

    expect(readDesktopFileDataUrl).toHaveBeenCalledWith(
      '/tmp/shot.png',
      expect.objectContaining({ sessionId: 'session' })
    )
    expect(hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'POST',
        path: '/api/chat/image-upload',
        body: expect.objectContaining({ data_url: 'data:image/png;base64,AAAA' })
      })
    )
    const [, params] = submitCall(request)!
    expect(params.text).toBe('@file:/tmp/brief.pdf\n\nlook at these')
    expect(params.text).not.toContain('@image:')
    expect(params.attachments).toEqual([{ path: '/profile/cache/images/shot.png', mime: 'image/png' }])
  })

  it('uses the image-only prompt when canonical attachment text is otherwise empty', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    vi.mocked(readDesktopFileDataUrl).mockResolvedValue('data:image/png;base64,AAAA')
    vi.mocked(hermesApi).mockResolvedValue({ path: '/profile/cache/images/shot.png', mime_type: 'image/png' })

    const plan = planReload(
      [
        row('u1', 'user', '', { attachmentRefs: ['@image:/tmp/shot.png'] }),
        row('a1', 'assistant', '', { error: 'no vision' })
      ],
      'a1'
    )!
    const request = vi.fn(async () => ({ status: 'streaming' }))

    await runRewindSubmit(
      request as never,
      'session',
      plan.text,
      plan.truncateOrdinal,
      plan.truncateMessageId,
      false,
      undefined,
      plan.truncateRowId,
      undefined,
      plan.confirmDeepTruncate,
      plan.submissionId,
      plan.attachmentRefs
    )

    const [, params] = submitCall(request)!
    expect(params.text).toBe('What do you see in this image?')
    expect(params.attachments).toEqual([{ path: '/profile/cache/images/shot.png', mime: 'image/png' }])
  })

  it('recovers a stale legacy runtime when image.attach reports session not found', async () => {
    const plan = imageRetryPlan()
    const onSessionRecovered = vi.fn()
    const attachedFor: string[] = []
    const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === 'image.attach') {
        const sessionId = String(params.session_id)
        attachedFor.push(sessionId)

        if (sessionId === 'old') {
          throw new Error('session not found')
        }

        return { attached: true, path: '/gateway/cache/images/shot.png' }
      }

      if (method === 'session.resume') {
        return { session_id: 'new' }
      }

      return { status: 'streaming' }
    })

    await runRewindSubmit(
      request as never,
      'old',
      plan.text,
      plan.truncateOrdinal,
      plan.truncateMessageId,
      false,
      { storedSessionId: 'stored-attach', onSessionRecovered },
      plan.truncateRowId,
      undefined,
      plan.confirmDeepTruncate,
      plan.submissionId,
      plan.attachmentRefs
    )

    expect(attachedFor).toEqual(['old', 'new'])
    expect(submitCall(request)![1].session_id).toBe('new')
    expect(onSessionRecovered).toHaveBeenCalledWith('new')
  })

  it('stages legacy images again when prompt.submit recovers onto a new runtime', async () => {
    const plan = imageRetryPlan()
    const attachedFor: string[] = []
    const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === 'image.attach') {
        attachedFor.push(String(params.session_id))

        return { attached: true, path: '/gateway/cache/images/shot.png' }
      }

      if (method === 'session.resume') {
        return { session_id: 'new' }
      }

      if (method === 'prompt.submit') {
        if (params.session_id === 'old') {
          throw new Error('session not found')
        }

        return { status: 'streaming' }
      }

      return {}
    })

    await runRewindSubmit(
      request as never,
      'old',
      plan.text,
      plan.truncateOrdinal,
      plan.truncateMessageId,
      false,
      { storedSessionId: 'stored-submit' },
      plan.truncateRowId,
      undefined,
      plan.confirmDeepTruncate,
      plan.submissionId,
      plan.attachmentRefs
    )

    expect(attachedFor).toEqual(['old', 'new'])
    const submits = request.mock.calls.filter(([method]) => method === 'prompt.submit')
    expect(submits.at(-1)?.[1].session_id).toBe('new')
  })

  it('retries a legacy pre-admission submission_id refusal without the field', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    const request = vi
      .fn()
      .mockRejectedValueOnce(
        new JsonRpcGatewayError('invalid params for prompt.submit: submission_id: Extra inputs are not permitted', {
          code: 4000
        })
      )
      .mockResolvedValue({ status: 'streaming' })

    await runRewindSubmit(
      request as never,
      'session',
      'do the thing',
      undefined,
      undefined,
      false,
      undefined,
      undefined,
      undefined,
      false,
      'submission-1'
    )

    const submits = request.mock.calls.filter(([method]) => method === 'prompt.submit').map(([, params]) => params)

    expect(submits).toHaveLength(2)
    expect(submits[0]).toMatchObject({ submission_id: 'submission-1' })
    expect(submits[1]).not.toHaveProperty('submission_id')
    expect(submits[1].text).toBe('do the thing')
  })

  it('treats a notice-only failed turn as admitted and clears its stale notice', () => {
    const notice = 'Your request was not processed. Send it again if you still want me to carry it out.'
    const messages: ChatMessage[] = [
      row('u1', 'user', 'look at this', { attachmentRefs: ['@image:/tmp/shot.png'], rowId: 31 }),
      row('s1', 'system', notice, {
        failedTurnRetry: { prompt: 'look at this', attachmentRefs: ['@image:/tmp/shot.png'] }
      })
    ]
    const plan = planReload(messages, 's1')!

    expect(plan.submissionId).toBeTruthy()

    const next = applyReloadOptimistic(createClientSessionState(null, messages), plan)

    expect(next.messages).toHaveLength(1)
    expect(next.messages[0]).toMatchObject({
      id: `user-${plan.submissionId}`,
      rowId: undefined,
      submissionId: plan.submissionId
    })
    expect(next.messages.some(message => message.role === 'system')).toBe(false)
  })

  it('refuses to plan a reload when any assistant reply in the turn carries toolsMayHaveRun', () => {
    const failedPartial: ChatMessage[] = [
      row('u1', 'user', 'deploy the service', { rowId: 1 }),
      row('a1', 'assistant', 'Starting deploy...', {
        errorSurface: { code: 'stream_drop', layer: 'streaming', retryable: false, toolsMayHaveRun: true },
        rowId: 2
      })
    ]

    expect(planReload(failedPartial, 'a1')).toBeNull()
    expect(planReload(failedPartial, null)).toBeNull()

    // Multi-message response: earlier assistant message targeted while sibling carries toolsMayHaveRun.
    const multiMessage: ChatMessage[] = [
      row('u1', 'user', 'deploy the service', { rowId: 1 }),
      row('a1', 'assistant', 'Ran step 1', { rowId: 2 }),
      row('a2', 'assistant', 'Partial step 2', {
        errorSurface: { code: 'rate_limit', layer: 'provider', retryable: false, toolsMayHaveRun: true },
        rowId: 3
      })
    ]

    expect(planReload(multiMessage, 'a1')).toBeNull()

    // Negative control: unflagged failure remains reloadable.
    const cleanFailure: ChatMessage[] = [
      row('u1', 'user', 'deploy the service', { rowId: 1 }),
      row('a1', 'assistant', 'Partial...', {
        errorSurface: { code: 'stream_drop', layer: 'streaming', retryable: true },
        rowId: 2
      })
    ]

    expect(planReload(cleanFailure, 'a1')?.text).toBe('deploy the service')
  })
})
