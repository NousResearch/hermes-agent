// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { graftRefreshedTailOntoBackfill, mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
import { recoverFallbackInFlightTurn } from '@/app/session/hooks/use-session-actions/fallback-journal-recovery'
import {
  appendLiveSessionProjection,
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory
} from '@/app/session/hooks/use-session-actions/utils'
import { getOlderSessionMessages } from '@/hermes'
import {
  type ChatMessage,
  chatMessageText,
  toChatMessages,
  toolCallOwnerMessageId,
  upsertToolPart
} from '@/lib/chat-messages'
import {
  mergeInFlightMessages,
  ownerPendingTurns,
  persistInFlightTurnState,
  readInFlightTurnJournal,
  recoverInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'
import type { SessionMessage } from '@/types/hermes'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getOlderSessionMessages: vi.fn(),
  getSessionMessages: vi.fn()
}))

const PROMPT = 'inspect the release pipeline logs'
const STEER = 'focus on the signing step first'

const at = (id: number) => 1_000 + id

const storedUser = (id: number, text: string, submissionId?: string): SessionMessage =>
  ({
    id,
    role: 'user',
    content: text,
    timestamp: at(id),
    ...(submissionId ? { display_metadata: { submission_id: submissionId } } : {})
  }) as SessionMessage

const storedToolRound = (id: number, callId: string, toolName = 'read_file'): SessionMessage[] => [
  {
    id,
    role: 'assistant',
    content: '',
    reasoning: `checking ${callId}`,
    timestamp: at(id),
    tool_calls: [{ id: callId, type: 'function', function: { name: toolName, arguments: '{"path":"a.ts"}' } }]
  } as SessionMessage,
  {
    id: id + 1,
    role: 'tool',
    content: 'ok',
    tool_call_id: callId,
    tool_name: toolName,
    timestamp: at(id + 1)
  } as SessionMessage
]

const liveTool = (
  toolCallId: string,
  opts?: { completedAt?: number; pending?: boolean; timestamp?: number; toolName?: string }
) => ({
  type: 'tool-call' as const,
  toolCallId,
  toolName: opts?.toolName ?? 'read_file',
  args: { path: 'a.ts' } as never,
  argsText: '{"path":"a.ts"}',
  ...(opts?.timestamp === undefined ? {} : { timestamp: opts.timestamp }),
  ...(opts?.pending
    ? {}
    : { result: 'ok', ...(opts?.completedAt === undefined ? {} : { completedAt: opts.completedAt }) })
})

const countPrompts = (messages: ChatMessage[], needle = PROMPT) =>
  messages.filter(message => message.role === 'user' && chatMessageText(message).includes(needle)).length

describe('long running turns whose persisted prompt fell off the newest 120-row page', () => {
  const olderStoredRows: SessionMessage[] = [
    storedUser(1, PROMPT, 'sub-long'),
    ...storedToolRound(2, 'call-1'),
    ...storedToolRound(4, 'call-2')
  ]

  const newestPageRows: SessionMessage[] = [
    ...storedToolRound(40, 'call-40'),
    ...storedToolRound(42, 'call-41'),
    ...storedToolRound(44, 'call-42')
  ]

  describe('cold resume via mergeInFlightMessages', () => {
    it('does not append a stale journal prompt and tools after a prompt-omitted hydrated page', () => {
      const base = toChatMessages(newestPageRows)
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-1'), liveTool('call-2'), liveTool('call-40'), liveTool('call-41', { pending: true })]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(false)
      expect(recovered.caughtUp).toBe(false)
      expect(countPrompts(recovered.messages)).toBe(0)
      expect(recovered.messages).toHaveLength(1)

      const backfilled = mergeOlderTranscriptPage(recovered.messages, toChatMessages(olderStoredRows))

      expect(countPrompts(backfilled)).toBe(1)
      expect(backfilled[0].role).toBe('user')
    })

    it('preserves and settles a running parallel tool from the stored assistant batch without duplicating it', () => {
      // Stock Hermes persists assistant(tool_calls=[A, B]) before running tools
      // and writes role="tool" results after the batch finishes.
      const storedMidBatch: SessionMessage[] = [
        ...storedToolRound(40, 'call-40'),
        {
          id: 42,
          role: 'assistant',
          content: '',
          timestamp: at(42),
          tool_calls: [
            { id: 'call-par-a', type: 'function', function: { name: 'read_file', arguments: '{"path":"a.ts"}' } },
            { id: 'call-par-b', type: 'function', function: { name: 'read_file', arguments: '{"path":"b.ts"}' } }
          ]
        } as SessionMessage
      ]
      const base = toChatMessages(storedMidBatch)
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [
            liveTool('call-40'),
            liveTool('call-par-a', { pending: true, timestamp: at(42) }),
            liveTool('call-par-b', { timestamp: at(42), completedAt: at(43) })
          ]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })
      const parAParts = recovered.messages.flatMap(message =>
        message.parts.filter(part => part.type === 'tool-call' && part.toolCallId === 'call-par-a')
      )

      expect(parAParts).toHaveLength(1)
      expect(parAParts[0]).not.toHaveProperty('completedAt')
      expect(parAParts[0]).not.toHaveProperty('result')
      expect(countPrompts(recovered.messages)).toBe(0)

      // Deliver A's completion through the real owner lookup + part upsert and
      // confirm the visible card settles in place with its result.
      const completePayload = { name: 'read_file', result: 'slow-a-done', tool_id: 'call-par-a' }
      const ownerId = toolCallOwnerMessageId(recovered.messages, completePayload, 'complete')

      expect(ownerId).toBe(recovered.messages[0].id)

      const settledParts = upsertToolPart(recovered.messages[0].parts, completePayload, 'complete', at(44))
      const settledA = settledParts.find(part => part.type === 'tool-call' && part.toolCallId === 'call-par-a')

      expect(settledA).toMatchObject({ result: 'slow-a-done', completedAt: at(44) })
    })

    it('does not resurrect an aged-off missed-completion tool before a page-cut unpaired stored tool result', () => {
      // Page window starts at row 41 (unpaired tool result for B after
      // assistant([A, B]) and tool(A) aged off the top of the 120-row page).
      const unpairedPage: SessionMessage[] = [
        {
          id: 41,
          role: 'tool',
          content: 'ok-b',
          tool_call_id: 'call-cut-b',
          tool_name: 'read_file',
          timestamp: at(41)
        } as SessionMessage,
        ...storedToolRound(42, 'call-42')
      ]
      const base = toChatMessages(unpairedPage)
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-cut-a', { pending: true }), liveTool('call-cut-b')]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })
      const revivedA = recovered.messages.flatMap(message =>
        message.parts.filter(part => part.type === 'tool-call' && part.toolCallId === 'call-cut-a')
      )

      expect(revivedA).toHaveLength(0)
      expect(countPrompts(recovered.messages)).toBe(0)
    })

    it('keeps only the unpersisted live suffix without re-appending the prompt when the journal is ahead of REST', () => {
      const base = toChatMessages(newestPageRows.slice(0, 4))
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [
            liveTool('call-1'),
            liveTool('call-40'),
            liveTool('call-41'),
            liveTool('call-42', { pending: true }),
            { type: 'text', text: 'wrapping up the audit' }
          ]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(true)
      expect(countPrompts(recovered.messages)).toBe(0)
      expect(recovered.messages).toHaveLength(2)

      const appended = recovered.messages[1]
      const appendedTools = appended.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))

      expect(appendedTools).toEqual(['call-42'])
      expect(chatMessageText(appended)).toContain('wrapping up the audit')
    })

    it('marks the journal caught up on an idle resume once a prompt-omitted turn is settled', () => {
      const base = toChatMessages([
        ...newestPageRows,
        { id: 46, role: 'assistant', content: 'All checks passed.', timestamp: at(46) } as SessionMessage
      ])
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: false,
          parts: [liveTool('call-1'), liveTool('call-40'), liveTool('call-41')]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: false })

      expect(recovered.applied).toBe(false)
      expect(recovered.caughtUp).toBe(true)
      expect(countPrompts(recovered.messages)).toBe(0)
    })

    it('still recovers a genuinely new unpersisted turn with disjoint tool calls after a prompt-omitted page', () => {
      const base = toChatMessages(newestPageRows)
      const tail: ChatMessage[] = [
        {
          id: 'user-sub-next',
          role: 'user',
          parts: [{ type: 'text', text: 'next unrelated prompt' }],
          timestamp: at(90)
        },
        {
          id: 'assistant-stream-2',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-900', { pending: true })]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(true)
      expect(countPrompts(recovered.messages, 'next unrelated prompt')).toBe(1)
    })

    it('does not treat a same-id collision on a different tool name as the truncated turn', () => {
      const base = toChatMessages(newestPageRows)
      const tail: ChatMessage[] = [
        { id: 'user-sub-collision', role: 'user', parts: [{ type: 'text', text: 'new command' }], timestamp: at(90) },
        {
          id: 'assistant-stream-2',
          role: 'assistant',
          pending: true,
          parts: [
            liveTool('call-40', { toolName: 'terminal' }),
            liveTool('call-901', { pending: true, toolName: 'terminal' })
          ]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(true)
      expect(countPrompts(recovered.messages, 'new command')).toBe(1)
    })

    it('inserts uncovered sealed rows and overlays the live projection row on a prompt-omitted page', () => {
      const projection: ChatMessage = {
        id: 'assistant-inflight-live',
        role: 'assistant',
        pending: true,
        parts: [{ type: 'text', text: 'Drafting summary' }]
      }
      const base = [...toChatMessages(newestPageRows), projection]
      const tail: ChatMessage[] = [
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-sealed-1',
          role: 'assistant',
          pending: false,
          parts: [liveTool('call-40'), liveTool('call-41'), liveTool('call-42'), liveTool('call-43')]
        },
        {
          id: 'assistant-stream-2',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-44', { pending: true }), { type: 'text', text: 'Drafting summary' }]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(true)
      expect(recovered.streamId).toBe('assistant-inflight-live')
      expect(countPrompts(recovered.messages)).toBe(0)
      expect(recovered.messages.at(-1)?.id).toBe('assistant-inflight-live')

      const sealedIndex = recovered.messages.findIndex(message => message.id === 'assistant-sealed-1')
      const projectionIndex = recovered.messages.findIndex(message => message.id === 'assistant-inflight-live')
      expect(sealedIndex).toBeGreaterThanOrEqual(0)
      expect(sealedIndex).toBeLessThan(projectionIndex)
      expect(
        recovered.messages[sealedIndex].parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
      ).toEqual(['call-43'])

      const allToolIds = recovered.messages.flatMap(message =>
        message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
      )
      expect(allToolIds).toEqual(['call-40', 'call-41', 'call-42', 'call-43', 'call-44'])
    })

    describe('early tab close before the latest page advances past all journaled tool calls', () => {
      beforeEach(() => {
        vi.useFakeTimers()
        window.localStorage.clear()
        resetInFlightTurnJournalStateForTests()
        vi.mocked(getOlderSessionMessages).mockReset()
      })

      afterEach(() => {
        resetInFlightTurnJournalStateForTests()
        window.localStorage.clear()
        vi.useRealTimers()
      })

      it('does not append a stale early-close journal when the owner confirms the same running admission and the page holds newer rows', async () => {
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            {
              id: 'user-1ef9e9b9-5b6c-460c-ae76-184c887aee76',
              role: 'user',
              parts: [{ type: 'text', text: PROMPT }],
              timestamp: at(1)
            },
            {
              id: 'assistant-stream-early',
              role: 'assistant',
              pending: true,
              parts: [liveTool('call-1'), liveTool('call-2')]
            }
          ],
          storedSessionId: 'stored-early',
          streamId: 'assistant-stream-early',
          turnAdmissionId: 'adm-1',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const base = toChatMessages(newestPageRows)
        const owner = ownerPendingTurns([
          { admission_id: 'adm-1', input_id: '1ef9e9b9-5b6c-460c-ae76-184c887aee76', status: 'started' }
        ])

        const recovered = recoverInFlightTurnJournal('stored-early', base, {
          keepPending: true,
          owner,
          turnStartedAt: at(1)
        })

        expect(recovered.applied).toBe(false)
        expect(countPrompts(recovered.messages)).toBe(0)
        expect(recovered.messages).toBe(base)
      })

      it('does not append a stale early-close journal when the journaled user rowId predates the newest page', () => {
        const base = toChatMessages(newestPageRows)
        const tail: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-stream-early',
            role: 'assistant',
            pending: true,
            parts: [liveTool('call-1'), liveTool('call-2')]
          }
        ]

        const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

        expect(recovered.applied).toBe(false)
        expect(countPrompts(recovered.messages)).toBe(0)
      })

      it('does not append the aged-off original prompt behind a persisted mid-turn steer when the tab closed early', () => {
        const pageWithSteer = toChatMessages([
          ...storedToolRound(40, 'call-40'),
          storedUser(45, STEER, 'sub-steer'),
          ...storedToolRound(46, 'call-46')
        ])
        const tail: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-stream-early',
            role: 'assistant',
            pending: true,
            parts: [liveTool('call-1'), liveTool('call-2')]
          }
        ]

        const recovered = mergeInFlightMessages(pageWithSteer, tail, {
          keepPending: true,
          sameActiveTurn: true,
          turnStartedAt: at(1)
        })

        expect(recovered.applied).toBe(false)
        expect(countPrompts(recovered.messages, PROMPT)).toBe(0)
        expect(countPrompts(recovered.messages, STEER)).toBe(1)
      })

      it('still appends a genuinely new unpersisted turn after a prompt-omitted older turn', () => {
        const base = toChatMessages(newestPageRows)
        const tail: ChatMessage[] = [
          {
            id: 'user-sub-new',
            role: 'user',
            parts: [{ type: 'text', text: 'brand new follow-up' }],
            timestamp: at(500)
          },
          {
            id: 'assistant-stream-new',
            role: 'assistant',
            pending: true,
            parts: [liveTool('call-new-1', { pending: true })]
          }
        ]

        const recovered = mergeInFlightMessages(base, tail, {
          keepPending: true,
          sameActiveTurn: true,
          turnStartedAt: at(500)
        })

        expect(recovered.applied).toBe(true)
        expect(countPrompts(recovered.messages, 'brand new follow-up')).toBe(1)
      })

      it('retains an unpersisted final text reply on crash recovery while still suppressing the aged-off bound prompt', () => {
        const base = toChatMessages(newestPageRows)
        const tail: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-final-crash',
            role: 'assistant',
            pending: false,
            parts: [{ type: 'text', text: 'Final crash-recovered summary' }],
            timestamp: at(160)
          }
        ]

        const recovered = mergeInFlightMessages(base, tail, { keepPending: false })

        expect(recovered.applied).toBe(true)
        expect(recovered.caughtUp).toBe(false)
        expect(countPrompts(recovered.messages)).toBe(0)
        expect(recovered.messages.at(-1)?.parts).toEqual([{ type: 'text', text: 'Final crash-recovered summary' }])
      })

      it('preserves text/reasoning part timestamps through journal storage so stale mixed-bubble text is dropped and newer post-tool text survives', async () => {
        const base = toChatMessages(newestPageRows)

        // Newer post-tool final chunk survives journal serialization + recovery.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-mixed-newer',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [liveTool('call-1'), { type: 'text', text: 'Final mixed-bubble summary', timestamp: at(160) }]
            }
          ],
          storedSessionId: 'stored-mixed-newer',
          streamId: 'assistant-mixed-newer',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const newerRecovered = recoverInFlightTurnJournal('stored-mixed-newer', base)

        expect(newerRecovered.applied).toBe(true)
        expect(newerRecovered.caughtUp).toBe(false)
        expect(countPrompts(newerRecovered.messages)).toBe(0)
        expect(newerRecovered.messages.at(-1)?.parts).toEqual([
          { type: 'text', text: 'Final mixed-bubble summary', timestamp: at(160) }
        ])

        // Stale pre-page post-tool commentary is rejected after journal round-trip.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-mixed-stale',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [liveTool('call-1'), { type: 'text', text: 'Early step commentary', timestamp: at(5) }]
            }
          ],
          storedSessionId: 'stored-mixed-stale',
          streamId: 'assistant-mixed-stale',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const staleRecovered = recoverInFlightTurnJournal('stored-mixed-stale', base)

        expect(staleRecovered.applied).toBe(false)
        expect(staleRecovered.caughtUp).toBe(true)
        expect(countPrompts(staleRecovered.messages)).toBe(0)
      })

      it('preserves newer unpersisted tool calls through journal storage when an aged-off prompt has no tool overlap with REST', async () => {
        const base = toChatMessages(newestPageRows)

        // Bounded journal dropped intermediate overlapping rounds, keeping the
        // aged-off user row plus a newer unpersisted tool bubble after REST.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-newer-tools',
              role: 'assistant',
              pending: false,
              timestamp: at(150),
              parts: [
                { ...liveTool('call-150'), timestamp: at(150), completedAt: at(151) },
                { ...liveTool('call-151', { pending: true }), timestamp: at(152) }
              ]
            }
          ],
          storedSessionId: 'stored-newer-tools',
          streamId: 'assistant-newer-tools',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const recovered = recoverInFlightTurnJournal('stored-newer-tools', base)

        expect(recovered.applied).toBe(true)
        expect(recovered.caughtUp).toBe(false)
        expect(countPrompts(recovered.messages)).toBe(0)
        expect(
          recovered.messages.at(-1)?.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
        ).toEqual(['call-150', 'call-151'])
        // Idle recovery must not clear the journal when uncovered tools remain.
        expect(readInFlightTurnJournal('stored-newer-tools')).not.toBeNull()

        // Mixed bubble with an older pre-page tool followed by a newer
        // unpersisted tool and final text retains only the newer suffix.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-mixed-tools',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [
                { ...liveTool('call-1'), timestamp: at(2), completedAt: at(3) },
                { ...liveTool('call-155'), timestamp: at(155), completedAt: at(156) },
                { type: 'text', text: 'Crash summary after new tool', timestamp: at(157) }
              ]
            }
          ],
          storedSessionId: 'stored-mixed-tools',
          streamId: 'assistant-mixed-tools',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const mixedRecovered = recoverInFlightTurnJournal('stored-mixed-tools', base)

        expect(mixedRecovered.applied).toBe(true)
        expect(mixedRecovered.caughtUp).toBe(false)
        expect(countPrompts(mixedRecovered.messages)).toBe(0)
        expect(mixedRecovered.messages.at(-1)?.parts).toMatchObject([
          { type: 'tool-call', toolCallId: 'call-155', timestamp: at(155), completedAt: at(156) },
          { type: 'text', text: 'Crash summary after new tool', timestamp: at(157) }
        ])

        // Uses part-level completion timestamps on a multi-tool committed page
        // so tools older than the page's latest tool are still dropped.
        const longPageBase = toChatMessages([...storedToolRound(40, 'call-40'), ...storedToolRound(120, 'call-120')])
        const staleMidTurn = mergeInFlightMessages(
          longPageBase,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-older-tool',
              role: 'assistant',
              pending: false,
              timestamp: at(80),
              parts: [{ ...liveTool('call-80'), timestamp: at(80), completedAt: at(81) }]
            }
          ],
          { keepPending: false }
        )

        expect(staleMidTurn.applied).toBe(false)
        expect(staleMidTurn.caughtUp).toBe(true)
      })

      it('handles legacy untimed tools, untimed post-tool text, out-of-order parallel tool completion, and error-only assistant rows', async () => {
        const base = toChatMessages(newestPageRows)

        // A1: Legacy snapshot saved by the shipped build (untimed tool part
        // inside a bubble whose message.timestamp is newer than the REST page)
        // retains its uncovered tool and keeps the idle journal intact; older
        // bubbles, untimed bubbles, and already-committed IDs still drop.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-legacy-untimed',
              role: 'assistant',
              pending: false,
              timestamp: at(150),
              parts: [liveTool('call-legacy-1')]
            }
          ],
          storedSessionId: 'stored-legacy-untimed',
          streamId: 'assistant-legacy-untimed',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const legacyUntimed = recoverInFlightTurnJournal('stored-legacy-untimed', base)

        expect(legacyUntimed.applied).toBe(true)
        expect(legacyUntimed.caughtUp).toBe(false)
        expect(
          legacyUntimed.messages.at(-1)?.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
        ).toEqual(['call-legacy-1'])
        expect(readInFlightTurnJournal('stored-legacy-untimed')).not.toBeNull()

        const legacyOlderBubble = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-legacy-old',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [liveTool('call-legacy-old')]
            }
          ],
          { keepPending: false }
        )

        expect(legacyOlderBubble.applied).toBe(false)
        expect(legacyOlderBubble.caughtUp).toBe(true)

        const legacyNoBubbleTs = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            { id: 'assistant-legacy-nots', role: 'assistant', pending: false, parts: [liveTool('call-legacy-nots')] }
          ],
          { keepPending: false }
        )

        expect(legacyNoBubbleTs.applied).toBe(false)
        expect(legacyNoBubbleTs.caughtUp).toBe(true)

        const legacyAlreadyCommitted = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-legacy-dup',
              role: 'assistant',
              pending: false,
              timestamp: at(150),
              parts: [liveTool('call-40')]
            }
          ],
          { keepPending: false }
        )

        expect(legacyAlreadyCommitted.applied).toBe(false)
        expect(legacyAlreadyCommitted.caughtUp).toBe(true)

        // A2: Mixed bubble started at t=2 with a newer tool at t=155 and an
        // untimestamped final text part retains both the newer tool and text.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: false,
          messages: [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-mixed-untimed-text',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [
                liveTool('call-1', { timestamp: at(2), completedAt: at(3) }),
                liveTool('call-155', { timestamp: at(155), completedAt: at(156) }),
                { type: 'text', text: 'Untimed post-tool summary' }
              ]
            }
          ],
          storedSessionId: 'stored-mixed-untimed-text',
          streamId: 'assistant-mixed-untimed-text',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        const mixedUntimed = recoverInFlightTurnJournal('stored-mixed-untimed-text', base)

        expect(mixedUntimed.applied).toBe(true)
        expect(mixedUntimed.caughtUp).toBe(false)
        expect(mixedUntimed.messages.at(-1)?.parts).toMatchObject([
          { type: 'tool-call', toolCallId: 'call-155', timestamp: at(155), completedAt: at(156) },
          { type: 'text', text: 'Untimed post-tool summary' }
        ])

        // A3: Parallel tool calls finishing out of part order preserve the
        // earlier-listed call whose completion is newer than the REST cutoff.
        const parallelRecovered = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-parallel',
              role: 'assistant',
              pending: false,
              timestamp: at(30),
              parts: [
                liveTool('call-parallel-a', { timestamp: at(30), completedAt: at(150) }),
                liveTool('call-parallel-b', { timestamp: at(30), completedAt: at(35) })
              ]
            }
          ],
          { keepPending: false }
        )

        expect(parallelRecovered.applied).toBe(true)
        expect(parallelRecovered.caughtUp).toBe(false)
        expect(
          parallelRecovered.messages.at(-1)?.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
        ).toEqual(['call-parallel-a'])

        // A4: Newer error-only assistant row (empty parts) is preserved; older
        // pre-page error-only row is dropped.
        const newerError = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-err-new',
              role: 'assistant',
              pending: false,
              parts: [],
              error: 'Model timed out',
              timestamp: at(160)
            }
          ],
          { keepPending: false }
        )

        expect(newerError.applied).toBe(true)
        expect(newerError.caughtUp).toBe(false)
        expect(newerError.messages.at(-1)?.error).toBe('Model timed out')

        const olderError = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-err-old',
              role: 'assistant',
              pending: false,
              parts: [],
              error: 'Transient blip',
              timestamp: at(5)
            }
          ],
          { keepPending: false }
        )

        expect(olderError.applied).toBe(false)
        expect(olderError.caughtUp).toBe(true)

        // A5: Untimed text BEFORE the first tool uses bubble start timestamp
        // (dropped when bubble started at t=2 < REST cutoff t=44), even when
        // every tool in that bubble is newer than the page.
        const leadingTextDropped = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-leading-commentary',
              role: 'assistant',
              pending: false,
              timestamp: at(2),
              parts: [
                { type: 'text', text: 'Leading pre-page commentary' },
                liveTool('call-155', { timestamp: at(155), completedAt: at(156) })
              ]
            }
          ],
          { keepPending: false }
        )

        expect(leadingTextDropped.applied).toBe(true)
        expect(leadingTextDropped.caughtUp).toBe(false)
        expect(leadingTextDropped.messages.at(-1)?.parts).toMatchObject([
          { type: 'tool-call', toolCallId: 'call-155', timestamp: at(155), completedAt: at(156) }
        ])

        // A6: Cross-message stale boundary prevents untimed interim text before
        // an older tool row from replaying, while still preserving an earlier
        // row's independently newer tool completion.
        const staleBoundaryAcrossRows = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-untimed-interim',
              role: 'assistant',
              pending: false,
              parts: [{ type: 'text', text: 'Earlier untimed interim' }]
            },
            {
              id: 'assistant-stale-tool-row',
              role: 'assistant',
              pending: false,
              timestamp: at(30),
              parts: [liveTool('call-35', { timestamp: at(30), completedAt: at(35) })]
            }
          ],
          { keepPending: false }
        )

        expect(staleBoundaryAcrossRows.applied).toBe(false)
        expect(staleBoundaryAcrossRows.caughtUp).toBe(true)

        const newerToolAcrossStaleRow = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-parallel-row-1',
              role: 'assistant',
              pending: false,
              timestamp: at(30),
              parts: [liveTool('call-row-a', { timestamp: at(30), completedAt: at(150) })]
            },
            {
              id: 'assistant-parallel-row-2',
              role: 'assistant',
              pending: false,
              timestamp: at(30),
              parts: [liveTool('call-row-b', { timestamp: at(30), completedAt: at(35) })]
            }
          ],
          { keepPending: false }
        )

        expect(newerToolAcrossStaleRow.applied).toBe(true)
        expect(newerToolAcrossStaleRow.caughtUp).toBe(false)
        expect(
          newerToolAcrossStaleRow.messages
            .at(-1)
            ?.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
        ).toEqual(['call-row-a'])

        // A7: Same-bubble untimed commentary preceding a stale tool (with no
        // message timestamp) is rejected instead of replaying via bubble-time.
        const untimedBeforeStaleTool = mergeInFlightMessages(
          base,
          [
            { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-untimed-pre-tool',
              role: 'assistant',
              pending: false,
              parts: [
                { type: 'text', text: 'Pre-tool commentary in untimed bubble' },
                liveTool('call-35', { timestamp: at(30), completedAt: at(35) })
              ]
            }
          ],
          { keepPending: false }
        )

        expect(untimedBeforeStaleTool.applied).toBe(false)
        expect(untimedBeforeStaleTool.caughtUp).toBe(true)
      })

      it('does not retain an older pre-page text bubble when the tab closed early and the turn crashed later', () => {
        const base = toChatMessages(newestPageRows)
        const tail: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-early-text',
            role: 'assistant',
            pending: false,
            parts: [{ type: 'text', text: 'Starting check...' }],
            timestamp: at(2)
          }
        ]

        const recovered = mergeInFlightMessages(base, tail, { keepPending: false })

        expect(recovered.applied).toBe(false)
        expect(recovered.caughtUp).toBe(true)
        expect(countPrompts(recovered.messages)).toBe(0)
      })

      it('verifies a rowId-less early-close journal against older pages via before_cursor on the REST fallback', async () => {
        const subId = '1ef9e9b9-5b6c-460c-ae76-184c887aee76'

        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            { id: `user-${subId}`, role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-stream-early',
              role: 'assistant',
              pending: true,
              parts: [liveTool('call-1'), liveTool('call-2')]
            }
          ],
          storedSessionId: 'stored-fallback',
          streamId: 'assistant-stream-early',
          turnAdmissionId: 'adm-1',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        vi.mocked(getOlderSessionMessages).mockResolvedValueOnce({
          session_id: 'stored-fallback',
          messages: [storedUser(1, PROMPT, subId), ...storedToolRound(2, 'call-1')],
          pagination: { has_more: false, limit: 120, next_cursor: null, offset: 120, order: 'latest', returned: 3 }
        })

        const base = toChatMessages(newestPageRows)
        const recovered = await recoverFallbackInFlightTurn(
          'stored-fallback',
          'default',
          {
            messages: newestPageRows,
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-40',
              offset: 0,
              order: 'latest',
              returned: newestPageRows.length
            }
          },
          base,
          () => true,
          () => base
        )

        expect(getOlderSessionMessages).toHaveBeenCalledWith(
          'stored-fallback',
          'default',
          newestPageRows.length,
          undefined,
          'cursor-40'
        )
        expect(recovered.applied).toBe(false)
        expect(recovered.caughtUp).toBe(true)
        expect(countPrompts(recovered.messages)).toBe(0)
      })

      it('keeps the journal intact without appending when >4 older pages remain prompt-free on REST fallback', async () => {
        const subId = '1ef9e9b9-5b6c-460c-ae76-184c887aee76'

        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            { id: `user-${subId}`, role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            {
              id: 'assistant-stream-early',
              role: 'assistant',
              pending: true,
              parts: [liveTool('call-1')]
            }
          ],
          storedSessionId: 'stored-deep',
          streamId: 'assistant-stream-early',
          turnAdmissionId: 'adm-deep',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        vi.mocked(getOlderSessionMessages).mockImplementation(async (_sid, _scope, offset) => ({
          session_id: 'stored-deep',
          messages: storedToolRound(200 - offset, `call-mid-${offset}`),
          pagination: {
            has_more: true,
            limit: 120,
            next_cursor: `cursor-${offset + 120}`,
            offset,
            order: 'latest',
            returned: 2
          }
        }))

        const base = toChatMessages(newestPageRows)
        const recovered = await recoverFallbackInFlightTurn(
          'stored-deep',
          'default',
          {
            messages: newestPageRows,
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-120',
              offset: 0,
              order: 'latest',
              returned: newestPageRows.length
            }
          },
          base,
          () => true,
          () => base
        )

        expect(getOlderSessionMessages).toHaveBeenCalledTimes(4)
        expect(recovered.applied).toBe(false)
        expect(recovered.caughtUp).toBe(false)
        expect(countPrompts(recovered.messages)).toBe(0)
        expect(readInFlightTurnJournal('stored-deep')).not.toBeNull()
      })

      it('walks past an unmatched mid-turn steer and a zero-display-row page to find the original prompt farther back', async () => {
        const subId = '1ef9e9b9-5b6c-460c-ae76-184c887aee76'

        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            { id: `user-${subId}`, role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
            { id: 'assistant-stream-early', role: 'assistant', pending: true, parts: [liveTool('call-1')] }
          ],
          storedSessionId: 'stored-steer',
          streamId: 'assistant-stream-early',
          turnStartedAt: at(1) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        vi.mocked(getOlderSessionMessages)
          .mockResolvedValueOnce({
            session_id: 'stored-steer',
            messages: [storedUser(20, 'Mid-turn steer', '22222222-3333-4444-5555-666666666666')],
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-20',
              offset: 120,
              order: 'latest',
              returned: 1
            }
          })
          .mockResolvedValueOnce({
            session_id: 'stored-steer',
            messages: [],
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-10',
              offset: 240,
              order: 'latest',
              returned: 0
            }
          })
          .mockResolvedValueOnce({
            session_id: 'stored-steer',
            messages: [storedUser(1, PROMPT, subId)],
            pagination: { has_more: false, limit: 120, next_cursor: null, offset: 360, order: 'latest', returned: 1 }
          })

        const base = toChatMessages(newestPageRows)
        const recovered = await recoverFallbackInFlightTurn(
          'stored-steer',
          'default',
          {
            messages: newestPageRows,
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-40',
              offset: 0,
              order: 'latest',
              returned: newestPageRows.length
            }
          },
          base,
          () => true,
          () => base
        )

        expect(getOlderSessionMessages).toHaveBeenCalledTimes(3)
        expect(recovered.applied).toBe(false)
        expect(recovered.caughtUp).toBe(true)
        expect(countPrompts(recovered.messages)).toBe(0)
      })

      it('prefers submissionId over colliding toolCallIds and checks toolName on tool-only REST fallback matches', async () => {
        const newSubId = 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'

        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            {
              id: `user-${newSubId}`,
              role: 'user',
              parts: [{ type: 'text', text: 'new turn prompt' }],
              timestamp: at(500)
            },
            {
              id: 'assistant-stream-new',
              role: 'assistant',
              pending: true,
              parts: [liveTool('call-reused')]
            }
          ],
          storedSessionId: 'stored-collide',
          streamId: 'assistant-stream-new',
          turnAdmissionId: 'adm-new',
          turnStartedAt: at(500) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        vi.mocked(getOlderSessionMessages).mockResolvedValueOnce({
          session_id: 'stored-collide',
          messages: [
            storedUser(1, PROMPT, '11111111-2222-3333-4444-555555555555'),
            ...storedToolRound(2, 'call-reused', 'terminal')
          ],
          pagination: { has_more: false, limit: 120, next_cursor: null, offset: 120, order: 'latest', returned: 3 }
        })

        const base = toChatMessages(newestPageRows)
        const recovered = await recoverFallbackInFlightTurn(
          'stored-collide',
          'default',
          {
            messages: newestPageRows,
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-40',
              offset: 0,
              order: 'latest',
              returned: newestPageRows.length
            }
          },
          base,
          () => true,
          () => base
        )

        expect(recovered.applied).toBe(true)
        expect(countPrompts(recovered.messages, 'new turn prompt')).toBe(1)

        // Tool-only journal (no UUID submissionId) rejects mismatched toolName too.
        persistInFlightTurnState({
          awaitingResponse: false,
          busy: true,
          messages: [
            {
              id: 'user-legacy-prompt',
              role: 'user',
              parts: [{ type: 'text', text: 'legacy prompt' }],
              timestamp: at(600)
            },
            {
              id: 'assistant-stream-legacy',
              role: 'assistant',
              pending: true,
              parts: [liveTool('call-reused')]
            }
          ],
          storedSessionId: 'stored-legacy',
          streamId: 'assistant-stream-legacy',
          turnStartedAt: at(600) * 1000
        })
        await vi.advanceTimersByTimeAsync(500)

        vi.mocked(getOlderSessionMessages).mockResolvedValueOnce({
          session_id: 'stored-legacy',
          messages: [storedUser(1, PROMPT), ...storedToolRound(2, 'call-reused', 'terminal')],
          pagination: { has_more: false, limit: 120, next_cursor: null, offset: 120, order: 'latest', returned: 3 }
        })

        const legacyRecovered = await recoverFallbackInFlightTurn(
          'stored-legacy',
          'default',
          {
            messages: newestPageRows,
            pagination: {
              has_more: true,
              limit: 120,
              next_cursor: 'cursor-40',
              offset: 0,
              order: 'latest',
              returned: newestPageRows.length
            }
          },
          base,
          () => true,
          () => base
        )

        expect(legacyRecovered.applied).toBe(true)
        expect(countPrompts(legacyRecovered.messages, 'legacy prompt')).toBe(1)
      })
    })
  })

  describe('warm reopen and background refresh on a prompt-omitted page', () => {
    const compositions = {
      'background refresh': (page: ChatMessage[], window: ChatMessage[]) =>
        preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window),
      'warm reopen': (page: ChatMessage[], window: ChatMessage[]) =>
        reconcileDurableHistory(graftRefreshedTailOntoBackfill(page, window), window)
    }

    describe.each(Object.entries(compositions))('through %s', (_label, refresh) => {
      it('does not append an unbound optimistic prompt after a prompt-omitted hydrated page', () => {
        const window: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-stream-1',
            role: 'assistant',
            pending: true,
            parts: [liveTool('call-1'), liveTool('call-2'), liveTool('call-40'), liveTool('call-41', { pending: true })]
          }
        ]

        const refreshed = refresh(toChatMessages(newestPageRows), window)

        expect(countPrompts(refreshed)).toBe(0)

        const backfilled = mergeOlderTranscriptPage(refreshed, toChatMessages(olderStoredRows))

        expect(countPrompts(backfilled)).toBe(1)
        expect(backfilled[0].role).toBe('user')
      })

      it('does not re-append the original prompt when a mid-turn steer is already on the newest page', () => {
        const window: ChatMessage[] = [
          { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
          {
            id: 'assistant-interim-1',
            role: 'assistant',
            interim: true,
            pending: false,
            parts: [liveTool('call-1'), liveTool('call-40')]
          },
          { id: 'user-sub-steer', role: 'user', parts: [{ type: 'text', text: STEER }], timestamp: at(45) },
          {
            id: 'assistant-stream-2',
            role: 'assistant',
            pending: true,
            parts: [liveTool('call-46', { pending: true })]
          }
        ]

        const pageWithSteer = toChatMessages([
          ...storedToolRound(40, 'call-40'),
          storedUser(45, STEER, 'sub-steer'),
          ...storedToolRound(46, 'call-46')
        ])

        const refreshed = refresh(pageWithSteer, window)

        expect(countPrompts(refreshed, PROMPT)).toBe(0)
        expect(countPrompts(refreshed, STEER)).toBe(1)
      })
    })
  })

  describe('appendLiveSessionProjection on a prompt-omitted page', () => {
    it('suppresses a duplicate user-inflight bubble when committed assistant rows were written during the running turn', () => {
      const base = toChatMessages(newestPageRows)
      const projected = appendLiveSessionProjection(base, {
        session_id: 'rt-1',
        turn_started_at: at(1),
        inflight: { user: PROMPT, assistant: '', streaming: true }
      })

      expect(countPrompts(projected)).toBe(0)
    })

    it('still projects user-inflight when the prompt-omitted page holds an older turn written before this turn started', () => {
      const base = toChatMessages(newestPageRows)
      const projected = appendLiveSessionProjection(base, {
        session_id: 'rt-1',
        turn_started_at: at(500),
        inflight: { user: 'brand new follow-up', assistant: '', streaming: true }
      })

      expect(countPrompts(projected, 'brand new follow-up')).toBe(1)
    })

    it('suppresses a duplicate user-inflight bubble behind a persisted mid-turn steer and renders the original once after backfill', () => {
      const pageWithSteer = toChatMessages([
        ...storedToolRound(40, 'call-40'),
        storedUser(45, STEER, 'sub-steer'),
        ...storedToolRound(46, 'call-46')
      ])
      const projected = appendLiveSessionProjection(pageWithSteer, {
        session_id: 'rt-1',
        turn_started_at: at(1),
        inflight: { user: PROMPT, assistant: 'continuing after steer', streaming: true }
      })

      expect(countPrompts(projected, PROMPT)).toBe(0)
      expect(countPrompts(projected, STEER)).toBe(1)

      const backfilled = mergeOlderTranscriptPage(projected, toChatMessages(olderStoredRows))

      expect(countPrompts(backfilled, PROMPT)).toBe(1)
      expect(countPrompts(backfilled, STEER)).toBe(1)
      expect(backfilled[0].rowId).toBe(1)
    })

    it('suppresses a duplicate user-inflight bubble when a pre-turn [System: gateway marker sits on a prompt-omitted page', () => {
      const pageWithSystemMarker = toChatMessages([
        {
          id: 39,
          role: 'user',
          content: '[System: The active model for this chat has changed to claude-opus.]',
          timestamp: at(5)
        } as SessionMessage,
        ...storedToolRound(40, 'call-40'),
        ...storedToolRound(42, 'call-41')
      ])
      const projected = appendLiveSessionProjection(pageWithSystemMarker, {
        session_id: 'rt-1',
        turn_started_at: at(10),
        inflight: { user: PROMPT, assistant: '', streaming: true }
      })

      expect(countPrompts(projected)).toBe(0)
    })

    it('does not let a newer [System: gateway marker alone suppress a genuinely unpersisted new prompt', () => {
      const pageWithNewerMarker = toChatMessages([
        storedUser(1, PROMPT, 'sub-1'),
        { id: 2, role: 'assistant', content: 'Previous reply.', timestamp: at(10) } as SessionMessage,
        {
          id: 3,
          role: 'user',
          content: '[System: The active model for this chat has changed to claude-opus.]',
          timestamp: at(50)
        } as SessionMessage
      ])
      const projected = appendLiveSessionProjection(pageWithNewerMarker, {
        session_id: 'rt-1',
        turn_started_at: at(45),
        inflight: { user: 'brand new follow-up', assistant: '', streaming: true }
      })

      expect(countPrompts(projected, 'brand new follow-up')).toBe(1)
    })

    it('projects a repeated unpersisted prompt when an intervening committed reply predates turn_started_at before a [System: marker', () => {
      const pageWithPriorRepeatedPrompt = toChatMessages([
        storedUser(1, 'retry', 'sub-1'),
        { id: 2, role: 'assistant', content: 'Done.', timestamp: at(10) } as SessionMessage,
        {
          id: 3,
          role: 'user',
          content: '[System: The active model for this chat has changed to claude-opus.]',
          timestamp: at(20)
        } as SessionMessage
      ])
      const projected = appendLiveSessionProjection(pageWithPriorRepeatedPrompt, {
        session_id: 'rt-1',
        turn_started_at: at(30),
        inflight: { user: 'retry', assistant: '', streaming: true }
      })

      expect(countPrompts(projected, 'retry')).toBe(2)
      expect(projected.some(message => message.id === 'user-inflight-rt-1')).toBe(true)
    })

    it('does not attach a previous turn assistant row across a trailing [System: marker', () => {
      const pageWithTrailingMarker = toChatMessages([
        storedUser(1, 'prior prompt', 'sub-1'),
        { id: 2, role: 'assistant', content: 'Done.', timestamp: at(10) } as SessionMessage,
        {
          id: 3,
          role: 'user',
          content: '[System: The active model for this chat has changed to claude-opus.]',
          timestamp: at(20)
        } as SessionMessage
      ])
      const projected = appendLiveSessionProjection(pageWithTrailingMarker, {
        session_id: 'rt-1',
        turn_started_at: at(5),
        inflight: { user: 'prior prompt', assistant: 'Done.', streaming: true }
      })

      expect(projected.some(message => message.id === 'assistant-stream-rt-1')).toBe(true)
    })
  })

  describe('older-page backfill and overlap refresh deduplication', () => {
    it('retires an unbound optimistic user duplicate when mergeOlderTranscriptPage loads its stored prompt', () => {
      const existing: ChatMessage[] = [
        ...toChatMessages(newestPageRows),
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-43', { pending: true })]
        }
      ]

      const merged = mergeOlderTranscriptPage(existing, toChatMessages(olderStoredRows))

      expect(countPrompts(merged)).toBe(1)
      expect(merged[0].rowId).toBe(1)
      expect(merged.some(message => message.id === 'user-sub-long')).toBe(false)
      expect(merged.at(-1)?.id).toBe('assistant-stream-1')
    })

    it('keeps a distinct queued user send when mergeOlderTranscriptPage loads an earlier prompt', () => {
      const existing: ChatMessage[] = [
        ...toChatMessages(newestPageRows),
        { id: 'user-sub-queued', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(90) }
      ]

      const merged = mergeOlderTranscriptPage(existing, toChatMessages(olderStoredRows))

      expect(countPrompts(merged)).toBe(2)
      expect(merged.some(message => message.id === 'user-sub-queued')).toBe(true)
    })

    it('drops a duplicate live turn in mergeOverlappingTail when its stored prompt lives in the backfilled prefix', () => {
      const previous: ChatMessage[] = [
        ...toChatMessages([
          storedUser(1, PROMPT, 'sub-long'),
          ...storedToolRound(2, 'call-1'),
          ...storedToolRound(40, 'call-40')
        ]),
        { id: 'steer-anchor', role: 'user', rowId: 45, parts: [{ type: 'text', text: STEER }], timestamp: at(45) },
        { id: 'user-sub-long', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(1) },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-41', { pending: true })]
        }
      ]

      const newerTail = toChatMessages([
        ...storedToolRound(40, 'call-40'),
        storedUser(45, STEER, 'sub-steer'),
        ...storedToolRound(46, 'call-43')
      ])

      const grafted = graftRefreshedTailOntoBackfill(newerTail, previous)

      expect(countPrompts(grafted)).toBe(1)
      expect(grafted.some(message => message.id === 'user-sub-long')).toBe(false)
    })
  })
})
