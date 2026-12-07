import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill, mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
import {
  appendLiveSessionProjection,
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory
} from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { mergeInFlightMessages } from '@/lib/inflight-turn-journal'
import type { SessionMessage } from '@/types/hermes'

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

const liveTool = (toolCallId: string, opts?: { pending?: boolean; toolName?: string }) => ({
  type: 'tool-call' as const,
  toolCallId,
  toolName: opts?.toolName ?? 'read_file',
  args: { path: 'a.ts' } as never,
  argsText: '{"path":"a.ts"}',
  ...(opts?.pending ? {} : { result: 'ok', completedAt: 2_000 })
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
        { id: 'user-sub-next', role: 'user', parts: [{ type: 'text', text: 'next unrelated prompt' }], timestamp: at(90) },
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
          parts: [liveTool('call-40'), liveTool('call-41'), liveTool('call-42')]
        },
        {
          id: 'assistant-stream-2',
          role: 'assistant',
          pending: true,
          parts: [liveTool('call-43', { pending: true }), { type: 'text', text: 'Drafting summary' }]
        }
      ]

      const recovered = mergeInFlightMessages(base, tail, { keepPending: true })

      expect(recovered.applied).toBe(true)
      expect(recovered.streamId).toBe('assistant-inflight-live')
      expect(countPrompts(recovered.messages)).toBe(0)
      expect(recovered.messages.at(-1)?.id).toBe('assistant-inflight-live')
      const allToolIds = recovered.messages.flatMap(message =>
        message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
      )
      expect(allToolIds).toEqual(['call-40', 'call-41', 'call-42', 'call-43'])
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
