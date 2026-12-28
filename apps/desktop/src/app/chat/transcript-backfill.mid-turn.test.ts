import { beforeEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { $transcriptTailBySessionId, recordTranscriptTail } from '@/store/transcript-tail'

import { _resetTranscriptBackfillForTests, backfillOlderTranscriptPage, olderPageRows } from './transcript-backfill'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getOlderSessionMessages: vi.fn(),
  getSessionMessages: vi.fn()
}))
const { getOlderSessionMessages } = await import('@/hermes')

beforeEach(() => {
  $transcriptTailBySessionId.set({})
  _resetTranscriptBackfillForTests()
})

it('reads a larger page while the transcript starts mid-turn, the usual one once it holds a prompt', async () => {
  const bubble = (role: ChatMessage['role'], hidden = false): ChatMessage => ({
    hidden,
    id: role,
    parts: [textPart(role)],
    role
  })
  const midTurn = olderPageRows([bubble('assistant'), bubble('user', true)])

  expect(midTurn).toBeGreaterThan(120)
  expect(olderPageRows([bubble('user'), bubble('assistant')])).toBeUndefined()

  const page = (id: number) => ({
    messages: [{ content: 'x', id, role: 'assistant' as const, timestamp: id }],
    pagination: { has_more: true, limit: 120, next_cursor: `c${id}`, offset: 0, order: 'latest' as const, returned: 1 },
    session_id: 'chat'
  })
  recordTranscriptTail('chat', page(9))
  vi.mocked(getOlderSessionMessages).mockResolvedValue(page(8))
  await backfillOlderTranscriptPage({
    applyOlderPage: () => true,
    isCurrent: () => true,
    limit: midTurn,
    storedSessionId: 'chat'
  })

  expect(vi.mocked(getOlderSessionMessages).mock.calls.map(call => call.slice(2))).toEqual([[1, midTurn, 'c9']])
})
