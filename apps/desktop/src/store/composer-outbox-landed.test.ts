import { beforeEach, describe, expect, it, vi } from 'vitest'

import { getSessionMessages } from '@/api/sessions'
import { optimisticUserMatchesCommitted } from '@/app/session/hooks/use-session-actions/optimistic-user-dedup'
import { toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { sendLanded } from './composer-outbox-landed'

vi.mock('@/api/sessions', () => ({ getSessionMessages: vi.fn() }))
vi.mock('./admitted-submissions', () => ({ listedSubmissions: vi.fn(async () => null) }))

// The owner ran three waiting sends as one turn: the row keeps the first send's id and lists all.
const batchedRow = {
  content: 'first\n\nsecond\n\nthird',
  display_metadata: JSON.stringify({ submission_id: 'send-1', submission_ids: ['send-1', 'send-2', 'send-3'] }),
  id: 41,
  role: 'user',
  timestamp: Date.now() / 1000
} as unknown as SessionMessage

describe('batched prompt rows answer for every send they hold', () => {
  beforeEach(() => {
    vi.mocked(getSessionMessages).mockResolvedValue({ messages: [batchedRow], pagination: null } as never)
  })

  it('reports a lost-ack send landed when the stored row lists it as a batch member', async () => {
    await expect(sendLanded('stored-chat', 'send-1')).resolves.toBe(true)
    expect(getSessionMessages).toHaveBeenCalledWith(
      'stored-chat',
      undefined,
      expect.objectContaining({ inlineImages: false, toolPreviewChars: 1 }),
      { passive: true }
    )
    await expect(sendLanded('stored-chat', 'send-3')).resolves.toBe(true)
    await expect(sendLanded('stored-chat', 'send-9')).resolves.toBe(false)
  })

  it('retires the optimistic bubble of a later batch member against the stored row', () => {
    const [stored] = toChatMessages([batchedRow])

    expect(stored?.submissionId).toBe('send-1')
    expect(stored?.submissionIds).toEqual(['send-1', 'send-2', 'send-3'])

    const live = { id: 'user-send-2', parts: [{ text: 'second', type: 'text' }], role: 'user' } as never

    expect(optimisticUserMatchesCommitted(live, stored!)).toBe(true)
    expect(optimisticUserMatchesCommitted({ ...(live as object), id: 'user-send-9' } as never, stored!)).toBe(false)
  })
})
