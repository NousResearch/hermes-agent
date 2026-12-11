import { describe, expect, it } from 'vitest'

import type { SessionMessage } from '@/types/hermes'

import { chatMessageText, toChatMessages } from '.'

describe('compaction_boundary hydration', () => {
  it('hydrates a hidden compaction boundary row as a single system boundary marker without raw handoff text', () => {
    const messages = toChatMessages([
      { role: 'user', content: 'early turn', timestamp: 1 },
      {
        role: 'user',
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] internal summary',
        display_kind: 'hidden',
        display_metadata: { compaction_boundary: true },
        row_id: 42,
        timestamp: 2
      },
      { role: 'user', content: 'after compaction', timestamp: 3 }
    ])

    expect(messages).toHaveLength(3)
    expect(messages[1]).toMatchObject({
      role: 'system',
      compactionBoundary: true,
      rowId: 42,
      timestamp: 2
    })
    expect(chatMessageText(messages[1])).toBe('')
    expect(messages.map(chatMessageText).join(' ')).not.toContain('[CONTEXT COMPACTION')
  })

  it('inserts a single boundary row before a merged carrier that also carries live user text', () => {
    const messages = toChatMessages([
      {
        role: 'user',
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] internal summary',
        display_content: 'live user prompt after compaction',
        display_metadata: { compaction_boundary: true },
        row_id: 55,
        timestamp: 10
      } as SessionMessage
    ])

    expect(messages).toHaveLength(2)
    expect(messages[0]).toMatchObject({
      role: 'system',
      compactionBoundary: true,
      serverRowSpan: 0,
      timestamp: 10
    })
    expect(messages[1].role).toBe('user')
    expect(chatMessageText(messages[1])).toBe('live user prompt after compaction')
  })

  it('supports gateway session.transcript row_kind=compaction rows and produces none for uncompacted sessions', () => {
    const uncompacted = toChatMessages([
      { role: 'user', content: 'hello', timestamp: 1 },
      { role: 'assistant', content: 'hi', timestamp: 2 }
    ])
    expect(uncompacted.some(m => m.compactionBoundary)).toBe(false)

    const withRowKind = toChatMessages([
      { role: 'user', content: 'hello', timestamp: 1 },
      { role: 'system', row_kind: 'compaction', content: 'summary', row_id: 7, timestamp: 2 }
    ])
    expect(withRowKind.filter(m => m.compactionBoundary)).toHaveLength(1)
    expect(withRowKind[1]).toMatchObject({ role: 'system', compactionBoundary: true, rowId: 7 })
  })
})
