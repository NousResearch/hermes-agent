import { describe, expect, it } from 'vitest'

import { toChatMessages } from './hydration'

// The stored reply's private receipt (`display_metadata.recall_sources`) becomes the footer's labels and
// counts; its opaque refs never reach the renderer's message, and only an assistant reply carries one.
describe('toChatMessages with a recall receipt', () => {
  it('keeps labels and counts for the footer, never the refs', () => {
    const receipt = {
      recall_sources: {
        items: [
          { provider: 'notes', source: 'Trip notes', recorded_at: '2026-11-02', ref: 'n1' },
          { provider: 'notes', source: 'Diet', recorded_at: null, ref: 'n2' }
        ],
        opaque: [{ provider: 'legacy', count: 2 }]
      }
    }

    const messages = [
      { role: 'user', content: 'Plan dinner', timestamp: 100, id: 1, display_metadata: receipt },
      { role: 'assistant', content: 'Here is a plan', timestamp: 101, id: 2, display_metadata: JSON.stringify(receipt) }
    ]

    const [user, reply] = toChatMessages(messages as never)

    expect(user.recallSources).toBeUndefined()
    expect(reply.recallSources).toEqual({
      items: [
        { provider: 'notes', source: 'Trip notes', recordedAt: '2026-11-02' },
        { provider: 'notes', source: 'Diet', recordedAt: null }
      ],
      opaque: [{ provider: 'legacy', count: 2 }]
    })
    expect(JSON.stringify(reply)).not.toContain('"ref"')
  })
})
