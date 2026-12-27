import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { HISTORY_GAP_NOTE } from '@/lib/voice-live'

import { chatLiveHistory } from './use-voice-live-prewarm'

describe('chatLiveHistory', () => {
  it('skips a turn too long for the rest of the budget and still seeds the older turns', () => {
    const long = 'Long status report. '.repeat(100)

    const history = chatLiveHistory(
      toChatMessages([
        { content: 'File a bug report about the mic cutoff.', role: 'user', timestamp: 1 },
        { content: 'Filed GitHub issue #155316.', role: 'assistant', timestamp: 2 },
        { content: long, role: 'assistant', timestamp: 3 },
        ...Array.from({ length: 5 }, (_, index) => ({
          content: `${index} ${'x'.repeat(1_100)}`,
          role: (index % 2 === 0 ? 'user' : 'assistant') as 'assistant' | 'user',
          timestamp: 4 + index
        }))
      ])
    )

    const texts = history.map(m => m.content[0]?.text)

    // Oldest first, the long reply left out, and the turn before it marks the gap.
    expect(texts.map(t => t?.slice(0, 12))).toEqual([
      'File a bug r',
      `Filed GitHub`,
      '0 xxxxxxxxxx',
      '1 xxxxxxxxxx',
      '2 xxxxxxxxxx',
      '3 xxxxxxxxxx',
      '4 xxxxxxxxxx'
    ])
    expect(texts[1]).toBe(`Filed GitHub issue #155316. ${HISTORY_GAP_NOTE}`)
    expect(texts.join('').length).toBeLessThanOrEqual(6_000)
  })
})
