import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'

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

    expect(texts).toContain('Filed GitHub issue #155316.')
    expect(texts.at(-1)?.startsWith('4 ')).toBe(true)
    expect(texts.join('').length).toBeLessThanOrEqual(6_000)
  })
})
