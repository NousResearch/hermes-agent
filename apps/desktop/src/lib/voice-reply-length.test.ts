import { describe, expect, it } from 'vitest'

import { capSpokenReply, LONG_REPLY_WORDS } from './voice-reply-length'

const sentence = (n: number) => `Sentence number ${n} has exactly seven words.`

describe('capSpokenReply', () => {
  it('reads a short answer whole', () => {
    const text = 'Lisbon is warmest at 24 degrees. Madrid is 12 and Rome is 22.'

    expect(capSpokenReply(text)).toEqual({ cut: false, remainingItems: 0, text })
  })

  it('cuts a long answer at the sentence that reaches the budget, and the cut never moves as text streams in', () => {
    const long = Array.from({ length: 20 }, (_, i) => sentence(i + 1)).join(' ')
    const capped = capSpokenReply(long)

    expect(capped.cut).toBe(true)
    expect(capped.text.endsWith('.')).toBe(true)
    expect(capped.text.split(/\s+/).length).toBeGreaterThanOrEqual(LONG_REPLY_WORDS)
    expect(capped.text.split(/\s+/).length).toBeLessThan(LONG_REPLY_WORDS + 7)
    expect(capSpokenReply(`${long} ${sentence(21)}`).text).toBe(capped.text)
  })

  it('speaks a list as its intro and first item, counting the items left for the chat', () => {
    const list = [
      'I compared the five tents you asked about, and the cheapest one that sleeps two is clear.',
      '1. REI Half Dome at 229 dollars, the best value overall.',
      '2. Big Agnes Copper Spur at 449 dollars.',
      '3. Nemo Dagger at 399 dollars.',
      '4. MSR Hubba Hubba at 479 dollars.'
    ].join('\n')
    const capped = capSpokenReply(list)

    expect(capped).toEqual({
      cut: true,
      remainingItems: 3,
      text: `${list.split('\n')[0]}\n${list.split('\n')[1]}`
    })
  })
})
