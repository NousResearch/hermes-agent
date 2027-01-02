import { describe, expect, it } from 'vitest'

import { continuousSentenceChunker } from './chunk'

const sentence = (n: number) => `This is sentence number ${n} of a long reply that keeps on going for a while.`
const burst = Array.from({ length: 8 }, (_, i) => sentence(i + 1)).join(' ')

describe('continuousSentenceChunker burst start', () => {
  it('cuts a later burst at its first sentence when the listener is waiting', () => {
    const [first] = continuousSentenceChunker(burst, 5, 0, { final: true, burst: true })

    // The first sentence boundary at or past firstTargetChars (90): two 78-char sentences here.
    expect(first.text.trim()).toBe(`${sentence(1)} ${sentence(2)}`)
  })

  it('keeps the full target for a warmed continuation', () => {
    const [first] = continuousSentenceChunker(burst, 5, 0, { final: true })

    expect(first.text.length).toBeGreaterThan(sentence(1).length * 2)
  })
})
