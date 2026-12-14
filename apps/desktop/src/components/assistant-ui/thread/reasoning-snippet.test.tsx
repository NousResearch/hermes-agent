import { expect, it } from 'vitest'

import { reasoningSnippet } from './message-parts'

const words = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => `word${from + i}`).join(' ')

// A model that reasons in one long paragraph streams no newline for seconds. The collapsed
// "Thinking" line must follow the newest tokens, or it reads as frozen while they arrive.
it('while live, a long single line shows its newest words and moves as tokens append', () => {
  const early = reasoningSnippet(words(0, 60), true)
  const later = reasoningSnippet(words(0, 90), true)

  expect(early.endsWith('word59')).toBe(true)
  expect(later.endsWith('word89')).toBe(true)
  expect(later).not.toBe(early)
  expect(later.startsWith('…')).toBe(true)
  // Cut at a word boundary, never mid-word, and still capped.
  expect(later.slice(1).startsWith('word')).toBe(true)
  expect(later.length).toBeLessThanOrEqual(161)

  // Settled, the block still summarises itself by its opening words.
  expect(reasoningSnippet(words(0, 90), false).startsWith('word0 word1')).toBe(true)
})

// A plain UTF-16 slice can cut a surrogate pair in half and leave a lone half as the first or
// last character of the snippet.
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const wellFormed = (text: string) => !LONE_SURROGATE.test(text)

it('never splits an emoji or astral character at either cut', () => {
  const live = reasoningSnippet(`**Intro 🚀${'界'.repeat(159)}**`, true)
  const astral = '𝔘'.repeat(100)

  expect(wellFormed(live)).toBe(true)
  expect(wellFormed(reasoningSnippet(astral, true))).toBe(true)
  expect(wellFormed(reasoningSnippet(astral, false))).toBe(true)
  expect(wellFormed(reasoningSnippet(`x${astral}`, false))).toBe(true)
})
