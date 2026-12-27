import { expect, it, vi } from 'vitest'

import { createReasoningReader, reasoningSnippet } from './message-parts'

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

// A family emoji is one grapheme of several code points; a cut through it at either end must drop
// the whole cluster, not leave a fragment.
it('drops a multi-code-point grapheme whole at the cut', () => {
  const family = '👨‍👩‍👧‍👦'
  const live = reasoningSnippet(`${family}${'x'.repeat(159)}`, true)
  const settled = reasoningSnippet(`${'x'.repeat(155)}${family}tail`, false)

  expect(live.includes('\u200d')).toBe(false)
  expect(settled).toBe(`${'x'.repeat(155)}…`)
})

// The snippet runs on every streamed token. Segmenting the whole line each time grew the work with
// the thought; only a window near the cut may be segmented.
it('segments only a small window of a long line', () => {
  const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment')
  const long = words(0, 20_000)

  reasoningSnippet(long, true)
  reasoningSnippet(long, false)

  expect(segment).toHaveBeenCalled()
  expect(Math.max(...segment.mock.calls.map(([input]) => String(input).length))).toBeLessThanOrEqual(200)
  segment.mockRestore()
})

// Every mounted group's selectors run on every thread store update. In a long chat scrolled back to
// its start that is hundreds of groups, so an update that changed none of their text must not clean
// and clip it again.
it('summarises a group again only when its text changes', () => {
  const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment')
  const read = createReasoningReader()
  const group = (text: string) => [{ type: 'tool-call' }, { text, type: 'reasoning' }]

  const first = read(group(words(0, 90)), 0, 1).snippet(false)
  const made = segment.mock.calls.length
  expect(made).toBeGreaterThan(0)

  // The runtime hands out new part objects for unchanged text.
  for (let update = 0; update < 50; update++) {
    expect(read(group(words(0, 90)), 0, 1).snippet(false)).toBe(first)
  }

  expect(segment.mock.calls.length).toBe(made)

  expect(
    read(group(words(0, 90)), 0, 1)
      .snippet(true)
      .endsWith('word89')
  ).toBe(true)
  expect(
    read(group(words(0, 120)), 0, 1)
      .snippet(true)
      .endsWith('word119')
  ).toBe(true)
  expect(read(group('<think></think>'), 0, 1).readable).toBe(false)
  expect(read(group(words(5, 90)), 0, 0).readable).toBe(false)
  segment.mockRestore()
})
