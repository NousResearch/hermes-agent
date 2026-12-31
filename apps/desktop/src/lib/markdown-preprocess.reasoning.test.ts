import { describe, expect, it } from 'vitest'

import { preprocessMarkdown } from './markdown-preprocess'

// preprocessMarkdown runs on the accumulated text every streaming flush, so the
// reasoning strip has to behave on a text whose close tag has not arrived yet.
describe('reasoning blocks in streamed markdown', () => {
  it('keeps a literal reasoning opener in a listing and the prose after it', () => {
    const text = '```text\n<think>\n```\n\nVisible prose.'
    expect(preprocessMarkdown(text)).toBe(text)
  })

  it('strips real reasoning but not a literal tag pair in the answer listing', () => {
    const listing = '```text\n<think>x</think>\n```'
    expect(preprocessMarkdown(`<think>private</think>\n${listing}`)).toBe(listing)
  })

  it('keeps the fenced answer when a fence inside reasoning never closed', () => {
    const answer = 'Answer:\n\n```py\ny=2\n```\n\nDone.'
    expect(preprocessMarkdown(`<think>\n\`\`\`py\nx=1\n</think>\n${answer}`)).toBe(answer)
  })

  it('keeps an indented listing that quotes a tag right after real reasoning', () => {
    const visible = preprocessMarkdown('<think>private</think>\n  ```text\n  <think>\n  ```\n\nVisible.')
    expect(visible).toMatch(/<think>[^]*Visible\.$/)
    expect(visible).not.toContain('private')
  })

  it('keeps tags quoted in inline code, and still hides reasoning after a stray backtick', () => {
    const quoted = 'A listing with `<think>` breaks.\n- one\n- two\n\nA literal `</think>` ends it.'
    expect(preprocessMarkdown(quoted)).toBe(quoted)
    expect(preprocessMarkdown('a ` b <think>private</think> answer')).not.toContain('private')
    expect(preprocessMarkdown('<think>uses `x</think>Answer `y`')).toBe('Answer `y`')
  })

  it('does not fuse the words a stripped block separated', () => {
    expect(preprocessMarkdown('no<thinking>hmm</thinking> Hermes Desktop')).toBe('no Hermes Desktop')
    expect(preprocessMarkdown('backend e o <thinking>x</thinking>useSmoothReveal')).toBe('backend e o useSmoothReveal')
    expect(preprocessMarkdown('<thought>x</thought>\n\nResposta final.')).toBe('Resposta final.')
    expect(preprocessMarkdown('no<thinking>a</thinking><think>b</think>Hermes')).toBe('no Hermes')
  })

  it('hides an unterminated block at a block boundary but keeps a mid-sentence mention', () => {
    expect(preprocessMarkdown('<thinking>let me think about the render pipeline')).toBe('')
    expect(preprocessMarkdown('Resposta final.\n<reasoning_scratchpad>checking')).toBe('Resposta final.\n')
    expect(preprocessMarkdown('Answer.\n<thin')).toBe('Answer.\n')
    expect(preprocessMarkdown('Answer.\n<div')).toBe('Answer.\n<div')

    const quoted = 'O texto acima explica o formato do bloco <thinking> sem nunca fechá-lo'
    // The mid-sentence mention is escaped to entities by the #53953 unknown-tag
    // pass — the renderer would otherwise read it as an unclosed tag — so the
    // round-trip differs from the source by exactly that escape, and the
    // escaped form paints identically as literal text.
    expect(preprocessMarkdown(quoted)).toBe(
      'O texto acima explica o formato do bloco &lt;thinking&gt; sem nunca fechá-lo'
    )
  })
})
