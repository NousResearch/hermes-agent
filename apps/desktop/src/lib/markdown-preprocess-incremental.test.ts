import { beforeEach, describe, expect, it } from 'vitest'

import { clearPreprocessIncrementalCache, preprocessMarkdown, preprocessMarkdownIncremental } from './markdown-preprocess'

describe('preprocessMarkdownIncremental', () => {
  beforeEach(() => {
    clearPreprocessIncrementalCache()
  })

  it('matches preprocessMarkdown byte-for-byte across streaming flushes', () => {
    const paragraphs = Array.from(
      { length: 24 },
      (_, i) => `Paragraph ${i + 1}: Hermes costs $5 and $10 per run, with inline \`$x\` and details.\n\n`
    )
    const full = paragraphs.join('')

    let acc = ''
    for (const chunk of paragraphs) {
      acc += chunk
      expect(preprocessMarkdownIncremental(acc)).toBe(preprocessMarkdown(acc))
    }

    expect(preprocessMarkdownIncremental(full)).toBe(preprocessMarkdown(full))
  })

  it('falls back safely when a Sources section appears in the tail', () => {
    const base = `${'A settled paragraph with reference [1] and cost $2.\n\n'.repeat(30)}`
    expect(preprocessMarkdownIncremental(base)).toBe(preprocessMarkdown(base))

    const withSources = `${base}Sources\n[1] https://example.com\n`
    expect(preprocessMarkdownIncremental(withSources)).toBe(preprocessMarkdown(withSources))
  })

  it('falls back safely for reasoning blocks and unclosed code fences', () => {
    const withThink = `<think>\ninternal reasoning\n</think>\n\n${'Body line with $5.\n\n'.repeat(30)}`
    expect(preprocessMarkdownIncremental(withThink)).toBe(preprocessMarkdown(withThink))

    const withOpenFence = `${'Prose paragraph.\n\n'.repeat(25)}\`\`\`ts\nconst price = "$5";\n`
    expect(preprocessMarkdownIncremental(withOpenFence)).toBe(preprocessMarkdown(withOpenFence))
  })
})
