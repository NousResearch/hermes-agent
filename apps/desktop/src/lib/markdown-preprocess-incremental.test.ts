import { beforeEach, describe, expect, it } from 'vitest'

import { clearPreprocessIncrementalCache, preprocessMarkdown, preprocessMarkdownFull } from './markdown-preprocess'

describe('preprocessMarkdown incremental caching', () => {
  beforeEach(() => {
    clearPreprocessIncrementalCache()
  })

  it('matches preprocessMarkdownFull byte-for-byte across streaming flushes', () => {
    const paragraphs = Array.from(
      { length: 24 },
      (_, i) => `Paragraph ${i + 1}: Hermes costs $5 and $10 per run, with inline \`$x\` and details.\n\n`
    )
    const full = paragraphs.join('')

    let acc = ''

    for (const chunk of paragraphs) {
      acc += chunk
      expect(preprocessMarkdown(acc)).toBe(preprocessMarkdownFull(acc))
    }

    expect(preprocessMarkdown(full)).toBe(preprocessMarkdownFull(full))
  })

  it('preserves citations when a Sources section arrives in the tail', () => {
    const base = 'A settled paragraph with reference [1] and cost $2.\n\n'.repeat(30)
    expect(preprocessMarkdown(base)).toBe(preprocessMarkdownFull(base))

    const withSources = `${base}Sources\n[1] https://example.com\n`
    expect(preprocessMarkdown(withSources)).toBe(preprocessMarkdownFull(withSources))
  })

  it('preserves citations when a Sources header is in the first flush and entries arrive later', () => {
    const lead = Array.from(
      { length: 22 },
      (_, i) => `Paragraph ${i + 1} cites[1] and costs $5.\n\n`
    ).join('')
    const headerOnly = `${lead}Sources\n\n`
    const full = `${headerOnly}[1] https://example.com\n`

    expect(preprocessMarkdown(headerOnly)).toBe(preprocessMarkdownFull(headerOnly))
    expect(preprocessMarkdown(full)).toBe(preprocessMarkdownFull(full))
    expect(preprocessMarkdown(full)).toContain('Paragraph 18 cites[1] and costs \\$5.')
  })

  it('falls back safely for reasoning blocks and unclosed code fences', () => {
    const withThink = `<think>\ninternal reasoning\n</think>\n\n${'Body line with $5.\n\n'.repeat(30)}`
    expect(preprocessMarkdown(withThink)).toBe(preprocessMarkdownFull(withThink))

    const withOpenFence = `${'Prose paragraph.\n\n'.repeat(25)}\`\`\`ts\nconst price = "$5";\n`
    expect(preprocessMarkdown(withOpenFence)).toBe(preprocessMarkdownFull(withOpenFence))
  })
})
