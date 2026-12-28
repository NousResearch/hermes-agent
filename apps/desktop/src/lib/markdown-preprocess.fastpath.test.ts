import { describe, expect, it, vi } from 'vitest'

import { preprocessMarkdown } from '@/lib/markdown-preprocess'

describe('preprocessMarkdown fast paths and settled prose cache', () => {
  it('returns plain prose unchanged without mangling punctuation', () => {
    const plain = 'Hello world. Line two — with dashes, colons: and commas, 100% safe.'
    expect(preprocessMarkdown(plain)).toBe(plain)
  })

  it('still triggers every gated rewrite when its marker is present', () => {
    expect(preprocessMarkdown('<thinking>hidden</thinking>Visible')).toBe('Visible')
    expect(preprocessMarkdown('See [Preview: chart](#preview/chart)')).toBe('See ')
    expect(preprocessMarkdown('Inline ``  `` noise')).toBe('Inline  noise')
    expect(preprocessMarkdown('Math \\(x + 1\\) and $5 and 价格$10')).toContain('$x + 1$')
    expect(preprocessMarkdown('Math \\(x + 1\\) and $5 and 价格$10')).toContain('\\$5')
    expect(preprocessMarkdown('Tag [/inline]y^2[/inline]')).toBe('Tag $y^2$')
    expect(preprocessMarkdown('Range 1~10')).toBe('Range 1\\~10')
    expect(preprocessMarkdown('Unknown <custom_tag>x</custom_tag>')).toBe(
      'Unknown &lt;custom_tag&gt;x&lt;/custom_tag&gt;'
    )
    expect(preprocessMarkdown('Visit https://example.com/a')).toBe('Visit <https://example.com/a>')
    expect(preprocessMarkdown('Drop \uE200citeturn0search0\uE201 and citeturn0search1!')).toBe('Drop  and !')
    expect(preprocessMarkdown('Before\n```\n\n```\nAfter')).toBe('Before\nAfter')
    expect(preprocessMarkdown('~~~ts\nconst x = 1\n~~~')).toBe('~~~ts\nconst x = 1\n~~~')
  })

  it('does not reuse cached settled prose without citations once a Sources section lands', () => {
    const prefix = 'Claim one[1].\n\n```ts\nconst a = 1\n```\n\nClaim two[1].\n\n```ts\nconst b = 2\n```\n\n'

    // Before the Sources section arrives, orphan [1] markers are stripped and
    // settled prose segments between fences populate the cache.
    const beforeSources = preprocessMarkdown(`${prefix}Tail prose.`)
    expect(beforeSources).not.toContain('[1]')

    // Once Sources lands, the exact same settled prose segments must keep [1],
    // now as the citation link to the listed source.
    const withSources = preprocessMarkdown(`${prefix}## Sources\n\n[1] https://example.com/ref`)
    expect(withSources).toContain('Claim one[\\[1\\]](#cite/1).')
    expect(withSources).toContain('Claim two[\\[1\\]](#cite/1).')
  })

  it('does not reuse cached settled prose across a change in escaped-bracket encoding', () => {
    const prefix = 'Use \\[x here.\n\n```ts\nconst a = 1\n```\n\n'

    // Escaped `[` outside code becomes `&#x5B;` while the reply holds none.
    expect(preprocessMarkdown(`${prefix}Tail.`)).toContain('Use &#x5B;x here.')

    // A reply that already holds the reference keeps every escape as written.
    const withReference = preprocessMarkdown(`${prefix}Tail &#x5B;.`)
    expect(withReference).toContain('Use \\[x here.')
    expect(withReference).not.toContain('Use &#x5B;x')
  })

  it('reuses cached settled prose between fences instead of re-running prose rewrites on tail growth', () => {
    const settled = 'Settled paragraph about 1~2 and https://example.com and `inline`.'
    const prefix = `${settled}\n\n\`\`\`ts\nconst a = 1\n\`\`\`\n\n`

    preprocessMarkdown(`${prefix}tail0`)

    const replaceSpy = vi.spyOn(String.prototype, 'replace')
    try {
      preprocessMarkdown(`${prefix}tail0 more`)
      // Only the growing plain tail (not the settled segment containing `https://`)
      // should trigger prose rewrites; with the cache hit, `autoLinkRawUrls` never
      // runs again for the settled segment.
      const rewroteSettled = replaceSpy.mock.results.some(
        result =>
          result.type === 'return' && typeof result.value === 'string' && result.value.includes('<https://example.com>')
      )
      expect(rewroteSettled).toBe(false)
    } finally {
      replaceSpy.mockRestore()
    }
  })
})
