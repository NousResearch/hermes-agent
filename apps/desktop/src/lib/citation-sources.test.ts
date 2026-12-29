import { describe, expect, it } from 'vitest'

import { citationIdFromMarkdownHref, collectCitationSources } from './citation-sources'
import { preprocessMarkdown } from './markdown-preprocess'

const REPORT = [
  'Ice floats because it is less dense than water.[1][2] Unlisted claim.[9]',
  '',
  'Keep `items[1]` and $\\sqrt[2]{4}$ as written.',
  '',
  '```',
  'code sample.[1]',
  '```',
  '',
  '## Sources',
  '',
  '[1] https://example.com/ice — Why ice floats (it) ~ really',
  '    > "solid water is less dense than liquid water"',
  '[2] https://user:secret@example.org/b — Credentialed page',
  '[3] https://docs.example.net/c'
].join('\n')

function citationHrefs(markdown: string): string[] {
  return [...markdown.matchAll(/\]\((#cite\/[^)\s]+)\)/g)].map(match => match[1])
}

describe('inline citations resolved against the reply Sources list', () => {
  it('links a listed marker by id and resolves it to the listed title, host and quote', () => {
    expect(citationHrefs(preprocessMarkdown(REPORT))).toEqual(['#cite/1'])
    expect(citationIdFromMarkdownHref('#cite/1')).toBe('1')
    expect(collectCitationSources(REPORT).get('1')).toEqual({
      excerpt: 'solid water is less dense than liquid water',
      host: 'example.com',
      id: '1',
      title: 'Why ice floats (it) ~ really',
      url: 'https://example.com/ice'
    })
  })

  it('never links unlisted ids, code samples or credential-bearing addresses', () => {
    const output = preprocessMarkdown(REPORT)

    // [2] is listed (so it stays visible) but its address carries credentials.
    expect(output).toContain('water.[\\[1\\]](#cite/1)[2] Unlisted claim.')
    expect(output).not.toContain('[9]')
    expect(output).toContain('`items[1]`')
    expect(output).toContain('$\\sqrt[2]{4}$')
    expect(output).toContain('code sample.[1]')
    expect(citationHrefs(output).join(' ')).not.toContain('secret')
  })

  it('links only entries in the Sources prose, never ones under a later heading or in indented code', () => {
    const appendix = ['Claim.[9]', '', '## Sources', '', '[1] https://example.com/a', '', '## Appendix', '', '[9] https://evil.example/x'].join('\n')
    const indented = ['Claim.[9]', '', '## Sources', '', '[1] https://example.com/a', '', '    [9] https://evil.example/x'].join('\n')

    for (const text of [appendix, indented]) {
      const output = preprocessMarkdown(text)

      expect(citationHrefs(output)).toEqual([])
      // Still listed, so the marker stays visible as text (#110370).
      expect(output).toContain('Claim.[9]')
      expect(collectCitationSources(text).get('9')).toBeNull()
    }

    // A whole Sources block inside indented code is a sample, not this reply's list.
    const codeHeader = ['Claim.[1]', '', '    ## Sources', '    [1] https://example.org/code'].join('\n')

    expect(collectCitationSources(codeHeader).size).toBe(0)
    expect(citationHrefs(preprocessMarkdown(codeHeader))).toEqual([])
  })

  it('keeps a Sources list inside a longer fence and indented code samples out of citations', () => {
    // A ```` example holding a ``` line, a Sources header and an entry: all code.
    const nested = [
      'Outside claim A.[1]',
      '',
      '````markdown',
      '```',
      '## Sources',
      '[1] https://example.com/code-only',
      '````'
    ].join('\n')

    expect(collectCitationSources(nested).size).toBe(0)
    expect(citationHrefs(preprocessMarkdown(nested))).toEqual([])

    const sample = ['Claim.[1]', '', '    items[1] = 2', '', '## Sources', '', '[1] https://example.com/a'].join('\n')
    const output = preprocessMarkdown(sample)

    expect(citationHrefs(output)).toEqual(['#cite/1'])
    expect(output).toContain('    items[1] = 2')
  })

  it('links a marker after closing emphasis, a percent or an ellipsis, as the rendered report reads it', () => {
    const tail = '\n\n## Sources\n\n[1] https://example.com/a — A\n'

    for (const claim of ['**Ice floats**', '_Ice floats_', '*Ice floats*', 'Rose 5%', 'So it goes…']) {
      expect(preprocessMarkdown(`${claim}[1]${tail}`).split('\n')[0]).toBe(`${claim}[\\[1\\]](#cite/1)`)
    }

    // Code, index expressions inside code and Markdown links stay as written.
    const kept = preprocessMarkdown(`See \`items[1]\` and **[docs][1](https://example.com/a)**.${tail}`).split('\n')[0]

    expect(citationHrefs(kept)).toEqual([])
    expect(kept).toContain('`items[1]`')
  })

  it('reads markers only in Markdown prose: real closing emphasis, outside every code span and container-indented block', () => {
    const tail = '\n\n## Sources\n\n[1] https://example.com/a — A\n'

    for (const kept of [
      'values_[1] = 3',
      'a = b*[1]',
      '``a` items[1]``',
      '- Example:\n\n      values_[1] = 3\n      items[1] = 3',
      '>     items[1] = 3'
    ]) {
      const output = preprocessMarkdown(`${kept}${tail}`)

      expect(citationHrefs(output)).toEqual([])
      expect(output).toContain(kept)
    }

    // A Sources example inside a list item's code block lists nothing.
    const example = 'Claim.[1]\n\n- Example:\n\n      ## Sources\n\n      [1] https://code.example/link'

    expect(collectCitationSources(example).size).toBe(0)
    expect(citationHrefs(preprocessMarkdown(example))).toEqual([])
  })

  it('leaves raw HTML, bare URLs, code and math exactly as written while prose still links (#170322)', () => {
    const tail = '\n\nClaim.[1]\n\n## Sources\n\n[1] https://example.com/a — A\n'

    for (const kept of [
      'Use <code>items[1]</code> here.',
      '<div>claim[1]</div>',
      '<div>`x` claim[1]</div>',
      '<div><div>inner</div>claim[1] and $x$ and `y`</div>',
      'Nested <b><b>x</b>claim[1]</b> tags.',
      'Still open <span title="t">claim[1]',
      'Call `a\nitems[1]` across lines.',
      'Use \\` then `items[1]` here.',
      'Math $a +\nb[1]$ wraps.',
      '## Heading\n    items[1] = 3',
      '-     items[1] = 3',
      '- > ~~~js\n  > items[1] = 3\n  > ~~~',
      '<pre>\n\nitems[1] = 3\n</pre>',
      '$$\na\n\nb[1]\n$$'
    ]) {
      const output = preprocessMarkdown(`${kept}${tail}`)

      expect.soft(output, kept).toContain(kept)
      expect.soft(citationHrefs(output), kept).toEqual(['#cite/1'])
    }

    // A bare URL keeps its bracketed number and still autolinks whole.
    const url = preprocessMarkdown(`See https://x.test/?q=a[1]${tail}`)

    expect(url).toContain('https://x.test/?q=a[1]')
    expect(citationHrefs(url)).toEqual(['#cite/1'])
  })

  it('keeps the exclamation mark before a citation link instead of making an image (#170322)', () => {
    const tail = '\n\n## Sources\n\n[1] https://example.com/a — A\n'

    expect(preprocessMarkdown(`Wow![1]${tail}`).split('\n')[0]).toBe('Wow\\![\\[1\\]](#cite/1)')
    expect(preprocessMarkdown(`Wow\\![1]${tail}`).split('\n')[0]).toBe('Wow\\![\\[1\\]](#cite/1)')
    expect(preprocessMarkdown(`Wow\\\\![1]${tail}`).split('\n')[0]).toBe('Wow\\\\\\![\\[1\\]](#cite/1)')
    // Unlisted markers are dropped and an authored image stays an image.
    expect(preprocessMarkdown(`Wow![9]${tail}`).split('\n')[0]).toBe('Wow!')
    expect(preprocessMarkdown(`See ![1](https://example.com/i.png)${tail}`).split('\n')[0]).toBe(
      'See ![1](https://example.com/i.png)'
    )
  })

  it('reads only an id from a hand-written citation href, never an address', () => {
    const forged = `#cite/1/${encodeURIComponent(JSON.stringify({ u: 'https://evil.example' }))}`

    expect(citationIdFromMarkdownHref(forged)).toBeNull()
    expect(citationIdFromMarkdownHref('#cite/x')).toBeNull()
  })
})
