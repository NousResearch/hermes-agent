import { describe, expect, it } from 'vitest'

import { citationFromMarkdownHref } from './citation-sources'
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
  it('turns a listed marker into a link carrying its listed title, host and quote', () => {
    const [href, ...rest] = citationHrefs(preprocessMarkdown(REPORT))

    expect(rest).toEqual([])
    expect(citationFromMarkdownHref(href)).toEqual({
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
    expect(output).toMatch(/water\.\[\\\[1\\\]\]\(#cite\/1\/[^)]+\)\[2\] Unlisted claim\./)
    expect(output).not.toContain('[9]')
    expect(output).toContain('`items[1]`')
    expect(output).toContain('$\\sqrt[2]{4}$')
    expect(output).toContain('code sample.[1]')
    expect(citationHrefs(output).join(' ')).not.toContain('secret')
  })

  it('refuses a forged href whose address is not plain http(s)', () => {
    const forged = `#cite/1/${encodeURIComponent(JSON.stringify({ u: 'javascript:alert(1)' }))}`

    expect(citationFromMarkdownHref(forged)).toBeNull()
    expect(citationFromMarkdownHref('#cite/x/%7B%7D')).toBeNull()
  })
})
