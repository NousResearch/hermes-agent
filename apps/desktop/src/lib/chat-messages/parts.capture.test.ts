// Regression for #84361: the bare-word capture branch absorbed trailing
// sentence punctuation (`open MEDIA:/tmp/a.pdf.` captured `/tmp/a.pdf.`) and
// accepted degenerate captures (a lone quote, `...`, a bare word with neither
// a path separator nor a file extension), rendering dead file links.
import { describe, expect, it } from 'vitest'

import { mediaMarkdownHref, mediaPathFromMarkdownHref } from '@/lib/media'

import { mediaTagValues, renderMediaTags } from './parts'

const card = (path: string) => `[File: ${path.split(/[/\\]/).pop()}](${mediaMarkdownHref(path)})`

describe('MEDIA tag capture validity', () => {
  it('does not absorb trailing sentence punctuation from a bare capture', () => {
    expect(renderMediaTags('open MEDIA:/tmp/a.pdf.')).toBe(`open ${card('/tmp/a.pdf')}.`)
    expect(renderMediaTags('MEDIA:/tmp/report.pdf!')).toBe(`${card('/tmp/report.pdf')}!`)
    expect(mediaTagValues('open MEDIA:/tmp/a.pdf.')).toEqual(['/tmp/a.pdf'])
  })

  it('keeps punctuation that is INSIDE a quoted capture', () => {
    // mediaTagValues returns raw values quotes-intact; renderMediaTags strips.
    expect(mediaTagValues("MEDIA:'/tmp/stop!.md'")).toEqual(["'/tmp/stop!.md'"])
    expect(renderMediaTags("MEDIA:'/tmp/stop!.md'")).toBe(card('/tmp/stop!.md'))
    expect(renderMediaTags('MEDIA:"/tmp/a b.md." x')).toBe(`${card('/tmp/a b.md.')} x`)
  })

  it('leaves degenerate captures as plain text instead of a dead link', () => {
    // A lone apostrophe, ellipsis, or bare word: neither a path separator nor
    // a file extension — not a deliverable the app can open.
    expect(mediaTagValues('MEDIA:...')).toEqual([])
    expect(mediaTagValues("MEDIA:'")).toEqual([])
    expect(mediaTagValues('MEDIA:download')).toEqual([])
    expect(renderMediaTags('MEDIA:...')).toBe('MEDIA:...')
    expect(renderMediaTags('MEDIA:download')).toBe('MEDIA:download')
  })

  it('still links relative paths with a file extension', () => {
    expect(mediaTagValues('MEDIA:report.md prose')).toEqual(['report.md'])
    expect(renderMediaTags('MEDIA:report.md prose')).toBe(`${card('report.md')} prose`)
  })

  it('does not treat a bare quoted or backticked MEDIA: token as opening a quoted path', () => {
    const backtickProse =
      'Send a `text_to_speech` clip (`MEDIA:` to chat) before your morning/evening walk, or during `study` blocks.'
    const backtickSpaced = 'Use `MEDIA: ` to send a/b before `other`.'
    const inlineTail = 'Run `echo MEDIA:` to deliver a/b during `other`.'
    const doubleQuoted = 'Use "MEDIA:" to send files before your morning/evening walk or during "other" blocks.'
    const doubleQuotedPhrase = 'Say "use MEDIA:" to send a/b or "other".'
    const singleQuoted = "Use 'MEDIA:' to send files before your morning/evening walk or during 'other' blocks."
    const singleQuotedPhrase = "Say 'use MEDIA:' to send a/b or 'other'."

    for (const sample of [
      backtickProse,
      backtickSpaced,
      inlineTail,
      doubleQuoted,
      doubleQuotedPhrase,
      singleQuoted,
      singleQuotedPhrase
    ]) {
      expect(renderMediaTags(sample)).toBe(sample)
      expect(mediaTagValues(sample)).toEqual([])
    }
  })

  it('leaves MEDIA: mentions inside fenced code blocks and non-directive inline code untouched', () => {
    const fenced = 'Example:\n```text\nMEDIA:/tmp/example.png\n```\nDone.'
    const tildeFenced = '~~~\nMEDIA:/tmp/example.pdf\n~~~'
    const inlineCmd = 'Run `echo MEDIA:/tmp/example.png` to inspect it.'
    const doubleTicks = 'Write ``use `MEDIA:` here`` for a/b and `other`.'

    for (const sample of [fenced, tildeFenced, inlineCmd, doubleTicks]) {
      expect(renderMediaTags(sample)).toBe(sample)
      expect(mediaTagValues(sample)).toEqual([])
    }
  })

  it('still renders backtick-quoted paths and outer-quoted whole MEDIA: directives', () => {
    expect(renderMediaTags('Here: MEDIA:`/tmp/a b.md` done')).toBe(`Here: ${card('/tmp/a b.md')} done`)
    expect(renderMediaTags('Here: MEDIA: `/tmp/a b.md` done')).toBe(`Here: ${card('/tmp/a b.md')} done`)
    expect(mediaTagValues('Here: MEDIA:`/tmp/a b.md` done')).toEqual(['`/tmp/a b.md`'])
    expect(renderMediaTags('"MEDIA:/tmp/a b.md" done')).toBe(`${card('/tmp/a b.md')} done`)
    expect(renderMediaTags("'MEDIA:/tmp/a.md' done")).toBe(`${card('/tmp/a.md')} done`)
    expect(renderMediaTags("Here's MEDIA:'/tmp/a b.md' done")).toBe(`Here's ${card('/tmp/a b.md')} done`)
    expect(renderMediaTags('  `MEDIA:/tmp/a.png`  \nnext')).toBe('[Image: a.png](#media:%2Ftmp%2Fa.png)\nnext')
    expect(renderMediaTags('Say "use MEDIA:" to send MEDIA:/tmp/real.png or "other".')).toBe(
      'Say "use MEDIA:" to send [Image: real.png](#media:%2Ftmp%2Freal.png) or "other".'
    )
    expect(mediaTagValues('Say "use MEDIA:" to send MEDIA:/tmp/real.png or "other".')).toEqual(['/tmp/real.png'])
  })

  it('escapes parentheses and tildes in #media: markdown hrefs so paths round-trip cleanly', () => {
    const withParens = '/tmp/Screenshot (1).pdf'
    const withUnbalancedParen = '/tmp/report)final.pdf'
    const withTilde = '~/docs/report.pdf'

    expect(mediaMarkdownHref(withParens)).toBe('#media:%2Ftmp%2FScreenshot%20%281%29.pdf')
    expect(mediaMarkdownHref(withUnbalancedParen)).toBe('#media:%2Ftmp%2Freport%29final.pdf')
    expect(mediaMarkdownHref(withTilde)).toBe('#media:%7E%2Fdocs%2Freport.pdf')

    expect(mediaPathFromMarkdownHref(mediaMarkdownHref(withParens))).toBe(withParens)
    expect(mediaPathFromMarkdownHref(mediaMarkdownHref(withUnbalancedParen))).toBe(withUnbalancedParen)
    expect(mediaPathFromMarkdownHref(mediaMarkdownHref(withTilde))).toBe(withTilde)
  })
})
