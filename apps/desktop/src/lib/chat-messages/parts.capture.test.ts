// Regression for #84361: the bare-word capture branch absorbed trailing
// sentence punctuation (`open MEDIA:/tmp/a.pdf.` captured `/tmp/a.pdf.`) and
// accepted degenerate captures (a lone quote, `...`, a bare word with neither
// a path separator nor a file extension), rendering dead file links.
import { describe, expect, it } from 'vitest'

import { mediaTagValues, renderMediaTags } from './parts'

const card = (path: string) => `[File: ${path.split(/[/\\]/).pop()}](#media:${encodeURIComponent(path)})`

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

  it('keeps two same-line MEDIA tags as two deliverables (#181059)', () => {
    expect(mediaTagValues('MEDIA:/tmp/a.pdf MEDIA:/tmp/out.png')).toEqual(['/tmp/a.pdf', '/tmp/out.png'])
    expect(renderMediaTags('MEDIA:/tmp/a.pdf MEDIA:/tmp/out.png')).toBe(
      `${card('/tmp/a.pdf')} ${card('/tmp/out.png').replace('[File:', '[Image:')}`
    )
    // Unknown first extension: the spaced-path branch must not reach
    // through the second marker to a known extension either.
    expect(mediaTagValues('MEDIA:/tmp/run.py MEDIA:/tmp/out.png')).toEqual(['/tmp/run.py', '/tmp/out.png'])
    expect(renderMediaTags('MEDIA:/tmp/run.py MEDIA:/tmp/out.png')).toContain('#media:%2Ftmp%2Frun.py')
    // Spaced filenames still work when no second marker follows.
    expect(mediaTagValues('MEDIA:/tmp/My Report.pdf')).toEqual(['/tmp/My Report.pdf'])
    expect(renderMediaTags('MEDIA:/tmp/My Report.pdf')).toBe(card('/tmp/My Report.pdf'))
  })

  it('keeps a quoted capture intact when the filename ends in punctuation (#181060)', () => {
    expect(mediaTagValues("MEDIA:'/tmp/stop!'")).toEqual(["'/tmp/stop!'"])
    expect(mediaTagValues('MEDIA:"/tmp/report.pdf!"')).toEqual(['"/tmp/report.pdf!"'])
    expect(renderMediaTags("MEDIA:'/tmp/stop!'")).toBe(card('/tmp/stop!'))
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
})
