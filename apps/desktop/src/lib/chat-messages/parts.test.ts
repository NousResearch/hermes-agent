// Regression for #96657: an unquoted MEDIA: path with interior spaces rendered
// a card for the text before the first space and left the rest as prose.
import { describe, expect, it } from 'vitest'

import { appendAssistantTextPart, chatMessageText, mediaTagValues, renderMediaTags } from './parts'

const SPACED = '/home/hermes/Morten - Nobly Kickoff - Opening and cue cards EN.docx'
const CARD = `[File: Morten - Nobly Kickoff - Opening and cue cards EN.docx](#media:${encodeURIComponent(SPACED)})`

describe('MEDIA paths inside Markdown links', () => {
  it('rewrites a wrapped MEDIA link without nesting Markdown links', () => {
    expect(renderMediaTags('[Open HTML](MEDIA:/tmp/presentation.html)')).toBe(
      '[File: presentation.html](#media:%2Ftmp%2Fpresentation.html)'
    )
  })

  it('rewrites a wrapped image directive as a single image card', () => {
    expect(renderMediaTags('![Render](MEDIA:/tmp/render.png)')).toBe(
      '[Image: render.png](#media:%2Ftmp%2Frender.png)'
    )
  })

  it.each([
    ['/tmp/scene.blend', 'scene.blend'],
    ['/tmp/Q3 report (final).pdf', 'Q3 report (final).pdf']
  ])('reads the whole path of a wrapped %s once, for the card and for Artifacts', (path, name) => {
    const text = `Here: **[Open it](MEDIA:${path})** and more`

    expect(renderMediaTags(text)).toBe(`Here: **[File: ${name}](#media:${encodeURIComponent(path)})** and more`)
    expect(mediaTagValues(text)).toEqual([`\`${path}\``])
  })
})

describe('renderMediaTags with interior spaces', () => {
  it('keeps the whole spaced path in one card on every surface that reads MEDIA tags', () => {
    expect(renderMediaTags(`MEDIA:${SPACED}`)).toBe(CARD)
    expect(renderMediaTags(`Here you go: MEDIA:${SPACED} — enjoy`)).toBe(`Here you go: ${CARD} — enjoy`)
    expect(renderMediaTags('MEDIA:C:\\Users\\Morten\\My Report.docx')).toBe(
      '[File: My Report.docx](#media:C%3A%5CUsers%5CMorten%5CMy%20Report.docx)'
    )
    expect(mediaTagValues(`ready\nMEDIA:${SPACED}\nMEDIA:/tmp/a.png`)).toEqual([SPACED, '/tmp/a.png'])
  })

  it('recognizes a tag split across individual chunks after plain text and a resumed prefix', () => {
    const raw = 'first paragraph\nM'
    const first = appendAssistantTextPart([], raw)
    const resumed = structuredClone(first)

    for (const start of [first, resumed]) {
      let parts = start

      for (const chunk of ['E', 'D', 'I', 'A', ':', '/tmp/a', ' report.pdf']) {
        parts = appendAssistantTextPart(parts, chunk)
      }

      expect(parts).toEqual([
        {
          type: 'text',
          text: 'first paragraph\n[File: a report.pdf](#media:%2Ftmp%2Fa%20report.pdf)',
          mediaSource: 'first paragraph\nMEDIA:/tmp/a report.pdf'
        }
      ])
    }
  })

  it('settles on the complete path when the stream splits inside it', () => {
    const chunks = ['ready\nMEDIA:/tmp/AI', ' Brain/re', 'port.pdf', '\nall done']
    let parts = appendAssistantTextPart([], chunks[0])

    // Mid-stream the truncated prefix may render as a card; the next delta must undo it.
    for (const chunk of chunks.slice(1)) {
      parts = appendAssistantTextPart(parts, chunk)
    }

    expect(chatMessageText({ id: 'a', parts, role: 'assistant' })).toBe(
      'ready\n[File: report.pdf](#media:%2Ftmp%2FAI%20Brain%2Freport.pdf)\nall done'
    )
  })
})

describe('inline-code MEDIA paths', () => {
  const card = (path: string) => `[File: ${path.split(/[/\\]/).pop()}](#media:${encodeURIComponent(path)})`

  it('does not swallow a trailing backtick on relative or unknown-extension paths', () => {
    expect(mediaTagValues('MEDIA:report.md` prose')).toEqual(['report.md'])
    expect(mediaTagValues('MEDIA:/tmp/file.unknown` prose')).toEqual(['/tmp/file.unknown'])
    expect(mediaTagValues('`MEDIA:notes.log` prose')).toEqual(['notes.log'])
    expect(mediaTagValues('MEDIA:draft.md`，打开复制')).toEqual(['draft.md'])
    expect(renderMediaTags('MEDIA:report.md` prose')).toBe(`${card('report.md')} prose`)
    expect(renderMediaTags('MEDIA:/tmp/file.unknown`，打开')).toBe(`${card('/tmp/file.unknown')}，打开`)
    expect(renderMediaTags('MEDIA:report.md`')).toBe(card('report.md'))
    expect(renderMediaTags('`MEDIA:/tmp/file.unknown`')).toBe(card('/tmp/file.unknown'))
    expect(mediaTagValues("MEDIA:/tmp/john's.unknown x")).toEqual(["/tmp/john's.unknown"])
    expect(renderMediaTags('MEDIA:"/tmp/a b.md" x')).toBe(`${card('/tmp/a b.md')} x`)
    expect(mediaTagValues('MEDIA:/tmp/file.unknown" prose')).toEqual(['/tmp/file.unknown'])
  })

  it('keeps absolute markdown backtick wraps and leaves the anchored branch intact', () => {
    expect(mediaTagValues('MEDIA:/Users/a/report.md` followed by prose')).toEqual(['/Users/a/report.md'])
    expect(mediaTagValues('MEDIA:/Users/a/draft.md`，打开复制')).toEqual(['/Users/a/draft.md'])
    expect(mediaTagValues('`MEDIA:/Users/a/report.md` prose')).toEqual(['/Users/a/report.md'])
    expect(renderMediaTags('`MEDIA:/dir with space/f.md`')).toBe(card('/dir with space/f.md'))
    expect(mediaTagValues("MEDIA:/tmp/john's.md x")).toEqual(["/tmp/john's.md"])
    expect(renderMediaTags("MEDIA:'/tmp/a b.md' x")).toBe(`${card('/tmp/a b.md')} x`)
    expect(renderMediaTags('MEDIA:/tmp/a.png')).toBe('[Image: a.png](#media:%2Ftmp%2Fa.png)')
  })
})
