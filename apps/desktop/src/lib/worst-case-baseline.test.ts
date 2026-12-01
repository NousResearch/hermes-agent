import { describe, expect, it } from 'vitest'

import { parseListings, parseListingSet } from './listing-embed'
import { DIRECTIVE_BODY_MAX, segmentTranscriptDirectives } from './transcript-directives'

const dir = (body: string) => segmentTranscriptDirectives(`::card{${body}}`)

describe('worst-case baseline: listing parser', () => {
  it('V1 0/1/24/25 listings', () => {
    const mk = (n: number) => JSON.stringify(Array.from({ length: n }, (_, i) => ({ address: `A${i}` })))
    expect([0, 1, 24, 25, 100].map(n => parseListings(mk(n)).length)).toEqual([0, 1, 24, 24, 24])
  })
  it('V1 entries past the 24 cap are counted, not silently lost', () => {
    const mk = (n: number) => JSON.stringify(Array.from({ length: n }, (_, i) => ({ address: `A${i}` })))

    const t = (n: number) => {
      const set = parseListingSet(mk(n))

      return [set.listings.length, set.total]
    }

    expect([0, 1, 24, 25, 31, 100].map(t)).toEqual([[0, 0], [1, 1], [24, 24], [24, 25], [24, 31], [24, 100]])
    expect(parseListingSet('not json')).toEqual({ listings: [], total: 0 })
    expect(parseListingSet('{"address":"one"}').total).toBe(1)
  })
  it('V1 an entry without an address counts in the total but is not shown', () => {
    const set = parseListingSet(JSON.stringify([{ address: 'A' }, { note: 'no address' }, { address: 'B' }]))
    expect([set.listings.length, set.total]).toEqual([2, 3])
  })
  it('V1 41 images capped at 40', () => {
    const images = Array.from({ length: 41 }, (_, i) => `https://x.test/${i}.jpg`)
    expect(parseListings(JSON.stringify({ address: 'a', images }))[0]?.images.length).toBe(40)
  })
  it('D1 empty/null/whitespace data', () => {
    for (const raw of ['', 'null', '[]', '{}', '[null]', '[{"address":"  "}]', '"str"', '42']) {
      expect(() => parseListings(raw)).not.toThrow()
    }

    expect(parseListings('{}').length).toBe(0)
  })
  it('D2 long text trimmed to 400, javascript: URL rejected', () => {
    const l = parseListings(
      JSON.stringify({ address: 'x'.repeat(5000), images: ['javascript:alert(1)'], links: ['data:text/html,x'] })
    )[0]

    expect(l?.address.length).toBe(400)
    expect(l?.images.length ?? 0).toBe(0)
  })
  it('D4 invalid JSON falls back to empty', () => {
    expect(parseListings('{"address": ')).toEqual([])
  })
})

describe('worst-case baseline: directive parser', () => {
  it('V2 body 2047/2048/2049', () => {
    const body = (n: number) => `t="${'a'.repeat(n - 4)}"`
    expect(dir(body(2047))?.some(s => s.kind === 'directive')).toBe(true)
    expect(dir(body(DIRECTIVE_BODY_MAX))?.some(s => s.kind === 'directive')).toBe(true)
    expect(dir(body(2049))).toBeNull()
  })
  it('V2 17 attributes (no 16-attr cap in this parser; audit claim not reproduced)', () => {
    const attrs = Array.from({ length: 17 }, (_, i) => `k${i}="v"`).join(' ')
    const seg = dir(attrs)?.find(s => s.kind === 'directive')
    expect(seg && seg.kind === 'directive' ? Object.keys(seg.directive.attrs).length : -1).toBe(17)
  })
  it('D4 unclosed brace, nested, std::vector stay text', () => {
    expect(segmentTranscriptDirectives('::card{a="b"')).toBeNull()
    expect(segmentTranscriptDirectives('use std::vector here')).toBeNull()
    expect(() => segmentTranscriptDirectives('::a{b="::c{d=1}"}')).not.toThrow()
  })
  it('V4 paragraph over 4800 chars is not parsed at all', () => {
    expect(segmentTranscriptDirectives(`${'x '.repeat(2500)} ::card{a="b"}`)).toBeNull()
  })
  it('D2 html in attr stays a string', () => {
    const seg = dir('t="<script>alert(1)</script>"')?.find(s => s.kind === 'directive')
    expect(seg && seg.kind === 'directive' ? typeof seg.directive.attrs.t : '').toBe('string')
  })
})
