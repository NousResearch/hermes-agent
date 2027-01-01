import { describe, expect, it } from 'vitest'

import { preprocessMarkdown } from './markdown-preprocess'

// Web-citation transport markers (Gemini-style grounding) arrive in model
// output as private-use-delimited id lists. Desktop must never paint them:
// the U+E200..U+E202 glyphs render as replacement boxes ("triple bars") and
// the `turn…search…` ids are protocol noise no reader can follow to a source
// (#120587). A marker that cannot be resolved to a source is dropped, never
// invented into a link.
const P = { E200: '', E201: '', E202: '' }

describe('web citation transport markers', () => {
  it('strips a single-id marker from prose', () => {
    expect(
      preprocessMarkdown(`Ice floats because it is less dense than liquid water.${P.E200}citeturn0search0${P.E201}`)
    ).toBe('Ice floats because it is less dense than liquid water.')
  })

  it('strips a multi-id marker list', () => {
    const input = `answer here${P.E200}citeturn0search11${P.E202}turn2search0${P.E201} and continues`
    expect(preprocessMarkdown(input)).toBe('answer here and continues')
  })

  it('keeps prose intact around mixed search, page, and news references', () => {
    const cite = `${P.E200}citeturn8view0${P.E202}turn7search1${P.E202}turn9news2${P.E201}`
    expect(preprocessMarkdown(`**Verified**${cite}, and [details](https://example.com).`)).toBe(
      '**Verified**, and [details](https://example.com).'
    )
  })

  it('does not expose the progressively streamed prefix of a reference', () => {
    const cite = `${P.E200}citeturn8view0${P.E202}turn7search1${P.E201}`
    for (let length = 1; length <= cite.length; length += 1) {
      expect(preprocessMarkdown(`Statement.${cite.slice(0, length)}`)).toBe('Statement.')
    }
  })

  it('drops framed and bare citations around a link without changing its destination', () => {
    const cite = `${P.E200}cite${P.E202}turn1view0${P.E202}turn1view1${P.E202}turn2view0${P.E201}`
    const link = '[source](https://example.org/citeturn1view2?q=citeturn1view3)'
    expect(preprocessMarkdown(`- 示例。${cite}${link}citeturn1view4`)).toBe(`- 示例。${link}`)
  })

  it('cleans visible link labels but preserves relative destinations and reference definitions', () => {
    const reference = '[src]: docs/(archive)/citeturn1view2'
    expect(preprocessMarkdown(`[see citeturn1view0](docs/citeturn1view1) and [docs][src]\n\n${reference}`)).toBe(
      `[see ](docs/citeturn1view1) and [docs][src]\n\n${reference}`
    )
  })

  it('keeps bare and angle-bracketed URLs that contain citation-like text', () => {
    const url = 'https://example.org/citeturn1view2?q=citeturn1view3'
    expect(preprocessMarkdown(`See ${url} and <${url}> citeturn1view4.`)).toBe(`See <${url}> and <${url}> .`)
  })

  it('strips a bare citeturn token the model emitted without delimiters', () => {
    expect(preprocessMarkdown('See citeturn3search7 for details.')).toBe('See  for details.')
    expect(preprocessMarkdown('A citeturn0search0.')).toBe('A .')
  })

  it('strips a marker that runs to the very end of the text mid-stream', () => {
    // preprocessMarkdown runs per streaming flush; the closing U+E201 has not
    // arrived yet.
    expect(preprocessMarkdown(`Still typing${P.E200}citeturn0search0`)).toBe('Still typing')
  })

  it('fuses the words a stripped in-word marker separated, like the thinking strip does', () => {
    // The marker is transport noise, not content: deleting it inside a word
    // joins what it split (same contract as the <thinking> strip's "does not
    // fuse the words a stripped block separated" inverse — there the block is
    // replaced by a space; here the marker is INVISIBLE noise, so the visible
    // letters on either side were always adjacent).
    expect(preprocessMarkdown(`word${P.E200}citeturn0search0${P.E201}word2`)).toBe('wordword2')
  })

  it('does not touch other private-use or icon-font characters', () => {
    const icon = ''
    expect(preprocessMarkdown(`Label ${icon} stays`)).toBe(`Label ${icon} stays`)
  })

  it('keeps marker text inside inline code and math spans intact', () => {
    // The shield machinery (normalizeVisibleProse) splits on inline code and
    // math before prose rewrites; the marker rule must ride the same path.
    expect(preprocessMarkdown(`run \`x = ${P.E200}citeturn0search0${P.E201}\` please`)).toContain('citeturn')
    expect(preprocessMarkdown(`$\\sqrt[3]{8}$ and ${P.E200}citeturn0search0${P.E201}`)).toBe('$\\sqrt[3]{8}$ and ')
  })

  it('keeps stripping numeric [n] markers alongside the transport shape', () => {
    expect(preprocessMarkdown(`Both shapes[1] and ${P.E200}citeturn0search0${P.E201} go away.`)).toBe(
      'Both shapes and  go away.'
    )
  })
})
