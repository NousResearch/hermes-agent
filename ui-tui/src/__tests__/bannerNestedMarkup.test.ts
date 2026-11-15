import { describe, expect, it } from 'vitest'

import { artWidth, parseRichMarkup } from '../banner.js'

describe('parseRichMarkup', () => {
  it('keeps a nested colour tag as a colour instead of literal text', () => {
    // A custom banner_logo/hero using [#outer][#inner]text[/]text[/] used to render
    // the inner tag as visible text: the regex matched up to the FIRST [/].
    expect(parseRichMarkup('[#111111][#222222]inner[/]outer[/]')).toEqual([
      [
        ['#222222', 'inner'],
        ['#111111', 'outer'],
      ],
    ])
  })

  it('leaves untagged text on the default colour', () => {
    expect(parseRichMarkup('hello')).toEqual([[['', 'hello']]])
  })

  it('parses parallel (non-nested) tags on one line', () => {
    expect(parseRichMarkup('[#111111]a[/][#222222]b[/]')).toEqual([
      [
        ['#111111', 'a'],
        ['#222222', 'b'],
      ],
    ])
  })

  it('keeps lines separate and pads a blank line', () => {
    expect(parseRichMarkup('a\n\nb')).toEqual([[['', 'a']], [['', ' ']], [['', 'b']]])
  })

  it('does not lose text after an unbalanced closing tag', () => {
    // The stray [/] splits the line but must not swallow either side.
    expect(parseRichMarkup('stray[/]text')).toEqual([
      [
        ['', 'stray'],
        ['', 'text'],
      ],
    ])
  })

  it('accepts the bold/dim prefixes bundled skins use', () => {
    expect(parseRichMarkup('[bold #A3261F]a[/][dim #6B1717]b[/]')).toEqual([
      [
        ['#A3261F', 'a'],
        ['#6B1717', 'b'],
      ],
    ])
  })

  it('leaves a non-hex or prefixed-unknown tag as literal text', () => {
    expect(parseRichMarkup('[bold]x[/]')).toEqual([[['', '[bold]x']]])
    expect(parseRichMarkup('[#123456789]y[/]')).toEqual([[['', '[#123456789]y']]])
  })

  it('carries an open colour across newlines', () => {
    expect(parseRichMarkup('[#111111]a\nb[/]c')).toEqual([
      [['#111111', 'a']],
      [
        ['#111111', 'b'],
        ['', 'c'],
      ],
    ])
  })

  it('measures adjacent segments on one line as one row width', () => {
    expect(artWidth(parseRichMarkup('[#111111]abc[/][#222222]de[/]'))).toBe(5)
  })
})
