import { describe, expect, it } from 'vitest'

import {
  decodeQuote,
  encodeQuote,
  expandQuoteRefs,
  inertReferences,
  QUOTE_LABEL_MAX,
  QUOTE_MARK,
  QUOTE_MAX,
  quoteLabel,
  splitQuoteBlocks
} from './reply-quote'

// A lone surrogate is half an emoji.
const wellFormed = (text: string) => !/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(text)

/** What the composer puts in a draft for a selection. */
const token = (selected: string) => `@quote:\`${encodeQuote(selected)}\``

/** Strip one `> ` per line: must give the selection back exactly. */
const unquote = (expanded: string) => expanded.split('\n').map(line => line.slice(2)).join('\n')

describe('encodeQuote / decodeQuote', () => {
  it('is lossless for indentation, tabs, repeated spaces, blank lines and all quote characters', () => {
    const samples = [
      'if ok:\n    run()\nfinish()',
      'a\tb   c',
      'one\n\n\ntwo',
      'say `hi` "there" \'you\'',
      'tpl = `x ${y}`',
      'line\u2028sep\u2029para',
      'literal %0A and %0025 text',
      `has the ${QUOTE_MARK} mark`
    ]

    for (const sample of samples) {
      const encoded = encodeQuote(sample)

      expect(encoded).not.toMatch(/[`\n]/)
      expect(decodeQuote(encoded)).toBe(sample)
    }
  })

  it('normalises CRLF and drops only the blank lines around the selection', () => {
    expect(decodeQuote(encodeQuote('\n\n  indented\r\nnext\n\n'))).toBe('  indented\nnext')
  })

  it('returns nothing for whitespace-only selections', () => {
    expect(encodeQuote(' \n\t ')).toBe('')
  })

  it('does not decode values the composer did not make', () => {
    expect(decodeQuote('plain')).toBeNull()
  })

  it('caps a runaway selection without splitting an emoji', () => {
    const out = decodeQuote(encodeQuote('x'.repeat(QUOTE_MAX - 2) + '🔥zz'))!

    expect(wellFormed(out)).toBe(true)
    expect(Array.from(out).length).toBeLessThanOrEqual(QUOTE_MAX)
    expect(out.endsWith('…')).toBe(true)
  })
})

describe('quoteLabel', () => {
  it('leaves short quotes whole', () => {
    expect(quoteLabel(encodeQuote('short one'))).toBe('short one')
  })

  it('cuts long quotes off with an ellipsis', () => {
    const label = quoteLabel(encodeQuote('word '.repeat(100)))

    expect(Array.from(label).length).toBeLessThanOrEqual(QUOTE_LABEL_MAX)
    expect(label.endsWith('…')).toBe(true)
  })

  it('shows multi-line quotes and code on one line (preview only)', () => {
    expect(quoteLabel(encodeQuote('a\n    b'))).toBe('a b')
  })

  it('never cuts an emoji in half', () => {
    expect(wellFormed(quoteLabel(encodeQuote('x'.repeat(QUOTE_LABEL_MAX - 2) + '🔥🔥')))).toBe(true)
  })
})

describe('expandQuoteRefs', () => {
  it('is a no-op without composer-made quotes', () => {
    expect(expandQuoteRefs('just a message\n\nwith lines')).toBe('just a message\n\nwith lines')
  })

  it('turns one quote plus a reply into blockquote + paragraph', () => {
    expect(expandQuoteRefs(`${token('softer opponent')} why is that?`)).toBe('> softer opponent\n\nwhy is that?')
  })

  it('keeps quote → comment → quote → comment in order', () => {
    expect(expandQuoteRefs(`${token('one')} \nfirst thought\n${token('two')} second thought`)).toBe(
      '> one\n\nfirst thought\n\n> two\n\nsecond thought'
    )
  })

  it('handles back-to-back quotes with nothing typed', () => {
    expect(expandQuoteRefs(`${token('a')} ${token('b')} `)).toBe('> a\n\n> b')
  })

  it('puts text typed before a quote in its own paragraph', () => {
    expect(expandQuoteRefs(`see this ${token('bit')} ok`)).toBe('see this\n\n> bit\n\nok')
  })

  it('prefixes every line of a multi-line quote, blank lines included', () => {
    expect(expandQuoteRefs(`${token('a\n\nb')} hm`)).toBe('> a\n> \n> b\n\nhm')
  })

  it('keeps trailing punctuation and wrapping quote marks that are part of the quote', () => {
    expect(expandQuoteRefs(`${token('"is it done?"')} yes`)).toBe('> "is it done?"\n\nyes')
  })

  it('round-trips code exactly: strip one "> " per line and the selection is back', () => {
    for (const code of ['if ok:\n    run()\nfinish()', 'x = `a  b`\n\n\ty', 'say `hi` "there"', 'a\u2028b']) {
      expect(unquote(expandQuoteRefs(token(code)))).toBe(code.replace(/\u2028/g, '\u2028'))
    }
  })

  it('leaves a draft with a stray private-use mark but no real token byte-for-byte', () => {
    for (const text of [`  ${QUOTE_MARK} hello   `, `\n${QUOTE_MARK}\n`, `@quote:\`${QUOTE_MARK}unterminated`]) {
      expect(expandQuoteRefs(text)).toBe(text)
    }
  })

  it('keeps indentation the user typed after a quote', () => {
    expect(expandQuoteRefs(`${token('q')} \n    indented comment`)).toBe('> q\n\n    indented comment')
  })

  describe('text that merely contains @quote: is never rewritten', () => {
    const literal = [
      'see the @quote:docs page for details',
      'postgres://user@quote:5432/db',
      '@file:`my @quote:stuff.txt`',
      'const s = "@quote:example";',
      '```js\nconst s = "@quote:`example`";\n```',
      'email me @quote:`x`'
    ]

    it('passes through byte-for-byte on its own', () => {
      for (const text of literal) {
        expect(expandQuoteRefs(text)).toBe(text)
      }
    })

    it('stays untouched next to a real quote; only the real one expands', () => {
      for (const text of literal) {
        expect(expandQuoteRefs(`${text}\n${token('real')}`)).toBe(`${text}\n\n> real`)
      }
    })
  })

  describe('references inside a quote are inert', () => {
    it('makes @file/@url/@diff/@staged/plugin references fullwidth so the backend ignores them', () => {
      const out = expandQuoteRefs(
        `${token('I updated @file:apps/x.css and @url:https://e.com/x, @diff, @staged, @git:3 and @plugin-kind:v')} why?`
      )

      expect(out).not.toMatch(/@(file|url|diff|staged|git|plugin-kind)/)
      expect(out).toContain('＠file:apps/x.css')
      expect(out).toContain('＠diff')
    })

    it('leaves ordinary @ text alone', () => {
      expect(inertReferences('mail a@b.com or @someone said hi')).toBe('mail a@b.com or @someone said hi')
    })
  })
})

describe('splitQuoteBlocks', () => {
  it('returns plain text untouched', () => {
    expect(splitQuoteBlocks('hello\n\nworld > not a quote')).toEqual([{ kind: 'text', text: 'hello\n\nworld > not a quote' }])
  })

  it('splits a sent reply into quote and prose blocks', () => {
    expect(splitQuoteBlocks('> one\n> two\n\nmy take\n\n> three\n\nmore')).toEqual([
      { kind: 'quote', lines: ['one', 'two'] },
      { kind: 'text', text: 'my take' },
      { kind: 'quote', lines: ['three'] },
      { kind: 'text', text: 'more' }
    ])
  })

  it('treats a bare ">" outside a quote run as plain text', () => {
    expect(splitQuoteBlocks('>')).toEqual([{ kind: 'text', text: '>' }])
    expect(splitQuoteBlocks('before\n>\nafter')).toEqual([{ kind: 'text', text: 'before\n>\nafter' }])
    expect(splitQuoteBlocks('> a\n>')).toEqual([{ kind: 'quote', lines: ['a'] }, { kind: 'text', text: '>' }])
  })

  it('keeps blank lines inside one quote, even when a store trimmed the trailing space', () => {
    expect(splitQuoteBlocks('> a\n>\n> b')).toEqual([{ kind: 'quote', lines: ['a', '', 'b'] }])
  })

  it('round-trips with expandQuoteRefs', () => {
    expect(splitQuoteBlocks(expandQuoteRefs(`${token('q1')} a ${token('q2')} b`))).toEqual([
      { kind: 'quote', lines: ['q1'] },
      { kind: 'text', text: 'a' },
      { kind: 'quote', lines: ['q2'] },
      { kind: 'text', text: 'b' }
    ])
  })
})
