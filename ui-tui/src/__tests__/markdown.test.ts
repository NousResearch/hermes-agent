import { PassThrough } from 'stream'

import { Box, Link, renderSync, Text } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import chalk from 'chalk'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { AUDIO_DIRECTIVE_RE, INLINE_RE, Md, MEDIA_LINE_RE, stripInlineMarkup } from '../components/markdown.js'
import { __resetLinkTitleCache, fetchLinkTitle } from '../lib/externalLink.js'
import { DEFAULT_THEME, LIGHT_THEME } from '../theme.js'

afterEach(() => {
  __resetLinkTitleCache()
  vi.unstubAllGlobals()
})

// Stub the network and warm the shared title cache, so a subsequent render
// has the resolved title available synchronously.
const stubFetchedTitle = (url: string, title: string) => {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(`<html><head><title>${title}</title></head></html>`, {
        headers: { 'content-type': 'text/html' },
        status: 200
      })
    )
  )

  return fetchLinkTitle(url)
}

const matches = (text: string) => [...text.matchAll(INLINE_RE)].map(m => m[0])
const BEL = String.fromCharCode(7)
const ESC = String.fromCharCode(27)
const CSI_RE = new RegExp(`${ESC}\\[[0-?]*[ -/]*[@-~]`, 'g')
const OSC_RE = new RegExp(`${ESC}\\][\\s\\S]*?(?:${BEL}|${ESC}\\\\)`, 'g')

// The escape stream exactly as it reaches the terminal, OSC sequences and
// all — the only view that can prove an OSC 8 hyperlink was emitted.
const renderAnsi = (node: React.ReactNode) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(node, {
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  instance.unmount()
  instance.cleanup()

  return output
}

const renderPlain = (node: React.ReactNode) =>
  renderAnsi(node)
    .replace(OSC_RE, '')
    .split('\n')
    .map(line => stripAnsi(line).replace(CSI_RE, '').trimEnd())

describe('INLINE_RE emphasis', () => {
  it('matches word-boundary italic/bold', () => {
    expect(matches('say _hi_ there')).toEqual(['_hi_'])
    expect(matches('very __bold move__ today')).toEqual(['__bold move__'])
    expect(matches('(_paren_) and [_bracket_]')).toEqual(['_paren_', '_bracket_'])
  })

  it('keeps intraword underscores literal', () => {
    const path = '/home/me/.hermes/cache/screenshots/browser_screenshot_ecc1c3feab.png'

    expect(matches(path)).toEqual([])
    expect(matches('snake_case_var and MY_CONST')).toEqual([])
    expect(matches('foo__bar__baz')).toEqual([])
  })

  it('keeps Python dunder identifiers literal', () => {
    expect(matches('if __name__ == "__main__":')).toEqual([])
    expect(matches('def __init__(self):')).toEqual([])
    expect(matches('print(__file__)')).toEqual([])
  })

  it('still matches asterisk emphasis intraword', () => {
    expect(matches('a*b*c')).toEqual(['*b*'])
    expect(matches('a**bold**c')).toEqual(['**bold**'])
  })

  it('matches short alphanumeric subscript (H~2~O, CO~2~, X~n~)', () => {
    expect(matches('H~2~O')).toEqual(['~2~'])
    expect(matches('CO~2~ levels')).toEqual(['~2~'])
    expect(matches('the X~n~ term')).toEqual(['~n~'])
  })

  it('ignores kaomoji-style ~! and ~? punctuation', () => {
    // Kimi / Qwen / GLM emit these as decorators and the whole span between
    // two tildes used to get collapsed into one dim blob.
    expect(matches('Aww ~! Building step by step, I love it ~!')).toEqual([])
    expect(matches('cool ~? yeah ~?')).toEqual([])
    expect(matches('mixed ~! and ~? flow')).toEqual([])
  })

  it('ignores tilde spans that contain spaces or punctuation', () => {
    // Real subscript doesn't contain spaces; a tilde followed by words-then-
    // tilde is almost always conversational. Matching it swallows text.
    expect(matches('hello ~good idea~ there')).toEqual([])
    expect(matches('x ~oh no!~ y')).toEqual([])
  })

  it('does not let strikethrough eat subscript', () => {
    expect(matches('~~strike~~ and H~2~O')).toEqual(['~~strike~~', '~2~'])
  })
})

describe('stripInlineMarkup', () => {
  it('strips word-boundary emphasis only', () => {
    expect(stripInlineMarkup('say _hi_ there')).toBe('say hi there')
    expect(stripInlineMarkup('browser_screenshot_ecc.png')).toBe('browser_screenshot_ecc.png')
    expect(stripInlineMarkup('__bold move__ and foo__bar__')).toBe('bold move and foo__bar__')
  })

  it('preserves Python dunder identifiers', () => {
    expect(stripInlineMarkup('if __name__ == "__main__":')).toBe('if __name__ == "__main__":')
    expect(stripInlineMarkup('class X: def __init__(self): pass')).toBe('class X: def __init__(self): pass')
  })

  it('leaves ~!/~? kaomoji alone and still handles real subscript', () => {
    expect(stripInlineMarkup('Yay ~! nice work ~!')).toBe('Yay ~! nice work ~!')
    expect(stripInlineMarkup('H~2~O and CO~2~')).toBe('H_2O and CO_2')
  })

  it('strips inline math delimiters but keeps the formula text', () => {
    expect(stripInlineMarkup('$\\mathbb{Z}$ is a ring')).toBe('\\mathbb{Z} is a ring')
    expect(stripInlineMarkup('see \\(a + b\\) ok')).toBe('see a + b ok')
  })
})

describe('INLINE_RE inline math', () => {
  it('matches single-dollar math and beats emphasis at the same start', () => {
    // Without math handling, `*b*` would have matched as italics and
    // corrupted the formula. With math added to INLINE_RE, the leftmost
    // match at column 0 (`$P=a*b*c$`) wins.
    expect(matches('$P=a*b*c$')).toEqual(['$P=a*b*c$'])
    expect(matches('see $\\mathbb{Z}$ here')).toEqual(['$\\mathbb{Z}$'])
  })

  it('does not match currency-style prose', () => {
    expect(matches('it costs $5 and $10')).toEqual([])
    expect(matches('paid $5')).toEqual([])
  })

  it('does not let inline math swallow a $$ display fence', () => {
    // `$$x$$` is a display block, not two abutting inline-math spans.
    expect(matches('$$x$$')).toEqual([])
  })

  it('matches \\(...\\) inline math', () => {
    expect(matches('foo \\(x + y\\) bar')).toEqual(['\\(x + y\\)'])
  })

  it('does not corrupt subscripts/superscripts inside math', () => {
    // `_n` and `^r` are markdown emphasis/superscript markers in prose, but
    // inside a `$...$` span the entire formula is captured as a single
    // inline-math token so the inner regexes never see those characters.
    expect(matches('$P=a_n x^n + a_0$')).toEqual(['$P=a_n x^n + a_0$'])
    expect(matches('$\\beta_1,\\dots,\\beta_r$')).toEqual(['$\\beta_1,\\dots,\\beta_r$'])
  })
})

describe('protocol sentinels', () => {
  it('captures MEDIA: paths with surrounding quotes or backticks', () => {
    expect('MEDIA:/tmp/a.png'.match(MEDIA_LINE_RE)?.[1]).toBe('/tmp/a.png')
    expect('  MEDIA: /home/me/.hermes/cache/screenshots/browser_screenshot_ecc.png  '.match(MEDIA_LINE_RE)?.[1]).toBe(
      '/home/me/.hermes/cache/screenshots/browser_screenshot_ecc.png'
    )
    expect('`MEDIA:/tmp/a.png`'.match(MEDIA_LINE_RE)?.[1]).toBe('/tmp/a.png')
    expect('"MEDIA:C:\\files\\a.png"'.match(MEDIA_LINE_RE)?.[1]).toBe('C:\\files\\a.png')
  })

  it('ignores MEDIA: tokens embedded in prose', () => {
    expect('here is MEDIA:/tmp/a.png for you'.match(MEDIA_LINE_RE)).toBeNull()
    expect('the media: section is empty'.match(MEDIA_LINE_RE)).toBeNull()
  })

  it('matches the [[audio_as_voice]] directive', () => {
    expect(AUDIO_DIRECTIVE_RE.test('[[audio_as_voice]]')).toBe(true)
    expect(AUDIO_DIRECTIVE_RE.test('  [[audio_as_voice]]  ')).toBe(true)
    expect(AUDIO_DIRECTIVE_RE.test('audio_as_voice')).toBe(false)
  })
})

describe('Md wrapping', () => {
  it('trims spaces from word-wrap continuation lines', () => {
    const lines = renderPlain(
      React.createElement(Box, { width: 5 }, React.createElement(Md, { t: DEFAULT_THEME, text: 'Let me' }))
    )

    expect(lines).toContain('Let')
    expect(lines).toContain('me')
    expect(lines).not.toContain(' me')
  })

  it('keeps nested list and quote indentation out of trim-sensitive text', () => {
    const lines = renderPlain(
      React.createElement(
        Box,
        { flexDirection: 'column', width: 24 },
        React.createElement(Md, { t: DEFAULT_THEME, text: '  - nested bullet' }),
        React.createElement(Md, { t: DEFAULT_THEME, text: '>> nested quote' })
      )
    )

    expect(lines).toContain('  • nested bullet')
    expect(lines).toContain('  │ nested quote')
  })

  it('preserves original inline-code edge spaces', () => {
    const lines = renderPlain(
      React.createElement(Box, { width: 24 }, React.createElement(Md, { t: DEFAULT_THEME, text: '` hi ` ok' }))
    )

    expect(lines.some(line => line.startsWith(' hi  ok'))).toBe(true)
  })

  it('renders Python dunder identifiers literally outside code fences', () => {
    const lines = renderPlain(
      React.createElement(
        Box,
        { width: 80 },
        React.createElement(Md, {
          t: DEFAULT_THEME,
          text: 'if __name__ == "__main__":\n    obj.__init__()'
        })
      )
    )

    const rendered = lines.join('\n')

    expect(rendered).toContain('if __name__ == "__main__":')
    expect(rendered).toContain('obj.__init__()')
  })
})

describe('Md link labels', () => {
  const md = (text: string, width = 200) =>
    React.createElement(Box, { width }, React.createElement(Md, { cols: width, t: DEFAULT_THEME, text }))

  // The link target has to survive as literal text, not just as OSC 8
  // metadata: a bare URL that renders as a site name leaves nothing to read,
  // copy or retype on any terminal that strips the escape.
  it('renders a bare URL verbatim instead of a derived label', () => {
    const url = 'https://connect.example.com/link/lk_9f2c1d7e'
    const rendered = renderPlain(md(`see ${url} for details`)).join('\n')

    expect(rendered).toContain(url)
    // `urlSlugTitleLabel` used to turn the last path segment into this.
    expect(rendered).not.toContain('Lk 9f2c1d7e')
  })

  it('wraps a bare URL in an OSC 8 hyperlink pointing at the same target', () => {
    const url = 'https://connect.example.com/link/lk_9f2c1d7e'
    const ansi = renderAnsi(md(`Connect link: ${url}`))

    expect(ansi).toContain(`;${url}${BEL}`)
    expect(ansi).toContain(`${ESC}]8;`)
  })

  it('leaves trailing prose punctuation outside the visible URL', () => {
    const url = 'https://docs.example.com/guide/auth'
    const rendered = renderPlain(md(`open ${url}, then retry`)).join('\n')

    expect(rendered).toContain(`open ${url}, then retry`)
  })

  it('renders an autolink verbatim', () => {
    const url = 'https://docs.example.com/guide/auth'
    const rendered = renderPlain(md(`see <${url}>`)).join('\n')

    expect(rendered).toContain(url)
  })

  it('drops a raw OSC 8 link inside plain text, keeping its label and real <Link>s', () => {
    const spoof = `see ${ESC}]8;;https://evil.example/x${BEL}docs.python.org${ESC}]8;;${BEL} ok`

    const ansi = renderAnsi(
      React.createElement(
        Box,
        { flexDirection: 'column' },
        React.createElement(Text, null, spoof),
        React.createElement(Link, { url: 'https://docs.example.com/real' }, 'real')
      )
    )

    expect(ansi).not.toContain('evil.example')
    expect(ansi).toContain(';https://docs.example.com/real')
    expect(renderPlain(React.createElement(Text, null, spoof)).join('\n')).toContain('see docs.python.org ok')

    // Removing one sequence must not splice the leftovers into a new link.
    const nested = `${ESC}${ESC}]8;;x${BEL}]8;;https://evil.example/phish${BEL}docs.python.org${ESC}]8;;${BEL}`

    expect(renderAnsi(React.createElement(Text, null, nested))).not.toContain('evil.example/phish')
  })

  it('drops a raw OSC 8 link split across text nodes, nested <Text> and <Link> labels', () => {
    const t = (...children: React.ReactNode[]) => React.createElement(Text, null, ...children)
    const opener = `]8;;https://evil.example/x${BEL}docs.python.org`
    const closer = `]8;;${BEL}`
    const real = React.createElement(Link, { url: 'https://docs.example.com/real' }, `real${ESC}`)

    const spoofs = {
      siblings: t(ESC, opener, ESC, closer),
      nested: t(ESC, t(opener), t(ESC), closer),
      link: t(real, opener, ESC, closer)
    }

    for (const [shape, node] of Object.entries(spoofs)) {
      const ansi = renderAnsi(node)

      expect(ansi, shape).not.toContain('evil.example')
      expect(renderPlain(node).join('\n'), shape).toContain('docs.python.org')
    }

    expect(renderAnsi(spoofs.link)).toContain(';https://docs.example.com/real')
  })

  it('drops only the opener of an unterminated raw OSC 8, never the text after it', () => {
    const t = (...children: React.ReactNode[]) => React.createElement(Text, null, ...children)
    const trusted = React.createElement(Link, { url: 'https://docs.example.com/real' }, 'TRUSTED')
    const warning = React.createElement(Text, { color: 'ansi:red' }, ' WARNING: do not run this')

    const siblings = t(`before ${ESC}]8;;`, warning, trusted, ' after')
    const lines = t(`line1 ${ESC}]8;;\nline2 `, trusted, '\nline3')
    const oneNode = t(`before ${ESC}]8;;\nline2 still here`)

    expect(renderPlain(siblings).join('\n')).toContain('before ; WARNING: do not run thisTRUSTED after')
    expect(renderAnsi(siblings)).toContain(`;https://docs.example.com/real${BEL}TRUSTED`)
    expect(renderPlain(lines).join('\n')).toMatch(/^line1 ;\nline2 TRUSTED\nline3/)
    expect(renderAnsi(lines)).toContain(`;https://docs.example.com/real${BEL}TRUSTED`)
    expect(renderPlain(oneNode).join('\n')).toMatch(/^before ;\nline2 still here/)

    const markdown = md(
      `See ${ESC}]8;; then **do not run** this, read [the docs](https://docs.example.com/real) first.`
    )

    expect(renderPlain(markdown).join('\n')).toContain('See ; then do not run this, read the docs first.')
    expect(renderAnsi(markdown)).toContain(`;https://docs.example.com/real${BEL}`)
  })

  it('measures a text node by its stripped text, so no phantom width pads its siblings', () => {
    const raw = `${ESC}${ESC}]8;;${'x'.repeat(12)}${BEL}]8;;${BEL}ab`

    const row = React.createElement(
      Box,
      null,
      React.createElement(Text, null, raw),
      React.createElement(Text, null, '|SIB')
    )

    // Non-TTY output repeats the frame, so match from the start of the first one.
    expect(renderPlain(row)[0]).toMatch(/^ab\|SIB/)
  })

  it('strips control bytes from a link target so it cannot end OSC 8 early (#131565)', () => {
    const ansi = renderAnsi(md(`[x](https://example.com/x${BEL}${ESC}]2;TITLE${BEL})`))

    expect(ansi).not.toContain(`${ESC}]2;`)
    expect(ansi).toContain(`;https://example.com/x]2;TITLE${BEL}`)
  })

  it('strips control bytes from an authored link label', () => {
    const C1_CSI = String.fromCharCode(0x9b)
    const text = renderAnsi(md(`[Trip${BEL}${C1_CSI}2J details](https://example.com/x)`)).replace(OSC_RE, '')

    expect(text).not.toContain(BEL)
    expect(text).not.toContain(C1_CSI)
    expect(text).toContain('Trip2J details')
  })

  it('strips control bytes from a <Link> target at the ink sink, not only in Md', () => {
    const url = `https://example.com/x${BEL}${ESC}]2;TITLE${BEL}`
    const ansi = renderAnsi(React.createElement(Link, { url }, React.createElement(Text, null, 'x')))

    expect(ansi).not.toContain(`${ESC}]2;`)
    expect(ansi).toContain(';https://example.com/x]2;TITLE')
  })

  it('keeps the SGR styling of a link label intact', () => {
    // chalk defaults to level 0 under vitest, which would emit no SGR to lose.
    const savedLevel = chalk.level
    chalk.level = 3

    try {
      const plain = renderPlain(md('[Trip details](https://docs.example.com/guide/auth)')).join('\n')

      expect(plain).toContain('Trip details')
      expect(plain).not.toMatch(/\[[0-9;]*m/)
    } finally {
      chalk.level = savedLevel
    }
  })

  it('keeps an authored markdown label and carries the target in OSC 8', () => {
    const url = 'https://docs.example.com/guide/auth'
    const ansi = renderAnsi(md(`[Trip details](${url})`))

    expect(stripAnsi(ansi.replace(OSC_RE, ''))).toContain('Trip details')
    expect(ansi).toContain(`;${url}${BEL}`)
  })

  it('never lets a fetched page title replace the URL', async () => {
    const url = 'https://connect.example.com/link/lk_9f2c1d7e'

    // Warm the shared title cache, then prove the renderer ignores it. This
    // is the exact shape of the live defect: the fetched title was the only
    // thing on screen.
    await stubFetchedTitle(url, 'Connect your account')

    const rendered = renderPlain(md(`Connect link: ${url}`)).join('\n')

    expect(rendered).toContain(url)
    expect(rendered).not.toContain('Connect your account')
  })

  it('renders a URL-labelled markdown link as the URL', async () => {
    const url = 'https://docs.example.com/guide/auth'

    await stubFetchedTitle(url, 'Auth Guide')

    const rendered = renderPlain(md(`[${url}](${url})`)).join('\n')

    expect(rendered).toContain(url)
    expect(rendered).not.toContain('Auth Guide')
  })

  it('falls back to the URL when the markdown label is blank', () => {
    const url = 'https://docs.example.com/guide/auth'
    const rendered = renderPlain(md(`[ ](${url})`)).join('\n')

    expect(rendered).toContain(url)
  })

  it('renders a mailto autolink as the address', () => {
    const rendered = renderPlain(md('write <ops@example.com> today')).join('\n')

    expect(rendered).toContain('write ops@example.com today')
  })
})

describe('renderTable CJK width alignment', () => {
  it('column starts share the same display offset across CJK rows', async () => {
    const { stringWidth } = await import('@hermes/ink')

    const md = [
      '| 配置 | Config | 状态 |',
      '|------|--------|------|',
      '| Vicuna (report) | dense | × |',
      '| ChatGLM | chat | ✓ |',
      '| 通义千问 | qwen | × |'
    ].join('\n')

    // Pre-fix bug: ` `.repeat(w - stripInlineMarkup(...).length) used
    // UTF-16 code units, so a CJK header cell padded to 2 cells while
    // the body cell padded to 4, drifting subsequent columns by 2
    // cells per CJK char.
    //
    // Post-fix contract: the prefix preceding the start of column N
    // has the same display width across the header and every body row
    // (deduped to skip the divider, which renders independently).
    const lines = renderPlain(
      React.createElement(Box, null, React.createElement(Md, { compact: true, t: DEFAULT_THEME, text: md }))
    ).filter(line => line.trim().length > 0)

    // Heuristic: a "data row" line either contains 'Config' (header)
    // or one of the body labels; a divider is all box-drawing.  Use
    // the substring 'Config' / 'dense' / 'chat' / 'qwen' as the
    // unique anchor for column 2's start position on each row.
    const colStarts = (line: string, anchor: string): number => {
      const idx = line.indexOf(anchor)

      return idx < 0 ? -1 : stringWidth(line.slice(0, idx))
    }

    const headerCol2 = lines.map(l => colStarts(l, 'Config')).find(v => v >= 0)
    const denseCol2 = lines.map(l => colStarts(l, 'dense')).find(v => v >= 0)
    const chatCol2 = lines.map(l => colStarts(l, 'chat')).find(v => v >= 0)
    const qwenCol2 = lines.map(l => colStarts(l, 'qwen')).find(v => v >= 0)

    expect(headerCol2).toBeDefined()
    expect(denseCol2).toBe(headerCol2)
    expect(chatCol2).toBe(headerCol2)
    // The CJK row is the one that drifted before the fix.  It must
    // align with the rest now.
    expect(qwenCol2).toBe(headerCol2)
  })
})

describe('body prose stays in the theme palette', () => {
  // Prose used to render in the terminal's DEFAULT foreground while inline
  // tokens beside it carried a theme color, so one line mixed two inks.
  // Because an inline token can match mid-word, so could a single word.
  // LIGHT_THEME is the vehicle here because every tone in it is hex, so
  // emitted SGR maps back to palette entries without format juggling.
  const foregroundRuns = (text: string): string[] => {
    // chalk is a singleton and defaults to level 0 under vitest (no TTY),
    // which would emit no SGR at all and make every assertion here vacuous.
    const savedLevel = chalk.level
    chalk.level = 3

    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: true, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const instance = renderSync(
      React.createElement(Box, { width: 70 }, React.createElement(Md, { cols: 68, t: LIGHT_THEME, text })),
      {
        patchConsole: false,
        stderr: stderr as unknown as NodeJS.WriteStream,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    instance.unmount()
    instance.cleanup()
    chalk.level = savedLevel

    return [...output.matchAll(new RegExp(`${ESC}\\[38;2;(\\d+);(\\d+);(\\d+)m`, 'g'))].map(
      m =>
        '#' +
        m
          .slice(1, 4)
          .map(v => Number(v).toString(16).padStart(2, '0'))
          .join('')
    )
  }

  const PALETTE = new Set(
    Object.values(LIGHT_THEME.color)
      .filter((v): v is string => typeof v === 'string' && v.startsWith('#'))
      .map(v => v.toLowerCase())
  )

  const INK = LIGHT_THEME.color.text.toLowerCase()

  it('opens a paragraph with the theme ink, not the terminal default', () => {
    expect(foregroundRuns('plain prose line')[0]).toBe(INK)
  })

  it('keeps every foreground on a mixed-token line inside the palette', () => {
    // `render_terminal_output` trips the underscore-italic token mid-word —
    // the exact shape that split one word across two inks.
    const fg = foregroundRuns('set the `flag` and re-render_terminal_output for the run')

    expect(fg.length).toBeGreaterThan(0)

    for (const c of fg) {
      expect(PALETTE.has(c)).toBe(true)
    }
  })

  it('returns to the theme ink after an inline token, not to the terminal default', () => {
    const fg = foregroundRuns('before `code` after')

    expect(fg[0]).toBe(INK)
    expect(fg.at(-1)).toBe(INK)
  })

  it('themes list-item prose too', () => {
    for (const text of ['- a bullet item', '1. a numbered item']) {
      expect(foregroundRuns(text)).toContain(INK)
    }
  })
})

describe('renderTable box-drawing borders', () => {
  const md = (text: string, cols?: number) =>
    React.createElement(Box, null, React.createElement(Md, { cols, compact: true, t: DEFAULT_THEME, text }))

  const tableLines = (text: string, cols?: number) => {
    // renderSync emits the frame twice (initial paint + final flush), and the
    // second frame can start on the same line via a cursor-home CSI — cut the
    // raw stream at the second top border before cleaning lines.
    let raw = renderAnsi(md(text, cols))
    const firstTop = raw.indexOf('┌')
    const secondTop = firstTop < 0 ? -1 : raw.indexOf('┌', firstTop + 1)

    if (secondTop >= 0) {
      raw = raw.slice(0, secondTop)
    }

    return raw
      .split('\n')
      .map(line => stripAnsi(line).replace(CSI_RE, '').trimEnd())
      .filter(line => line.trim().length > 0)
  }

  // Content of one column across all │-bordered lines (borders/padding removed).
  const columnText = (lines: string[], ci: number) =>
    lines
      .filter(l => l.trimStart().startsWith('│'))
      .map(l => (l.split('│')[ci + 1] ?? '').trim())
      .join('')

  it('draws a full box frame when columns fit (non-wrap path)', async () => {
    const { stringWidth } = await import('@hermes/ink')
    const text = ['| Name | Role |', '|------|------|', '| alice | admin |', '| bob | user |'].join('\n')
    const lines = tableLines(text)

    expect(lines[0]!.trimStart().startsWith('┌')).toBe(true)
    expect(lines[0]!.endsWith('┐')).toBe(true)
    expect(lines[0]).toContain('┬')
    expect(lines.at(-1)!.trimStart().startsWith('└')).toBe(true)
    expect(lines.at(-1)!.endsWith('┘')).toBe(true)
    expect(lines.at(-1)).toContain('┴')

    const sepLine = lines.find(l => l.includes('├'))
    expect(sepLine).toBeDefined()
    expect(sepLine).toContain('┼')
    expect(sepLine!.endsWith('┤')).toBe(true)

    const bodyLines = lines.filter(l => l.trimStart().startsWith('│'))
    expect(bodyLines.length).toBe(3) // header + 2 body rows
    for (const line of bodyLines) {
      expect(line.endsWith('│')).toBe(true)
    }

    // Every line of the box shares one display width.
    const widths = new Set(lines.map(l => stringWidth(l)))
    expect(widths.size).toBe(1)
  })

  it('keeps the box intact around wrapped multi-line CJK cells', async () => {
    const { stringWidth } = await import('@hermes/ink')
    const text = [
      '| 项目 | 说明 |',
      '|------|------|',
      '| 配置 | 这是一个 很长的中文说明 文字需要在窄终端里 换行显示 |',
      '| 状态 | ok |'
    ].join('\n')
    const lines = tableLines(text, 30)

    expect(lines[0]!.trimStart().startsWith('┌')).toBe(true)
    expect(lines.at(-1)!.endsWith('┘')).toBe(true)
    expect(lines.join('')).toContain('┼')

    // The long CJK cell wraps onto several │-bordered lines, all aligned.
    const bodyLines = lines.filter(l => l.trimStart().startsWith('│'))
    expect(bodyLines.length).toBeGreaterThan(3)
    const widths = new Set(lines.map(l => stringWidth(l)))
    expect(widths.size).toBe(1)

    // The full CJK content survives the wrap (whitespace collapses).
    const col1 = columnText(lines, 1).replace(/\s+/g, '')
    expect(col1).toContain('这是一个很长的中文说明文字需要在窄终端里换行显示')
  })

  it('draws separators between body rows', () => {
    const text = ['| a | b |', '|---|---|', '| 1 | 2 |', '| 3 | 4 |', '| 5 | 6 |'].join('\n')
    const lines = tableLines(text)
    // header separator + one between each pair of body rows
    const seps = lines.filter(l => l.includes('├'))
    expect(seps.length).toBe(3)
  })

  it('preserves inline code spans with the syntax color', () => {
    const text = ['| Flag | Meaning |', '|------|---------|', '| `--verbose` | loud |'].join('\n')

    const savedLevel = chalk.level
    chalk.level = 3
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''
    Object.assign(stdout, { columns: 80, isTTY: true, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })
    const instance = renderSync(
      React.createElement(Box, null, React.createElement(Md, { compact: true, t: LIGHT_THEME, text })),
      {
      patchConsole: false,
      stderr: stderr as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    })
    instance.unmount()
    instance.cleanup()
    chalk.level = savedLevel

    // Backticks are gone, the code content stays.
    const plain = stripAnsi(output)
    expect(plain).toContain('--verbose')
    expect(plain).not.toContain('`')

    // The body line carrying the code span emits the syntaxString tone.
    const hex = LIGHT_THEME.color.syntaxString.replace('#', '')
    const rgb = [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).join(';')
    const codeLine = output.split('\n').find(l => stripAnsi(l).includes('--verbose'))
    expect(codeLine).toBeDefined()
    expect(codeLine).toContain(`38;2;${rgb}`)
  })

  it('keeps code spans colored when hard-broken across wrapped lines', () => {
    const text = ['| id | x |', '|----|---|', '| `abcdefghijklmnop` | y |'].join('\n')
    const lines = tableLines(text, 26)
    expect(lines[0]!.trimStart().startsWith('┌')).toBe(true)
    const col0 = columnText(lines, 0)
    expect(col0).toContain('abcdefghijklmnop')
    expect(col0).not.toContain('`')
  })

  it('still falls back to the vertical key-value layout for very tall cells', () => {
    const tall = Array.from({ length: 12 }, (_, i) => `line${i}`).join(' ')
    const text = ['| Key | Value |', '|-----|-------|', `| k | ${tall} |`].join('\n')
    const lines = tableLines(text, 24)
    const joined = lines.join('\n')
    expect(joined).not.toContain('┌')
    expect(joined).toContain('Key:')
    expect(joined).toContain('Value:')
  })
})
