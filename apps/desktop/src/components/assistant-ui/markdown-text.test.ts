import remarkGfm from 'remark-gfm'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { describe, expect, it } from 'vitest'

import { createMemoizedMathPlugin } from '@/lib/katex-memo'
import { preprocessMarkdown } from '@/lib/markdown-preprocess'

interface MdNode {
  children?: MdNode[]
  type: string
  value?: string
}

// The math plugin markdown-text.tsx wires into the chat renderer.
const chatMathPlugin = createMemoizedMathPlugin({ singleDollarTextMath: true }).remarkPlugin as [never, never]

function renderedInlineMath(source: string): string[] {
  const out: string[] = []

  const walk = (node: MdNode) => {
    if (node.type === 'inlineMath') {
      out.push(node.value ?? '')
    }

    node.children?.forEach(walk)
  }

  walk(
    unified()
      .use(remarkParse)
      .use(remarkGfm)
      .use(...chatMathPlugin)
      .parse(source) as unknown as MdNode
  )

  return out
}

describe('preprocessMarkdown', () => {
  it('strips inline accidental triple-backtick starts', () => {
    const input = [
      'Working as intended.',
      "Here's your scene: ``` http://localhost:8812/",
      '',
      '- **Multicolored cube**',
      '- **Rotates**'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    expect(output).toContain("Here's your scene:")
    // Loopback URLs in prose are user-facing content (#121683): the address
    // autolinks instead of being deleted from the sentence.
    expect(output).toContain('<http://localhost:8812/>')
    expect(output).toContain('- **Multicolored cube**')
  })

  it('demotes invalid fenced prose blocks with closers', () => {
    const fence = '```'

    const input = [
      `${fence} http://localhost:8812/`,
      '- **Scroll wheel** - zoom',
      '- **Right-drag/pan** - disabled',
      fence
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    // Loopback URLs in prose are user-facing content (#121683): the address
    // autolinks instead of being deleted from the sentence.
    expect(output).toContain('<http://localhost:8812/>')
    expect(output).toContain('- **Scroll wheel** - zoom')
  })

  it('preserves localhost URLs with paths in fenced blocks', () => {
    const fence = '```'
    const input = ['Open this:', '', fence, 'http://localhost:8080/piwo', fence].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('Open this:')
    expect(output).not.toContain('```')
    expect(output).toContain('http://localhost:8080/piwo')
  })

  it('demotes prose sentence masquerading as fence info', () => {
    const input = ['```Heads up - a bunny got added', '- Pure white (`#ffffff`)', '- Ambient dropped to 0.18'].join(
      '\n'
    )

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```heads')
    expect(output).toContain('Heads up - a bunny got added')
    expect(output).toContain('- Pure white (`#ffffff`)')
  })

  it('keeps valid code fences intact', () => {
    const fence = '```'
    const input = [`${fence}ts`, 'const value = 1;', fence].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('```ts')
    expect(output).toContain('const value = 1;')
  })

  it('keeps dangling real code fences during streaming', () => {
    const input = ['```ts', 'const value = 1;'].join('\n')
    const output = preprocessMarkdown(input)

    expect(output.startsWith('```ts')).toBe(true)
    expect(output).toContain('const value = 1;')
  })

  it('demotes dangling prose fences', () => {
    const input = ['```', '- Pure white (`#ffffff`)', '- Ambient dropped to 0.18'].join('\n')
    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    expect(output).toContain('- Pure white (`#ffffff`)')
  })

  it('strips multiple wrapper closing parens from raw-url autolinks', () => {
    const output = preprocessMarkdown('((https://example.com/page))')

    expect(output).toBe('((<https://example.com/page>))')
    expect(output).not.toContain('<https://example.com/page)>')
    expect(output).not.toContain('<https://example.com/page))>')
  })

  it('keeps trailing punctuation outside wrapper-paren raw-url autolinks', () => {
    expect(preprocessMarkdown('(https://example.com/page).')).toBe('(<https://example.com/page>).')
    expect(preprocessMarkdown('(https://example.com/page),')).toBe('(<https://example.com/page>),')
  })

  it('preserves a trailing balanced pair after an earlier stray closing paren', () => {
    const output = preprocessMarkdown('See https://example.com/a)(b)')

    expect(output).toContain('<https://example.com/a)(b)>')
  })

  it('preserves an unmatched opening paren at the end of a raw URL', () => {
    const output = preprocessMarkdown('https://example.com/foo(')

    expect(output).toContain('<https://example.com/foo(>')
  })

  it('routes a padded local image after remote images without changing their destinations', () => {
    const remote = '![chart](https://example.com/chart.png)'
    const local = '![plot [2]](\t<FILE:///tmp/plot (2).png> "caption")'

    expect(preprocessMarkdown(remote)).toBe(remote)
    expect(preprocessMarkdown(`${remote}\n${local}`)).toBe(
      `${remote}\n[plot [2]](#media-image:FILE%3A%2F%2F%2Ftmp%2Fplot%20%282%29.png)`
    )
  })

  it('does not rewrite local file image markdown inside code', () => {
    const input = [
      '`![Iceland](file:///tmp/iceland.png)`',
      '',
      '```md',
      '![Iceland](D:\\out\\iceland.png)',
      '```'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('`![Iceland](file:///tmp/iceland.png)`')
    expect(output).toContain('![Iceland](D:\\out\\iceland.png)')
    expect(output).not.toContain('#media:')
    expect(output).not.toContain('#media-image:')
  })

  // Guards the quadratic image-bracket scan fixed in 74fcc37cf8bb. The bound is
  // on how cost SCALES (n vs 4n), never on absolute ms: linear work grows ~4x,
  // the old quadratic scan grows ~16x (12x for the angle-bracket case).
  //
  // Cost is CPU time of THIS thread (`process.threadCpuUsage`), not wall clock
  // and not `process.cpuUsage`: the process figure also counts V8's background
  // compiler and GC helper threads, and one ~9 ms burst of theirs landing on a
  // sub-ms sample read as 0.8 ms -> 10.6 ms on CI. Each sample also repeats the
  // call until it holds SAMPLE_MS of CPU, so a single pause is amortized over
  // many calls instead of being the whole sample.
  it('scans adversarial lines with repeated image openers in linear time', () => {
    const cases: [string, (n: number) => string][] = [
      ['unmatched ![', n => '!['.repeat(5 * n)],
      ['unmatched ![ with trailing valid image', n => `${'!['.repeat(5 * n)}](file:///tmp/ok.png)`],
      ['multiline unmatched ![ with trailing valid image', n => `${'![\n'.repeat(12 * n)}![ok](file:///tmp/ok.png)`],
      ['unclosed bare paren', n => '![a](/tmp/('.repeat(3 * n)],
      ['unclosed angle bracket', n => `${'![a](<~/shot'.repeat(3 * n)}>`],
      ['unclosed title quote', n => '![a](/tmp/x "'.repeat(3 * n)],
      ['deeply nested parens with bad tail', n => `${'![a](/x('.repeat(n)}${')'.repeat(n)} bad)`]
    ]

    const SAMPLE_MS = 20

    const threadCpuMs = (): number => {
      const used = process.threadCpuUsage()

      return (used.user + used.system) / 1000
    }

    // Per-call CPU cost, averaged over as many calls as fill SAMPLE_MS.
    const perCallMs = (input: string): number => {
      const start = threadCpuMs()
      let elapsed = 0
      let calls = 0

      do {
        preprocessMarkdown(input)
        calls += 1
        elapsed = threadCpuMs() - start
      } while (elapsed < SAMPLE_MS)

      return elapsed / calls
    }

    // Best of several interleaved samples after one warm-up call per size: the
    // minimum discards GC pauses and JIT tier-up, and interleaving exposes both
    // sizes to the same machine state.
    const bestOf = (small: string, large: string): [number, number] => {
      preprocessMarkdown(small)
      preprocessMarkdown(large)
      let bestSmall = Infinity
      let bestLarge = Infinity

      for (let run = 0; run < 5; run += 1) {
        bestSmall = Math.min(bestSmall, perCallMs(small))
        bestLarge = Math.min(bestLarge, perCallMs(large))
      }

      return [bestSmall, bestLarge]
    }

    for (const [label, build] of cases) {
      const small = build(1_250)
      const large = build(5_000)
      const [smallMs, largeMs] = bestOf(small, large)
      const ratio = largeMs / smallMs

      expect(ratio, `${label}: n=${smallMs.toFixed(3)}ms 4n=${largeMs.toFixed(3)}ms`).toBeLessThan(10)

      if (large.endsWith('file:///tmp/ok.png)')) {
        expect(preprocessMarkdown(large)).toContain('(#media-image:file%3A%2F%2F%2Ftmp%2Fok.png)')
      }
    }
  })

  it('strips orphan numeric citation markers outside code spans', () => {
    const output = preprocessMarkdown('This is the source[0], but keep `items[0]` untouched.')

    expect(output).toContain('source,')
    expect(output).not.toContain('source[0]')
    expect(output).toContain('`items[0]`')
  })

  it('keeps citation markers anchored by a numbered source list', () => {
    const input = [
      'Ice floats because it is less dense than liquid water.[1][2]',
      '',
      '## Sources',
      '',
      '[1] https://example.com/a',
      '[2] https://example.com/b'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('water.[1][2]')
    expect(output).toMatch(/\[1\][^\n]*example\.com\/a/)
    expect(output).toMatch(/\[2\][^\n]*example\.com\/b/)
  })

  it('strips a citation marker whose number is absent from the source list', () => {
    const input = 'A claim[1] and another[7].\n\n## Sources\n\n[1] https://example.com/a'

    const output = preprocessMarkdown(input)

    expect(output).toContain('claim[1]')
    expect(output).not.toContain('another[7]')
  })

  it('does not anchor a citation marker on source-list-like prose without a Sources header', () => {
    const input = 'Claim.[7]\n\n[7] todo'

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('Claim.[7]')
  })

  it('does not anchor a citation marker on a source entry inside fenced code', () => {
    const input = 'Claim.[7]\n\n```\n[7] https://example.com/a\n```'

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('Claim.[7]')
  })

  it('anchors citation markers under a plain Sources: header too', () => {
    const input = 'Claim.[7]\n\nSources:\n\n[7] https://example.com/a'

    const output = preprocessMarkdown(input)

    expect(output).toContain('Claim.[7]')
  })

  it('collects entries only after the last Sources header', () => {
    const input = [
      'Claim one[1] and claim two[7].',
      '',
      '## Sources',
      '',
      '[1] https://example.com/a',
      '',
      '## Sources',
      '',
      '[7] https://example.com/b'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('one[1]')
    expect(output).toContain('two[7]')
  })

  it('demotes title/url blocks wrapped in malformed inline fences', () => {
    const input = [
      '**🚢 TOMORROW (Fajardo, crystal clear cays, pickup avail):**',
      '',
      'Icacos Full-Day Catamaran — 6hr, $140, small group, pickup```',
      'https://www.getyourguide.com/fajardo-l882/from-fajardo-icacos-island-full-day-catamaran-trip-t19891/',
      '```Sail Getaway Luxury Cat (Cordillera Cays, water slide, unlimited rum) — 6hr, $195```',
      'https://www.getyourguide.com/fajardo-l882/icacos-all-inclusive-sailing-catamaran-beach-and-snorkel-t466138/'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    expect(output).toContain('Sail Getaway Luxury Cat')
    expect(output).toContain(
      '<https://www.getyourguide.com/fajardo-l882/from-fajardo-icacos-island-full-day-catamaran-trip-t19891/>'
    )
    expect(output).toContain(
      '<https://www.getyourguide.com/fajardo-l882/icacos-all-inclusive-sailing-catamaran-beach-and-snorkel-t466138/>'
    )
  })

  it('autolinks urls glued to prices and removes orphan fence tails', () => {
    const input = [
      '**🐢 TODAY (from San Juan, no driving):**',
      '',
      'Sea Turtles & Manatees Snorkel + Free Rum — 1.5hr,',
      '~$56```https://www.getyourguide.com/san-juan-puerto-rico-l355/san-juan-snorkel-sea-turtles-manatees-free-video-rum-t879147/ Old San Juan Sunset Cruise w/ Drinks + Hotel Pickup — 1.5hr, ~$99 (drinks, no snorkel)```',
      'https://www.getyourguide.com/en-gb/san-juan-puerto-rico-l355/san-juan-old-san-juan-sunset-cruise-with-drinks-transfer-t405191/'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    // Currency dollar amounts get escaped to `\$` in the preprocessor
    // so they don't get parsed as math delimiters by remark-math (we
    // enable singleDollarTextMath, which would otherwise greedy-match
    // `$56...$99` as one big inline math span). The escape is invisible
    // to the user — `\$` renders as a literal `$` in the final output.
    expect(output).toContain(
      '~\\$56<https://www.getyourguide.com/san-juan-puerto-rico-l355/san-juan-snorkel-sea-turtles-manatees-free-video-rum-t879147/> Old San Juan Sunset Cruise'
    )
    expect(output).toContain(
      '<https://www.getyourguide.com/en-gb/san-juan-puerto-rico-l355/san-juan-old-san-juan-sunset-cruise-with-drinks-transfer-t405191/>'
    )
  })

  it('demotes url-only fenced blocks to clickable markdown links', () => {
    const input = [
      'Sea Turtles & Manatees Snorkel + Free Rum — 1.5hr, ~$56',
      '```',
      'https://www.getyourguide.com/san-juan-puerto-rico-l355/san-juan-snorkel-sea-turtles-manatees-free-video-rum-t879147/',
      '```',
      '',
      'Old San Juan Sunset Cruise w/ Drinks + Hotel Pickup — 1.5hr, ~$99',
      '```',
      'https://www.getyourguide.com/en-gb/san-juan-puerto-rico-l355/san-juan-old-san-juan-sunset-cruise-with-drinks-transfer-t405191/',
      '```'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).not.toContain('```')
    expect(output).toContain(
      '<https://www.getyourguide.com/san-juan-puerto-rico-l355/san-juan-snorkel-sea-turtles-manatees-free-video-rum-t879147/>'
    )
    expect(output).toContain(
      '<https://www.getyourguide.com/en-gb/san-juan-puerto-rico-l355/san-juan-old-san-juan-sunset-cruise-with-drinks-transfer-t405191/>'
    )
  })

  it('does not swallow trailing emphasis asterisks into an autolinked url', () => {
    const input = '**PR opened: https://github.com/NousResearch/hermes-agent/pull/12345**'

    const output = preprocessMarkdown(input)

    // The URL is autolinked WITHOUT the trailing `**` glued into the href,
    // and the bold emphasis run stays intact so it renders as bold + a link.
    expect(output).toContain('<https://github.com/NousResearch/hermes-agent/pull/12345>')
    expect(output).not.toContain('pull/12345**>')
    expect(output).not.toContain('12345*')
  })

  it('stops an autolinked url at mid-string bold markers', () => {
    const input = 'See https://github.com/foo/bar**bold** for details.'

    const output = preprocessMarkdown(input)

    expect(output).toContain('<https://github.com/foo/bar>')
    expect(output).toContain('**bold**')
  })

  it('keeps underscores and tildes inside autolinked url paths', () => {
    const input = 'Docs at https://example.com/a_b/c~d/page'

    const output = preprocessMarkdown(input)

    expect(output).toContain('<https://example.com/a_b/c~d/page>')
  })

  it('does not escape lone tildes inside inline or fenced code', () => {
    const input = ['Use `1~10` as a literal.', '', '```txt', '1~10,11~20', '```'].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('`1~10`')
    expect(output).toContain(['```txt', '1~10,11~20', '```'].join('\n'))
  })

  it('preserves known html tags and autolinks while escaping unknown tags', () => {
    const output = preprocessMarkdown(
      'Use <strong>bold</strong> and visit https://example.com/page, then <span>ok</span> and <unk> text.'
    )

    expect(output).toContain('<strong>bold</strong>')
    expect(output).toContain('<https://example.com/page>')
    expect(output).toContain('<span>ok</span>')
    expect(output).toContain('&lt;unk&gt;')
  })

  it('handles a fenced block larger than V8 spread-argument limit', () => {
    // A single huge code block (e.g. a logged minified bundle) used to throw
    // `RangeError: Maximum call stack size exceeded` via `out.push(...lines)`.
    const body = Array.from({ length: 200_000 }, (_, i) => `line ${i}`).join('\n')
    const input = `\`\`\`js\n${body}\n\`\`\``

    expect(() => preprocessMarkdown(input)).not.toThrow()
  })

  it('keeps $$<digit>$$ display math intact instead of escaping it as currency', () => {
    const output = preprocessMarkdown('$$5x = 10$$')

    expect(output).toContain('$$5x = 10$$')
    expect(output).not.toContain('\\$')
  })

  it('keeps numeric inline math intact instead of escaping it as currency', () => {
    const input = ['- The observed outcome might be $4$', '- Because $4\\in A$, event $A$ occurred'].join('\n')

    expect(preprocessMarkdown(input)).toBe(input)
  })

  it.each(['$4$', '$2/3$', '$5x=10$', '$4xy$', '$10kg$'])('preserves balanced numeric inline math: %s', input => {
    expect(preprocessMarkdown(input)).toBe(input)
  })

  it('does not mistake a numeric formula closer for a later price opener', () => {
    expect(preprocessMarkdown('Probability is $2/3$ and fee is $7.')).toBe('Probability is $2/3$ and fee is \\$7.')
    expect(preprocessMarkdown('$4$ and $10')).toBe('$4$ and \\$10')
  })

  it('keeps escaping currency ranges instead of treating them as inline math', () => {
    expect(preprocessMarkdown('$5-$10')).toBe('\\$5-\\$10')
    expect(preprocessMarkdown('$5 and $x$')).toBe('\\$5 and $x$')
    expect(preprocessMarkdown('Costs $5 + tax; formula is $x$.')).toBe('Costs \\$5 + tax; formula is $x$.')
    expect(preprocessMarkdown('Costs $5 = base rate; formula is $x$.')).toBe('Costs \\$5 = base rate; formula is $x$.')
  })

  it.each([
    ['Costs $5; delta is $-x$.', 'Costs \\$5; delta is $-x$.'],
    ['Costs $5; result is $(x+1)$.', 'Costs \\$5; result is $(x+1)$.'],
    ['Costs $5; set is $[1,2]$.', 'Costs \\$5; set is $[1,2]$.']
  ])('escapes a price before a later complete math span: %s', (input, expected) => {
    expect(preprocessMarkdown(input)).toBe(expected)
  })

  it('keeps the existing currency escaping semantics', () => {
    expect(preprocessMarkdown('$1,299 total')).toBe('\\$1,299 total')
    expect(preprocessMarkdown('already \\$5')).toBe('already \\$5')
    expect(preprocessMarkdown('\\\\$5')).toBe('\\\\\\$5')
  })

  it('escapes a price while preserving numeric math later in the same sentence', () => {
    const input = 'Costs $5; outcome is $4\\in A$.'

    expect(preprocessMarkdown(input)).toBe('Costs \\$5; outcome is $4\\in A$.')
  })

  it('escapes prefixed currency written with a space before the amount', () => {
    // `R$ 12.345` (BRL), `US$ 1,200`, `AU$ 40`: outside the US the symbol
    // carries a letter prefix and a space. Two of them on one line used to
    // pair as an inline math span and render the prose between as an equation.
    expect(preprocessMarkdown('Saldo R$ 1.000 e diferença R$ 200.')).toBe('Saldo R\\$ 1.000 e diferença R\\$ 200.')
    expect(preprocessMarkdown('R$800 mil, dos quais R$ 9.876,54 pagos.')).toBe(
      'R\\$800 mil, dos quais R\\$ 9.876,54 pagos.'
    )
    expect(preprocessMarkdown('US$ 1,200 vs AU$ 40')).toBe('US\\$ 1,200 vs AU\\$ 40')
  })

  it('escapes blank placeholder amounts instead of pairing them as math', () => {
    // #180010: a fill-in blank follows no digit, so both `$` stayed bare and
    // remark-math paired them across the prose between — the dollars vanished
    // and the sentence was typeset as one equation.
    expect(
      preprocessMarkdown('**Materials: $________** listed separately. **Balance: $________** due at completion.')
    ).toBe('**Materials: \\$________** listed separately. **Balance: \\$________** due at completion.')
    // No space after the colon, so remark-math itself pairs these two.
    expect(preprocessMarkdown('**Materials: $________** and **Balance:$________**')).toBe(
      '**Materials: \\$________** and **Balance:\\$________**'
    )
    expect(preprocessMarkdown('> **Materials: $________** and **Balance: $________**')).toBe(
      '> **Materials: \\$________** and **Balance: \\$________**'
    )
    // Adjacent cells: the closing blank follows `|`, so remark-math pairs the
    // two dollars as a formula.
    expect(preprocessMarkdown('|$________|$________|')).toBe('|\\$________|\\$________|')
  })

  it('leaves subscript and display math alone', () => {
    expect(preprocessMarkdown('$x_1$')).toBe('$x_1$')
    expect(preprocessMarkdown('$x_{1}$')).toBe('$x_{1}$')
    expect(preprocessMarkdown('$a_{n}$')).toBe('$a_{n}$')
    expect(preprocessMarkdown('$f_{k}(x)$')).toBe('$f_{k}(x)$')
    expect(preprocessMarkdown('$5 + x$')).toBe('$5 + x$')
    expect(preprocessMarkdown('$_a$')).toBe('$_a$')
    expect(preprocessMarkdown('$$____$$')).toBe('$$____$$')
  })

  it('keeps math on a line that follows one without a closer', () => {
    expect(preprocessMarkdown('Cost: $5\n$4 \\in A$ and __$x$__')).toBe('Cost: \\$5\n$4 \\in A$ and __$x$__')
    expect(preprocessMarkdown('$$y=1$$\n$2/3$ and __$x$__')).toBe('$$y=1$$\n$2/3$ and __$x$__')
  })

  it('never steps over an escaped dollar or a display delimiter', () => {
    expect(preprocessMarkdown('$$a$$ __$x$__')).toBe('$$a$$ __$x$__')
    expect(preprocessMarkdown('\\$5 __$x$__')).toBe('\\$5 __$x$__')
    expect(preprocessMarkdown('|\\$________|$________|')).toBe('|\\$________|\\$________|')
  })

  it('keeps formulas inside underline-bold, whatever their last character', () => {
    // Two or three underscores are emphasis, never a blank amount, so every
    // `$…$` inside `__…__` / `___…___` stays a formula.
    expect(preprocessMarkdown('__$x$__')).toBe('__$x$__')
    expect(preprocessMarkdown('__$5$__')).toBe('__$5$__')
    expect(preprocessMarkdown('__$|x|$__')).toBe('__$|x|$__')
    expect(preprocessMarkdown('__$n!$__')).toBe('__$n!$__')
    expect(preprocessMarkdown('__$5!$__')).toBe('__$5!$__')
    expect(preprocessMarkdown("__$f'$__")).toBe("__$f'$__")
    expect(preprocessMarkdown('__$50\\%$__')).toBe('__$50\\%$__')
    // A later `$…$` must not turn the first closing dollar into a currency.
    expect(preprocessMarkdown('__$5$__ = __$7$__')).toBe('__$5$__ = __$7$__')
    // The formula only has to sit inside the emphasis span, not hug it.
    expect(preprocessMarkdown('__Value is $x$__')).toBe('__Value is $x$__')
    expect(preprocessMarkdown('__Answer: $5$__')).toBe('__Answer: $5$__')
    expect(preprocessMarkdown('__$a$ and $b$__')).toBe('__$a$ and $b$__')
    expect(preprocessMarkdown('__$x_{1}$ and $y$__')).toBe('__$x_{1}$ and $y$__')
    expect(preprocessMarkdown('__The value is\n$x$__')).toBe('__The value is\n$x$__')
    expect(preprocessMarkdown('___$x$___')).toBe('___$x$___')
  })

  it('escapes prefixed and in-prose blank amounts', () => {
    expect(preprocessMarkdown('**Materials: US$________** and **Balance: US$________**')).toBe(
      '**Materials: US\\$________** and **Balance: US\\$________**'
    )
    expect(preprocessMarkdown('Deposit $5, balance US$________, fee $10')).toBe(
      'Deposit \\$5, balance US\\$________, fee \\$10'
    )
    expect(preprocessMarkdown('Deposit $5 and balance US$________')).toBe('Deposit \\$5 and balance US\\$________')
    expect(preprocessMarkdown('Total $5 vs US$________')).toBe('Total \\$5 vs US\\$________')
    // An unmatched opener must not pair with a currency dollar that follows.
    expect(preprocessMarkdown('$HOME and R$ 1.000')).toBe('\\$HOME and R\\$ 1.000')
    expect(preprocessMarkdown('$HOME and US$________')).toBe('\\$HOME and US\\$________')
    expect(preprocessMarkdown('$HOME and $PATH and R$ 1.000')).toBe('\\$HOME and \\$PATH and R\\$ 1.000')
    expect(preprocessMarkdown('$HOME and $PATH and US$________')).toBe(
      '\\$HOME and \\$PATH and US\\$________'
    )
  })

  it('leaves shell variables alone when no currency shares the line', () => {
    expect(preprocessMarkdown('$HOME and $PATH')).toBe('$HOME and $PATH')
  })

  it('keeps numeric math with commas and semicolons', () => {
    expect(preprocessMarkdown('$1, 2, 3$')).toBe('$1, 2, 3$')
    expect(preprocessMarkdown('$0, 1, \\dots, n-1$')).toBe('$0, 1, \\dots, n-1$')
  })

  it('keeps dollars inside URLs, link destinations and Windows paths', () => {
    expect(preprocessMarkdown('See https://graph.example.com/v1.0/users?$filter=enabled (seat costs $5)')).toBe(
      'See <https://graph.example.com/v1.0/users?$filter=enabled> (seat costs \\$5)'
    )
    expect(preprocessMarkdown('https://example.com/?q=$____&b=1')).toBe('<https://example.com/?q=$____&b=1>')
    expect(preprocessMarkdown('[a](/repo/$dir/a.txt) costs $5')).toBe(
      '[a](#preview/%2Frepo%2F%24dir%2Fa.txt) costs \\$5'
    )
    expect(preprocessMarkdown('[a](/repo/$____/a.txt)')).toBe('[a](#preview/%2Frepo%2F%24____%2Fa.txt)')
    expect(preprocessMarkdown('[See $HOME](https://example.com) and US$________')).toBe(
      '[See \\$HOME](https://example.com) and US\\$________'
    )
    // An unclosed label is prose, not a destination.
    expect(preprocessMarkdown('[draft: $HOME and US$________')).toBe('[draft: \\$HOME and US\\$________')
    expect(preprocessMarkdown('$env:LOCALAPPDATA\\.hermes costs $5')).toBe(
      '$env:LOCALAPPDATA\\\\.hermes costs \\$5'
    )
  })

  it('copies indented code verbatim but still escapes nested list prose', () => {
    expect(preprocessMarkdown('    SELECT $__interval, US$____')).toBe('    SELECT $__interval, US$____')
    expect(preprocessMarkdown('- Outer\n    - $HOME and US$________')).toBe(
      '- Outer\n    - \\$HOME and US\\$________'
    )
  })

  it('renders a formula before a count as math, not a currency prefix', () => {
    expect(preprocessMarkdown('Repeat $x$ 2 times')).toBe('Repeat $x$ 2 times')
    expect(preprocessMarkdown('Repeat $a + x$ 2 times')).toBe('Repeat $a + x$ 2 times')
  })

  it('leaves Grafana-style identifiers alone', () => {
    const url = preprocessMarkdown('https://example.com/?q=$__interval')

    expect(url).toContain('$__interval')
    expect(url).not.toContain('\\$')
    expect(preprocessMarkdown('    WHERE $__timeFilter(t)')).toBe('    WHERE $__timeFilter(t)')
  })

  // Prices and shell variables stay text and real math stays math, read from
  // the parsed tree (preprocess + the chat's math parser).
  it.each<[string, string[]]>([
    ['Probability is $2/3$ and fee is $7.', ['2/3']],
    ['$4$ and $10', ['4']],
    ['$5-$10', []],
    ['$5 and $x$', ['x']],
    ['Costs $5 + tax; formula is $x$.', ['x']],
    ['Costs $5 = base rate; formula is $x$.', ['x']],
    ['Costs $5; delta is $-x$.', ['-x']],
    ['Costs $5; result is $(x+1)$.', ['(x+1)']],
    ['Costs $5; set is $[1,2]$.', ['[1,2]']],
    ['$1,299 total', []],
    ['already \\$5', []],
    ['Costs $5; outcome is $4\\in A$.', ['4\\in A']],
    ['Saldo R$ 1.000 e diferença R$ 200.', []],
    ['R$800 mil, dos quais R$ 9.876,54 pagos.', []],
    ['US$ 1,200 vs AU$ 40', []],
    ['**Materials: $________** and **Balance:$________**', []],
    ['|$________|$________|', []],
    ['$x_1$', ['x_1']],
    ['$x_{1}$', ['x_{1}']],
    ['$a_{n}$', ['a_{n}']],
    ['$f_{k}(x)$', ['f_{k}(x)']],
    ['$5 + x$', ['5 + x']],
    ['$_a$', ['_a']],
    ['$1, 2, 3$', ['1, 2, 3']],
    ['$0, 1, \\dots, n-1$', ['0, 1, \\dots, n-1']],
    ['Cost: $5\n$4 \\in A$ and __$x$__', ['4 \\in A', 'x']],
    ['$$y=1$$\n$2/3$ and __$x$__', ['y=1', '2/3', 'x']],
    ['$$a$$ __$x$__', ['a', 'x']],
    ['\\$5 __$x$__', ['x']],
    ['|\\$________|$________|', []],
    ['Deposit $5 and balance US$________', []],
    ['Total $5 vs US$________', []],
    ['$HOME and R$ 1.000', []],
    ['$HOME and US$________', []],
    ['__$x$__', ['x']],
    ['__$5$__', ['5']],
    ['__$5$__ = __$7$__', ['5', '7']],
    ['__$|x|$__', ['|x|']],
    ['__$n!$__', ['n!']],
    ['__$5!$__', ['5!']],
    ["__$f'$__", ["f'"]],
    ['__$50\\%$__', ['50\\%']],
    ['__Value is $x$__', ['x']],
    ['__Answer: $5$__', ['5']],
    ['__$a$ and $b$__', ['a', 'b']],
    ['__$x_{1}$ and $y$__', ['x_{1}', 'y']],
    ['__The value is\n$x$__', ['x']],
    ['[See $HOME](https://example.com) and US$________', []],
    ['[draft: $HOME and US$________', []],
    ['- Outer\n    - $HOME and US$________', []],
    ['https://example.com/?q=$____&b=1', []],
    ['[a](/repo/$____/a.txt)', []],
    ['___$x$___', ['x']],
    ['$HOME and $PATH and R$ 1.000', []],
    ['$HOME and $PATH and US$________', []],
    ['**$x$**', ['x']],
    ['**Materials: US$________** and **Balance: US$________**', []],
    ['Deposit $5, balance US$________, fee $10', []],
    ['https://example.com/?q=$__interval', []],
    ['    WHERE $__timeFilter(t)', []],
    ['$HOME and $PATH', []],
    ['Repeat $x$ 2 times', ['x']],
    ['Repeat $a + x$ 2 times', ['a + x']],
    ['See https://graph.example.com/v1.0/users?$filter=enabled (seat costs $5)', []],
    ['[a](/repo/$dir/a.txt) costs $5', []],
    ['$env:LOCALAPPDATA\\.hermes costs $5', []],
    ['    SELECT $__interval, US$____', []],
    ['between 5$ and 10$ each', []],
    ['Price is $5 per seat, or $ 4 per seat billed yearly', []],
    ['- $5\n- **$x$2**', []],
    ['| a | b |\n| - | - |\n| $5 | **$x$2** |', []],
    ['| $5 per seat, **$x$2** promo |\n| - |', []],
    ['صرف 259.70$ خلال 7 أيام، والبيعة 21.64$', []]
  ])('renders %j with inline math %j and every other dollar as text', (input, math) => {
    expect(renderedInlineMath(preprocessMarkdown(input))).toEqual(math)
  })

  it('leaves dollars inside inline code spans exactly as written', () => {
    const input = "the carrier's `$260.02` invoice is `$185.73` weight charge plus `$74.29` fuel"

    expect(preprocessMarkdown(input)).toBe(input)
  })

  it('leaves spaced inline math alone — a space-then-digit is only currency after a letter', () => {
    expect(preprocessMarkdown('valor $ 2 + 2 $ fim')).toBe('valor $ 2 + 2 $ fim')
  })

  it('normalizes multiline bracket display math with delimiter-only lines', () => {
    const input = [
      'Correct.',
      '',
      'Both paths reach the same intersection:',
      '',
      '\\[',
      'P(B)\\cdot P(A\\mid B)',
      '=',
      'P(A)\\cdot P(B\\mid A)',
      '\\]',
      '',
      'Now isolate $P(A\\mid B)$.'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('$$\nP(B)\\cdot P(A\\mid B)\n=\nP(A)\\cdot P(B\\mid A)\n$$')
    expect(output).not.toContain('$$P(B)')
  })

  it('keeps display math inside its markdown container', () => {
    const listInput = ['- \\[', '  P(A)', '  =', '  P(B)', '  \\]'].join('\n')
    const listOutput = ['- $$', '  P(A)', '  =', '  P(B)', '  $$'].join('\n')

    expect(preprocessMarkdown(listInput)).toBe(listOutput)
    expect(preprocessMarkdown(['> \\[', '> P(A)', '>  \\]'].join('\n'))).toBe(['> $$', '> P(A)', '>  $$'].join('\n'))
  })

  it('rewrites double-backslash bracket math to dollar delimiters', () => {
    const output = preprocessMarkdown('\\\\(x^2\\\\)')

    expect(output).toContain('$x^2$')
  })

  it('rewrites [/math] and [/inline] tag pairs to dollar delimiters', () => {
    expect(preprocessMarkdown('[/math]a+b[/math]')).toContain('$$a+b$$')
    expect(preprocessMarkdown('[/inline]x[/inline]')).toContain('$x$')
  })

  it('moves hugging $$ delimiters of multiline display math onto their own lines', () => {
    const input = [
      '$$\\begin{aligned}',
      '\\nabla \\cdot \\mathbf{E} &= \\frac{\\rho}{\\varepsilon_0} \\\\',
      '\\nabla \\cdot \\mathbf{B} &= 0',
      '\\end{aligned}$$'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toBe(
      [
        '$$',
        '\\begin{aligned}',
        '\\nabla \\cdot \\mathbf{E} &= \\frac{\\rho}{\\varepsilon_0} \\\\',
        '\\nabla \\cdot \\mathbf{B} &= 0',
        '\\end{aligned}',
        '$$'
      ].join('\n')
    )
  })

  it('keeps hugging display math inside its markdown container', () => {
    const input = ['> $$\\begin{aligned}', '> a &= b', '> \\end{aligned}$$'].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toBe(['> $$', '> \\begin{aligned}', '> a &= b', '> \\end{aligned}', '> $$'].join('\n'))
  })

  it('splits the hugging $$ form that the bracket rewrite itself produces', () => {
    const input = ['\\[\\begin{aligned}', 'a &= b', '\\end{aligned}\\]'].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toBe(['$$', '\\begin{aligned}', 'a &= b', '\\end{aligned}', '$$'].join('\n'))
  })

  it('keeps CRLF line endings consistent when splitting hugging delimiters', () => {
    const input = '$$\\begin{aligned}\r\na &= b\r\n\\end{aligned}$$'

    expect(preprocessMarkdown(input)).toBe('$$\r\n\\begin{aligned}\r\na &= b\r\n\\end{aligned}\r\n$$')
  })

  it('leaves single-line display math alone', () => {
    expect(preprocessMarkdown('$$x^2 + y^2 = r^2$$')).toBe('$$x^2 + y^2 = r^2$$')
  })

  it('leaves a multiline $$ block that sits wholly inside one inline code span alone', () => {
    const input = '`$$a\nb$$`'

    expect(preprocessMarkdown(input)).toBe(input)
  })

  it('keeps a radical index inside inline math', () => {
    expect(preprocessMarkdown('$\\sqrt[3]{8}$')).toBe('$\\sqrt[3]{8}$')
  })

  it('keeps a radical index inside display math', () => {
    expect(preprocessMarkdown('$$\\sqrt[3]{8}$$')).toBe('$$\\sqrt[3]{8}$$')
  })

  it('keeps a radical index inside a multiline display block', () => {
    const input = ['$$', '\\sqrt[3]{8} + \\sqrt[4]{16}', '$$'].join('\n')

    expect(preprocessMarkdown(input)).toBe(input)
  })

  it('keeps a radical index in math that arrived as bracket delimiters', () => {
    expect(preprocessMarkdown('\\(\\sqrt[3]{8}\\)')).toContain('$\\sqrt[3]{8}$')
  })

  it('still strips a citation marker in prose that also contains math', () => {
    const output = preprocessMarkdown('Per the paper[2], $\\sqrt[3]{8}$ is 2.')

    expect(output).toBe('Per the paper, $\\sqrt[3]{8}$ is 2.')
  })

  // #103546: a bare `$identifier` twice in CJK prose is not math. The escape
  // fires on the OPENING `$` of a span whose body carries East Asian script or
  // punctuation, so remark-math reads it as a literal dollar and the sentence
  // renders as prose with recoverable copy-out.
  it('does not pair two bare dollars around CJK prose as inline math (#103546)', () => {
    const input =
      '...的经典嫌疑是 **$connection 被别的写者整包覆盖**（丢了 `isFullscreen` 字段）...搜 `$connection` 的所有写者：'

    const output = preprocessMarkdown(input)

    expect(output).toContain('\\$connection 被别的写者整包覆盖')
    // The backticked `$connection` is untouched — inline code stays code.
    expect(output).toContain('`$connection`')
  })

  it('escapes the opening dollar when both identifiers are bare in CJK prose (#103546)', () => {
    const output = preprocessMarkdown('搜 $connection 的所有写者，再搜 $session 的读者')

    expect(output).toContain('\\$connection')
  })

  it('escapes a span whose body is fullwidth punctuation plus Latin (#103546)', () => {
    const output = preprocessMarkdown('值 $foo（bar）$ 已确认')

    expect(output).toContain('\\$foo（bar）$')
  })

  it('keeps every real inline math span when CJK prose separates them (#123163)', () => {
    expect(preprocessMarkdown('$E = mc^2$ 代入 $x$ 求解')).toBe('$E = mc^2$ 代入 $x$ 求解')
    expect(preprocessMarkdown('$a$ 与 $b$ 之间的说明')).toBe('$a$ 与 $b$ 之间的说明')
    expect(preprocessMarkdown('$a$ 甲 $b$ 乙 $c$ 丙')).toBe('$a$ 甲 $b$ 乙 $c$ 丙')
    // Backslash commands are real math too; the closer must not be re-opened.
    expect(preprocessMarkdown('根据 $\\alpha$ 和 $\\beta$ 计算')).toBe('根据 $\\alpha$ 和 $\\beta$ 计算')
  })

  it('still escapes a CJK variable inside one equation and keeps the next span (#103546)', () => {
    expect(preprocessMarkdown('$x = 变量$ 与 $y$')).toBe('\\$x = 变量\\$ 与 $y$')
  })

  it('leaves real inline math adjacent to CJK untouched (#103546)', () => {
    const output = preprocessMarkdown('其中 $\\alpha = 1$，所以')

    expect(output).toContain('$\\alpha = 1$')
    expect(output).not.toContain('\\$\\alpha')
  })

  it('leaves display math in CJK prose untouched (#103546)', () => {
    const output = preprocessMarkdown('公式 $$E = mc^2$$ 成立')

    expect(output).toContain('$$E = mc^2$$')
  })

  it('shields inline math closed after an escaped backslash', () => {
    // #92371: in `$x[2]\\$` the `\\` is an escaped backslash (a literal
    // backslash, valid TeX), so the final `$` really closes the span. A
    // one-character lookbehind on the closer saw the backslash and refused
    // to shield, letting the prose citation-marker rewrite eat `[2]`.
    const output = preprocessMarkdown(String.raw`Per the paper, $x[2]\\$ is the value.`)

    expect(output).toBe(String.raw`Per the paper, $x[2]\\$ is the value.`)

    // Minimal shape: the span containing only a+escaped-backslash.
    expect(preprocessMarkdown(String.raw`$a\\$ plain`)).toBe(String.raw`$a\\$ plain`)
  })

  it('still escapes bare currency dollars next to an escaped-backslash span', () => {
    // The fix must not widen the math branch into currency: an escaped `\$`
    // stays a price opener, an escaped `\\` stays a literal backslash.
    expect(preprocessMarkdown(String.raw`costs \$5 and $a\\$ ok`)).toBe(String.raw`costs \$5 and $a\\$ ok`)
  })
})
