import { parseMarkdownIntoBlocks } from '@assistant-ui/react-streamdown'
import type * as ReactStreamdown from '@assistant-ui/react-streamdown'
import { unified } from 'unified'
import { describe, expect, it, vi } from 'vitest'

vi.mock('@assistant-ui/react-streamdown', async importActual => {
  const actual = await importActual<typeof ReactStreamdown>()

  return { ...actual, parseMarkdownIntoBlocks: vi.fn(actual.parseMarkdownIntoBlocks) }
})

import { parseMarkdownIntoBlocksCached, referenceBlocks, referenceParser, splitFaithfully } from './markdown-blocks'

// The contract: streaming through the cached splitter (one call per growing
// prefix, exactly how Streamdown calls it per flush) must produce, at every
// step, the same blocks as a fresh full lex of that prefix. Byte equality —
// a divergence would change what the memoized block renderer paints.

const CORPUS = `# Heading

Intro paragraph with **bold**, [a link](https://example.com), \`inline\` and $x^2$ math.

- list item one
- list item two
  - nested item

1. ordered a

2. loose ordered b

\`\`\`python
def f(x):
    return x * 2  # comment with \`\`\` inside string? no — fence chars below
\`\`\`

A paragraph that will be followed by a setext underline
===

| col a | col b |
|---|---|
| 1 | 2 |
| 3 | 4 |

> blockquote line one
> blockquote line two
with a lazy continuation line

<div class="raw">
html block content
</div>

$$
\\int_0^1 x\\,dx = \\tfrac12
$$

Final paragraph after everything, long enough to stream in pieces so the tail
block keeps getting reinterpreted while earlier blocks stay settled.
`

// Deterministic PRNG so failures reproduce.
function mulberry32(seed: number) {
  let a = seed

  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Push the text past the cache MIN_LENGTH thresholds so the incremental
// path actually engages.
const LONG_CORPUS = Array.from({ length: 6 }, () => CORPUS).join('\n')

describe('parseMarkdownIntoBlocksCached', () => {
  it('matches a full lex at every random streaming cut (property)', () => {
    for (let seed = 1; seed <= 5; seed++) {
      const rand = mulberry32(seed)
      let cursor = 0

      while (cursor < LONG_CORPUS.length) {
        cursor = Math.min(LONG_CORPUS.length, cursor + 1 + Math.floor(rand() * 120))
        const prefix = LONG_CORPUS.slice(0, cursor)

        expect(parseMarkdownIntoBlocksCached(prefix)).toEqual(parseMarkdownIntoBlocks(prefix))
      }
    }
  })

  it('matches a full lex when streaming token-by-token through a fence boundary', () => {
    const base = `${'settled paragraph one.\n\n'.repeat(100)}opening a fence now:\n`
    const tail = '```js\nconst a = 1\nconst b = 2\n```\n\nafter the fence\n'

    for (let i = 1; i <= tail.length; i++) {
      const text = base + tail.slice(0, i)

      expect(parseMarkdownIntoBlocksCached(text)).toEqual(parseMarkdownIntoBlocks(text))
    }
  })

  // Everything that decides whether an appended line ends an open fence. The
  // cached split is compared with a full lex after every character.
  const FENCE_TAILS: Record<string, string> = {
    'a closing line written one character at a time': '```ts\nconst a = 1\n```\n\nafter **it**\n',
    'a closer longer than the opener': '```\ncode\n`````  \nafter\n',
    'a shorter run and a run with trailing text': '````md\n```js\nx\n```\n```` not closed\n````\nafter\n',
    'a closer indented three and then four columns': '```\ncode\n    ```\n   ```\nafter\n',
    'the other fence character': '~~~~\n```\n~~~\n````\n~~~~\nafter\n',
    'an info string that a later backtick disqualifies': '```ts`x\nprose\n```\nreal fence\n```\n',
    'setext and rule lines inside code': '```\ntitle\n===\nother\n---\n- - -\n',
    'math, HTML and list markers inside code': '```\n$$\nx\n<div>\n- item\n\n\n1. item\n',
    'footnote shapes inside code': '```\na[^1]\n[^1]: note\nmore\n```\nafter\n',
    'link definitions inside and after code': '```\n[a]: http://x\n```\n\n[a]: http://y\n\nend\n',
    'CRLF lines': '```\r\none\r\ntwo\r\n```\r\nafter\r\n',
    'a second fence right after the first': '```\na\n```\n```\nb\n```\n',
    'a fence in a list and in a quote': '- ```\n  a\n  ```\n\n> ```\n> b\n\nafter\n'
  }

  it.each(Object.entries(FENCE_TAILS))('matches a full lex through %s', (_name, tail) => {
    // As the first block, after one line, and deep in a reply. A reply with a
    // footnote is one block to a full lex; the append cache keeps its settled
    // blocks apart, so those start at the first block. A reply with a link
    // definition keeps its blocks (`referenceBlocks` resolves references
    // across them), so its full lex is the module's own full split.
    const footnote = /\[\^/.test(tail)
    const definition = !footnote && /\]:/.test(tail)
    const fullLex = definition ? splitFaithfully : parseMarkdownIntoBlocks
    const leads = footnote ? [''] : ['', 'Intro line.\n\n', 'settled paragraph one.\n\n'.repeat(3)]

    for (const lead of leads) {
      const code = tail.startsWith('```\n') || tail.startsWith('~~~') ? 'filler line of code\n'.repeat(120) : ''
      const open = tail.indexOf('\n') + 1
      const long = `${lead || 'x\n\n'.repeat(code ? 0 : 700)}${tail.slice(0, open)}${code}`

      for (let end = 0; end <= tail.length - open; end += 1) {
        const text = long + tail.slice(open, open + end)

        expect(parseMarkdownIntoBlocksCached(text)).toEqual(fullLex(text))
      }

      if (definition) {
        // The library alone would keep the whole reply as one block.
        const whole = long + tail.slice(open)

        expect(parseMarkdownIntoBlocks(whole)).toHaveLength(1)
        expect(splitFaithfully(whole).length).toBeGreaterThan(1)
        expect(splitFaithfully(whole).join('')).toBe(whole)
      }
    }
  })

  it('does not lex again while an open fence only grows, and does when it closes', () => {
    const lex = vi.mocked(parseMarkdownIntoBlocks)
    let text = `One growing file:\n\n\`\`\`ts\n${'const a = 1\n'.repeat(300)}`
    parseMarkdownIntoBlocksCached(text)
    lex.mockClear()

    for (let line = 0; line < 50; line += 1) {
      text += `const line${line} = \`tick\`\n`
      const blocks = parseMarkdownIntoBlocksCached(text)

      expect(blocks).toHaveLength(2)
      expect(blocks.join('')).toBe(text)
    }

    expect(lex).not.toHaveBeenCalled()

    text += '```\n\nDone.'
    expect(parseMarkdownIntoBlocksCached(text).at(-1)).toBe('Done.')
    expect(lex).toHaveBeenCalled()
  })

  it('reconstructs the input exactly (join property the offsets rely on)', () => {
    const blocks = parseMarkdownIntoBlocksCached(LONG_CORPUS)

    expect(blocks.join('')).toBe(LONG_CORPUS)
  })

  it('keeps one streamed prefix per lineage, not every prefix (memory bound)', () => {
    // Each flush is a new full-length string; retaining all of them in the
    // exact LRU held ~256 x N bytes per stream. The live tip keeps its array
    // identity (Streamdown re-renders against it); superseded prefixes go.
    const base = `retention ${LONG_CORPUS}`
    const first = parseMarkdownIntoBlocksCached(base)
    const tip = `${base}\n\nnext paragraph`
    const tipBlocks = parseMarkdownIntoBlocksCached(tip)

    expect(parseMarkdownIntoBlocksCached(tip)).toBe(tipBlocks)
    const again = parseMarkdownIntoBlocksCached(base)
    expect(again).not.toBe(first)
    expect(again).toEqual(first)
  })

  it.each([false, true])('keeps a settled parse when another message extends it (streamed: %s)', streamed => {
    const text = `shared settled ${streamed}\n\n${LONG_CORPUS}`
    const first = parseMarkdownIntoBlocksCached(text, streamed)

    expect(parseMarkdownIntoBlocksCached(text, false)).toBe(first)
    const longer = `${text}\n\nAnother message continues.`
    const tip = parseMarkdownIntoBlocksCached(longer)

    expect(tip).toEqual(parseMarkdownIntoBlocks(longer))
    expect(parseMarkdownIntoBlocksCached(longer)).toBe(tip)
    expect(parseMarkdownIntoBlocksCached(text, false)).toBe(first)
  })

  it('still evicts settled entries from the bounded exact LRU', () => {
    const text = 'old settled entry'
    const first = parseMarkdownIntoBlocksCached(text, false)

    for (let i = 0; i < 256; i++) {
      parseMarkdownIntoBlocksCached(`new settled entry ${i}`, false)
    }

    const again = parseMarkdownIntoBlocksCached(text, false)
    expect(again).not.toBe(first)
    expect(again).toEqual(first)
  })

  it('falls back to a full lex for non-append rewrites (edit / branch swap)', () => {
    const grown = `${LONG_CORPUS}\n\nappended tail paragraph`
    parseMarkdownIntoBlocksCached(grown)

    // A REWRITE that shares no prefix lineage must still be correct.
    const rewritten = `completely different start\n\n${LONG_CORPUS.slice(500)}`

    expect(parseMarkdownIntoBlocksCached(rewritten)).toEqual(parseMarkdownIntoBlocks(rewritten))
  })

  it('matches a full lex when a trailing setext underline merges the previous block (regression)', () => {
    // A trailing `-`/`=` line is a setext underline of the block ABOVE it, so
    // appending to it can retroactively merge the previous parse's LAST TWO
    // blocks into one. Cached `"…#e\n5\n-"` lexes to [ …, "#e\n", "5\n-" ], but
    // grown to `"…#e\n5\n-p2=kj:c"` collapses `#e`/`5\n-` into one block. The
    // old boundary dropped only the single last content block, so it reused a
    // `"#e\n"` block that no longer exists. `blocks.join('') === text` still
    // holds for the wrong split, so the reconstruction guard cannot catch it.
    // The settled prefix pushes the text past the append-cache threshold so
    // the incremental path actually engages.
    const settled = 'settled line paragraph text.\n\n'.repeat(80)
    const prev = `${settled}#e\n5\n-`
    const grown = `${prev}p2=kj:c`

    // Seed the append cache with `prev`, then grow it — the exact two-call
    // sequence a streaming flush produces.
    parseMarkdownIntoBlocksCached(prev)

    expect(parseMarkdownIntoBlocksCached(grown)).toEqual(parseMarkdownIntoBlocks(grown))
  })

  // 12 seeds × 500 growing prefixes is ~6000 full+cached lexes; it first trips
  // the pre-fix boundary at seed 11 / step 257, so the workload can't shrink
  // without gutting the guard. The work is bounded but exceeds one test's 5s
  // default budget, so raise the timeout rather than weaken the coverage.
  it('matches a full lex at every char-level streaming cut over noisy markdown (property fuzz)', () => {
    // Character-level append fuzz over the markdown control alphabet — the
    // harness that surfaced the setext-underline merge above. Growing a single
    // lineage one small chunk at a time keeps `startsWith` lineage intact so
    // the incremental path runs on nearly every step; each prefix must
    // deep-equal a fresh full lex.
    const alphabet = '\n `#*-_>[]()|~:=abcdefghijklmnopqrstuvwxyz0123456789'

    for (let seed = 1; seed <= 12; seed++) {
      const rand = mulberry32(seed)
      // Seed past the append-cache threshold so the incremental path engages.
      let text = `seed ${seed}\n\n`.repeat(180)

      for (let step = 0; step < 500; step++) {
        const n = 1 + Math.floor(rand() * 24)
        let chunk = ''

        for (let j = 0; j < n; j++) {
          chunk += alphabet[Math.floor(rand() * alphabet.length)]
        }

        text += chunk

        expect(parseMarkdownIntoBlocksCached(text)).toEqual(parseMarkdownIntoBlocks(text))
      }
    }
  }, 30_000)

  it('falls back to the raw text block when the lexer throws instead of crashing the thread (#80621)', () => {
    // The cached splitter feeds the whole transcript renderer; an unhandled
    // lexer throw would unwind through MessageRenderBoundary to the root
    // boundary and blank every message. Spy on String.prototype.split (which
    // the lexer uses) to force a throw, and assert the fallback keeps the text
    // visible as one raw block.
    const splitSpy = vi.spyOn(String.prototype, 'split').mockImplementation(() => {
      throw new Error('boom')
    })

    try {
      const text = 'The proof is at `/tmp/render-proof.png` and it looks good.'

      expect(parseMarkdownIntoBlocksCached(text)).toEqual([text])
    } finally {
      splitSpy.mockRestore()
    }
  })
})

describe('referenceBlocks', () => {
  it('keeps encoded labels distinct and uses the first definition even inside a quote', () => {
    const refs = '[manual][A&B] and [other][A&amp;B]'
    const defs = '[A&amp;B]: https://example.org/one\n[A&B]: https://example.org/two'
    const [block] = referenceBlocks([refs, defs])
    expect(block.toLowerCase()).toContain('[a&b]: <https://example.org/two>')
    expect(block.toLowerCase()).toContain('[a&amp;b]: <https://example.org/one>')
    const duplicate = ['[3]: https://example.org/a\n\n', '> [manual][3]\n>\n> [3]: https://example.org/b']
    expect(referenceBlocks(duplicate)).toEqual([duplicate.join('')])
  })

  it('never reuses normalized block offsets in a growing CRLF reply', () => {
    const initial = 'Long CRLF block.\r\n\r\n'.repeat(140) + 'Tail\r\n\r\nBody.'
    parseMarkdownIntoBlocksCached(initial)
    expect(parseMarkdownIntoBlocksCached(`${initial}[1]`)).toEqual(parseMarkdownIntoBlocks(`${initial}[1]`))
  })

  it('appends only the definitions a block uses, keeping the raw split and identities intact', () => {
    const text = [
      'Read the [manual][3] and [Guide].',
      '',
      'Untouched `[3]` and [unknown].',
      '',
      '[3]: https://example.net/manual "The manual"',
      '[guide]: <https://example.net/a b>',
      '[spare]: https://example.net/spare',
      ''
    ].join('\n')

    const raw = parseMarkdownIntoBlocksCached(text, false)
    const rawCopy = [...raw]
    const blocks = referenceBlocks(raw)

    // The raw split is not mutated and still reconstructs the text.
    expect(raw).toEqual(rawCopy)
    expect(raw.join('')).toBe(text)
    expect(blocks).toHaveLength(raw.length)
    expect(blocks[0]).toBe(
      `${raw[0].trimEnd()}\n\n[3]: <https://example.net/manual> "The manual"\n[guide]: <https://example.net/a b>\n`
    )
    expect(blocks.slice(1)).toEqual(raw.slice(1))
    // Same raw array → same decorated array (Streamdown's block memos).
    expect(referenceBlocks(parseMarkdownIntoBlocksCached(text, false))).toBe(blocks)

    // No borrowing at all hands back the raw array itself.
    const plain = parseMarkdownIntoBlocksCached('One [x].\n\n```\n[x]: https://example.net/code\n```\n', false)

    expect(referenceBlocks(plain)).toBe(plain)
  })

  it('reuses settled borrowing blocks across streaming ticks at any message length (#170322)', () => {
    const parse = vi.spyOn(Object.getPrototypeOf(unified()), 'parse')

    try {
      for (const count of [200, 600, 1200]) {
        let prefix = ''

        for (let index = 0; index < count; index += 1) {
          prefix += `P${count}-${index} on [the manual][m] ${'lorem '.repeat(30)}\n\n`
        }

        prefix += '[m]: https://manual.test\n\n'
        referenceBlocks(parseMarkdownIntoBlocksCached(prefix))
        parse.mockClear()

        for (let tick = 1; tick <= 5; tick += 1) {
          const blocks = referenceBlocks(parseMarkdownIntoBlocksCached(`${prefix}Tail ${'word '.repeat(tick * 5)}`))

          expect(blocks.find(block => block.startsWith(`P${count}-${count - 1} `))).toContain(
            '[m]: <https://manual.test>'
          )
        }

        // A tick re-checks only the blocks the append touched, never all N.
        expect(parse.mock.calls.length).toBeLessThanOrEqual(5 * 3)
      }
    } finally {
      parse.mockRestore()
    }
  })

  it('matches labels like the renderer: only ASCII whitespace folds, so NBSP labels stay distinct (#170322)', () => {
    // What each borrowing block's own parse resolves, via the renderer's parser.
    const resolved = (block: string) => {
      const urls = new Map<string, string>()
      const refs: string[] = []
      const visit = (node: { children?: unknown[]; identifier?: string; type: string; url?: string }) => {
        if (node.type === 'definition' && !urls.has(node.identifier!)) {
          urls.set(node.identifier!, node.url!)
        }

        if (node.type === 'linkReference') {
          refs.push(node.identifier!)
        }

        node.children?.forEach(child => visit(child as typeof node))
      }

      visit(referenceParser.parse(block))

      return refs.map(id => urls.get(id))
    }

    const cases: [string, string[]][] = [
      ['[x][a\u00a0b]', ['[a\u00a0b]: https://nbsp.test']],
      ['[x][a\u00a0b] [y][a b] [z][A \t B]', ['[a b]: https://space.test', '[a\u00a0b]: https://nbsp.test']],
      ['[x][\u00a0a] [y][a] [z][ a ]', ['[a]: https://plain.test', '[\u00a0a]: https://nbsp.test']]
    ]

    const expected = [
      ['https://nbsp.test'],
      ['https://nbsp.test', 'https://space.test', 'https://space.test'],
      ['https://nbsp.test', 'https://plain.test', 'https://plain.test']
    ]

    cases.forEach(([body, defs], index) => {
      const text = `${body}\n\n${defs.join('\n')}\n`
      const raw = parseMarkdownIntoBlocksCached(text, false)
      const blocks = referenceBlocks(raw)

      // The splitter's `\s` folding must not drop the distinct NBSP definition.
      expect(raw.join('')).toBe(text)
      expect(resolved(blocks[0])).toEqual(expected[index])
      expect(referenceBlocks(raw)).toBe(blocks)
    })
  })

  it('resolves every reference a whole-reply parse resolves, block by block, while a reply streams', () => {
    type Node = { children?: Node[]; identifier?: string; type: string; url?: string }
    // Each link reference's URL as one Markdown document resolves it, in order.
    const resolvedUrls = (doc: string): (string | undefined)[] => {
      const urls = new Map<string, string>()
      const refs: string[] = []
      const visit = (node: Node) => {
        if (node.type === 'definition' && !urls.has(node.identifier!)) {
          urls.set(node.identifier!, node.url!)
        }
        if (node.type === 'linkReference') {
          refs.push(node.identifier!)
        }
        node.children?.forEach(visit)
      }

      visit(referenceParser.parse(doc) as Node)

      return refs.map(id => urls.get(id))
    }

    const reply = [
      'Intro cites the [manual][m] and [Guide].',
      '',
      '- a list item reads [the spec][s]',
      '- [q]: https://in-list.test',
      '',
      '> quoted [manual][m] and [q]',
      '>',
      '> [g2]: https://in-quote.test',
      '',
      '```',
      '[m]: https://not-a-definition.test',
      '```',
      '',
      '[m]: https://manual.test "Manual"',
      '[guide]: <https://guide.test/a b>',
      '',
      'After the definitions, [manual][m] again and [g2].',
      '',
      '[s]:',
      '  https://spec.test',
      ''
    ].join('\n')

    for (let end = reply.indexOf('[m]: https://manual'); end <= reply.length; end += 7) {
      const text = reply.slice(0, end)
      const raw = parseMarkdownIntoBlocksCached(text)
      const rendered = referenceBlocks(raw).flatMap(resolvedUrls)

      expect(raw.join('')).toBe(text)
      expect(rendered).toEqual(resolvedUrls(text))
    }

    // The split is real: the settled reply is not one block.
    expect(parseMarkdownIntoBlocksCached(reply, false).length).toBeGreaterThan(4)
  })

  it('resolves reference labels that wrap inside a blockquote, streaming and settled (#170322)', () => {
    type Node = { children?: Node[]; identifier?: string; type: string; url?: string }
    // Each link reference's URL as one Markdown document resolves it, in order.
    const resolvedUrls = (doc: string): (string | undefined)[] => {
      const urls = new Map<string, string>()
      const refs: string[] = []
      const visit = (node: Node) => {
        if (node.type === 'definition' && !urls.has(node.identifier!)) {
          urls.set(node.identifier!, node.url!)
        }
        if (node.type === 'linkReference') {
          refs.push(node.identifier!)
        }
        node.children?.forEach(visit)
      }

      visit(referenceParser.parse(doc) as Node)

      return refs.map(id => urls.get(id))
    }

    const definition = '\n\n[user guide]: https://example.org\n'

    const replies = [
      '> See [manual][user\n> guide].',
      '> See [manual][user\n>guide].',
      '> > See [manual][user\n> > guide].',
      '> - See [manual][user\n>   guide].',
      '- > See [manual][user\n  > guide].',
      '> See [manual][user\n>\tguide] and [user\n>  guide].',
      '> See [manual][user\nguide].'
    ].map(body => body + definition)

    replies.push('> See [manual][user\r\n> guide].\r\n\r\n[user guide]: https://example.org\r\n')

    for (const reply of replies) {
      // The whole-document parser links the wrapped label (positive control).
      expect(resolvedUrls(reply)).toContain('https://example.org')

      for (let end = reply.indexOf('[user guide]:'); end <= reply.length; end += 3) {
        const text = reply.slice(0, end)
        const streaming = parseMarkdownIntoBlocksCached(text)

        expect(referenceBlocks(streaming).flatMap(resolvedUrls)).toEqual(resolvedUrls(text))
      }

      const settled = parseMarkdownIntoBlocksCached(reply, false)

      // The definition lives in another block, so only borrowing can link it.
      expect(settled.length).toBeGreaterThan(1)
      expect(referenceBlocks(settled).flatMap(resolvedUrls)).toEqual(resolvedUrls(reply))
    }
  })

  it('re-decorates cached blocks when the definition they borrow changes', () => {
    const body = 'Cached block [on the manual][m] stays.\n\nAnother [on the manual][m].\n\n'
    const first = referenceBlocks(parseMarkdownIntoBlocksCached(`${body}[m]: https://one.test\n`, false))
    const second = referenceBlocks(parseMarkdownIntoBlocksCached(`${body}[m]: https://two.test\n`, false))

    expect(first[0]).toContain('<https://one.test>')
    expect(second[0]).toContain('<https://two.test>')
    expect(second[0]).not.toContain('one.test')
    expect(second.find(block => block.startsWith('Another'))).toContain('<https://two.test>')
  })
})
