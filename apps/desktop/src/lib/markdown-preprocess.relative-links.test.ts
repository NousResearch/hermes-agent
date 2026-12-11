import { describe, expect, it } from 'vitest'

import { preprocessMarkdown } from '@/lib/markdown-preprocess'
import { isRelativeFileLinkTarget } from '@/lib/media'

// Regression for #166225 (and related #131842): preprocessMarkdown must keep
// CommonMark angle-bracket link destinations intact for remarkChatFileLinks
// while still escaping unknown HTML-like tags in prose/labels, and
// isRelativeFileLinkTarget must separate workspace files from web/non-file
// routes and remote network paths.
describe('relative file-path markdown preprocessing and classification', () => {
  it('preserves angle-bracket link and definition destinations while escaping unknown HTML-like prose tags', () => {
    expect(preprocessMarkdown('[guide](<My Docs/guide.md#sec>)')).toBe('[guide](<My Docs/guide.md#sec>)')
    expect(preprocessMarkdown('[guide](<My Docs/guide.md> "Guide")')).toBe('[guide](<My Docs/guide.md> "Guide")')
    expect(preprocessMarkdown('[guide](<My Docs/guide.md>\n  "Multiline")')).toBe(
      '[guide](<My Docs/guide.md>\n  "Multiline")'
    )
    expect(preprocessMarkdown("[guide](<My Docs/guide.md>\n  'Single')")).toBe(
      "[guide](<My Docs/guide.md>\n  'Single')"
    )
    expect(preprocessMarkdown('[guide](<My Docs/guide.md>\n  (Paren))')).toBe('[guide](<My Docs/guide.md>\n  (Paren))')
    expect(preprocessMarkdown('[`src/app.tsx`](<My Docs/app.tsx>)')).toBe('[`src/app.tsx`](<My Docs/app.tsx>)')
    expect(preprocessMarkdown('[dir](</notes #2/guide.md#todo>)')).toBe('[dir](</notes #2/guide.md#todo>)')
    expect(preprocessMarkdown('[ref]: <My Docs/guide.md> "Title"')).toBe('[ref]: <My Docs/guide.md> "Title"')
    expect(preprocessMarkdown('> [ref]: <My Docs/guide.md>')).toBe('> [ref]: <My Docs/guide.md>')
    expect(preprocessMarkdown('> [ref]: <My Docs/guide.md>\n> "Title"')).toBe('> [ref]: <My Docs/guide.md>\n> "Title"')
    expect(preprocessMarkdown('> > [ref]: <My Docs/guide.md>')).toBe('> > [ref]: <My Docs/guide.md>')
    expect(preprocessMarkdown('- [ref]: <My Docs/guide.md>')).toBe('- [ref]: <My Docs/guide.md>')
    expect(preprocessMarkdown('1. [ref]: <My Docs/guide.md>')).toBe('1. [ref]: <My Docs/guide.md>')
    expect(preprocessMarkdown('[a]: <My Docs/a.md>\n[b]: <My Docs/b.md>')).toBe(
      '[a]: <My Docs/a.md>\n[b]: <My Docs/b.md>'
    )
    expect(preprocessMarkdown('Para line\n\n[ref]: <My Docs/guide.md>')).toBe('Para line\n\n[ref]: <My Docs/guide.md>')
    expect(preprocessMarkdown('[<custom>](docs/a.md)')).toBe('[&lt;custom&gt;](docs/a.md)')
    expect(preprocessMarkdown('See <custom tag> in prose.')).toBe('See &lt;custom tag&gt; in prose.')

    // Never exempt raw-text / RCDATA / template tags, unmatched or escaped `](`,
    // unclosed `[` across block boundaries, or link definitions interrupting a paragraph.
    expect(preprocessMarkdown('Oops ](<script>) hidden one two')).toBe('Oops ](&lt;script&gt;) hidden one two')
    expect(preprocessMarkdown('Oops ](<custom>) hidden')).toBe('Oops ](&lt;custom&gt;) hidden')
    expect(preprocessMarkdown(String.raw`See \](<script>) now`)).toBe(String.raw`See \](&lt;script&gt;) now`)
    expect(preprocessMarkdown(String.raw`See \](<custom>) now`)).toBe(String.raw`See \](&lt;custom&gt;) now`)
    expect(preprocessMarkdown(String.raw`See [foo \](<custom>) now`)).toBe(String.raw`See [foo \](&lt;custom&gt;) now`)
    expect(preprocessMarkdown(String.raw`See [foo \\](<My Docs/a.md>) now`)).toBe(
      String.raw`See [foo \\](<My Docs/a.md>) now`
    )
    expect(preprocessMarkdown('`code` ](<custom>)')).toBe('`code` ](&lt;custom&gt;)')
    expect(preprocessMarkdown('[x](<script>)')).toBe('[x](&lt;script&gt;)')
    expect(preprocessMarkdown('[x](<template>)')).toBe('[x](&lt;template&gt;)')
    expect(preprocessMarkdown('[x](<template id="a">)')).toBe('[x](&lt;template id="a"&gt;)')
    expect(preprocessMarkdown('[x](<style guide.md>)')).toBe('[x](&lt;style guide.md&gt;)')
    expect(preprocessMarkdown('Open [bracket\n# Heading\n](<custom>)')).toBe(
      'Open [bracket\n# Heading\n](&lt;custom&gt;)'
    )
    expect(preprocessMarkdown('Open [bracket\n---\n](<custom>)')).toBe('Open [bracket\n---\n](&lt;custom&gt;)')
    expect(preprocessMarkdown('Open [bracket\n- item ](<custom>)')).toBe('Open [bracket\n- item ](&lt;custom&gt;)')
    expect(preprocessMarkdown('Open [bracket\n> quote ](<custom>)')).toBe('Open [bracket\n> quote ](&lt;custom&gt;)')
    expect(preprocessMarkdown('Para line\n[a]: <script>\nmore')).toBe('Para line\n[a]: &lt;script&gt;\nmore')
    expect(preprocessMarkdown('Para line\n[a]: <custom>\nmore')).toBe('Para line\n[a]: &lt;custom&gt;\nmore')
    expect(preprocessMarkdown('> Para line\n> [a]: <custom>\n> more')).toBe(
      '> Para line\n> [a]: &lt;custom&gt;\n> more'
    )
    expect(preprocessMarkdown('Para line\n[a]: <My Docs/a.md>\n[b]: <My Docs/b.md>')).toBe(
      'Para line\n[a]: &lt;My Docs/a.md&gt;\n[b]: &lt;My Docs/b.md&gt;'
    )
  })

  it('escapes many unknown HTML-like tags and repeated angle-bracket link patterns in linear time', () => {
    const cpuMs = (input: string): number => {
      const start = process.cpuUsage()
      preprocessMarkdown(input)
      const used = process.cpuUsage(start)

      return (used.user + used.system) / 1000
    }

    const cases: [string, (n: number) => string][] = [
      ['unknown prose tags', n => '<custom> '.repeat(n)],
      ['repeated definition-shaped angle tags', n => '[a]:<custom> '.repeat(n)],
      ['repeated unmatched inline angle tags', n => '](<custom>) '.repeat(n)],
      ['repeated paragraph-interrupting definitions', n => 'Para\n[a]: <custom>\n'.repeat(n)],
      ['repeated unclosed paren title after angle tag', n => '[a](<custom> ('.repeat(n)],
      ['unclosed unknown tag with repeated spaces before safe tag', n => `<custom${' '.repeat(n)}<span>`],
      ['unclosed unknown tag with repeated spaces', n => `<custom${' '.repeat(n)}x`]
    ]

    for (const [label, build] of cases) {
      const small = build(2_500)
      const large = build(10_000)

      preprocessMarkdown(small)
      preprocessMarkdown(large)

      let bestSmall = Infinity
      let bestLarge = Infinity

      for (let run = 0; run < 5; run += 1) {
        bestSmall = Math.min(bestSmall, cpuMs(small))
        bestLarge = Math.min(bestLarge, cpuMs(large))
      }

      const ratio = bestLarge / Math.max(bestSmall, 1)
      expect(ratio, `${label}: n=${bestSmall.toFixed(2)}ms 4n=${bestLarge.toFixed(2)}ms`).toBeLessThan(10)
    }
  })

  it('classifies workspace-relative file links and rejects non-file, host-like, remote, and control-char paths', () => {
    for (const target of [
      'docs/guide.md',
      'docs/project-status.md#todo',
      './notes.txt',
      '../other.md',
      'src/index.ts#L10',
      'docs/GUIDE.MD',
      'README.md',
      'assets/demo.mp4',
      'assets/shot.png'
    ]) {
      expect(isRelativeFileLinkTarget(target), target).toBe(true)
    }

    for (const target of [
      '',
      '#todo',
      'pricing',
      'release.v2',
      'docs/getting-started',
      'example.com',
      'example.com/guide.md',
      'github.com/org/repo/README.md',
      'www.example.md',
      'docs/guide.md?v=2',
      'docs/page?format=x.md#sec',
      '.md',
      'docs/.env',
      'docs/file.md/',
      '/abs/guide.md',
      String.raw`\\windows\share\guide.md`,
      String.raw`\windows\guide.md`,
      String.raw`\/host/share/guide.md`,
      String.raw`/\host/share/guide.md`,
      '~/guide.md',
      'C:\\docs\\guide.md',
      'file:///tmp/guide.md',
      'file://host/share/guide.md',
      'https://example.com/guide.md',
      '\u00ad//evil.com/guide.md',
      '\u180edocs/guide.md',
      '\u200b//evil.com/guide.md',
      '\u200bdocs/guide.md',
      '\u200bfile://evil/share/guide.md',
      '\u200bhttps://example.com/guide.md',
      '\u202e//evil.com/guide.md',
      '\u2066docs/guide.md',
      '\ufeffdocs/guide.md',
      'javascript:alert(1)',
      'docs/\tguide.md',
      `${'a'.repeat(4097)}.md`
    ]) {
      expect(isRelativeFileLinkTarget(target), target).toBe(false)
    }
  })
})
