import { describe, expect, it } from 'vitest'

import { diffNewBlob, expandDiffContext } from './diff-context'

// 40-line file; lines 5 and 30 changed. Git shows 3 lines of context around each.
const DIFF = [
  'diff --git a/f.ts b/f.ts',
  'index 1111111..abcdef1 100644',
  '--- a/f.ts',
  '+++ b/f.ts',
  '@@ -2,7 +2,7 @@',
  ' l2',
  ' l3',
  ' l4',
  '-old5',
  '+l5',
  ' l6',
  ' l7',
  ' l8',
  '@@ -27,7 +27,7 @@',
  ' l27',
  ' l28',
  ' l29',
  '-old30',
  '+l30',
  ' l31',
  ' l32',
  ' l33'
].join('\n')

const lines = (from: number, to: number) =>
  new Map(Array.from({ length: to - from + 1 }, (_, i) => [from + i, `l${from + i}`]))

describe('expandDiffContext', () => {
  it('renders a large hunk without passing each row as a function argument', () => {
    const diff = '@@ -0,0 +1,150000 @@\n' + '+x\n'.repeat(149999) + '+last'
    const rendered = expandDiffContext(diff, new Map(), 150000)

    expect(rendered.diff).toBe(diff)
  })

  it('reports the omitted gaps before, between and after hunks', () => {
    expect(diffNewBlob(DIFF)).toBe('abcdef1')
    expect(expandDiffContext(DIFF, new Map(), 40).gaps).toEqual([
      { from: 1, to: 1 },
      { from: 9, to: 26 },
      { from: 34, to: 40 }
    ])
  })

  it('splices ten revealed lines in place and keeps both sides numbered', () => {
    const { diff, gaps } = expandDiffContext(DIFF, lines(17, 26), 40)

    expect(gaps[1]).toEqual({ from: 9, to: 16 })
    expect(diff).toContain('@@ -17,17 +17,17 @@\n l17\n')
    expect(diff).toContain(' l26\n l27\n')
  })

  it('merges hunks once the whole gap is revealed', () => {
    const { diff, gaps } = expandDiffContext(DIFF, lines(1, 40), 40)

    expect(diff.match(/^@@/gm)).toHaveLength(1)
    expect(diff).toContain('@@ -1,40 +1,40 @@')
    expect(gaps.every(gap => gap.to !== null && gap.to < gap.from)).toBe(true)
  })

  // Real `git diff` with `diff.context=0` (which Review honours): 30-line file,
  // l10 deleted and l20 replaced. Both hunks open on a removal and sit right next
  // to a gap; the first header names the line BEFORE its empty new side.
  const ZERO_CONTEXT = [
    'diff --git a/f.txt b/f.txt',
    'index 58b8997..82e9529 100644',
    '--- a/f.txt',
    '+++ b/f.txt',
    '@@ -10 +9,0 @@ l9',
    '-l10',
    '@@ -20 +19 @@ l19',
    '-l20',
    '+X20'
  ].join('\n')

  // New file: l1..l9, l11..l19, X20, l21..l30.
  const after = [
    '',
    ...Array.from({ length: 9 }, (_, i) => `l${i + 1}`),
    ...Array.from({ length: 9 }, (_, i) => `l${i + 11}`)
  ]
  const reveal = (from: number, to: number) =>
    new Map(Array.from({ length: to - from + 1 }, (_, i) => [from + i, after[from + i]]))

  it('keeps a removal-led hunk in place beside the gap it borders, with valid headers', () => {
    expect(expandDiffContext(ZERO_CONTEXT, new Map(), 29).gaps).toEqual([
      { from: 1, to: 9 },
      { from: 10, to: 18 },
      { from: 20, to: 29 }
    ])

    const { diff, gaps } = expandDiffContext(ZERO_CONTEXT, reveal(5, 12), 29)

    expect(diff.split('\n').slice(4)).toEqual([
      '@@ -5,9 +5,8 @@',
      ' l5',
      ' l6',
      ' l7',
      ' l8',
      ' l9',
      '-l10',
      ' l11',
      ' l12',
      ' l13',
      '@@ -20,1 +19,1 @@ l19',
      '-l20',
      '+X20'
    ])
    expect(gaps).toEqual([
      { from: 1, to: 4 },
      { from: 13, to: 18 },
      { from: 20, to: 29 }
    ])

    // Revealing both leading gaps closes them into one hunk, nothing repeated.
    const closed = expandDiffContext(ZERO_CONTEXT, reveal(1, 18), 29).diff

    expect(closed).toContain('@@ -1,20 +1,19 @@\n l1\n')
    expect(closed.match(/^ l9$/gm)).toHaveLength(1)
  })

  it("keeps git's no-newline note under the row it annotates", () => {
    const noEol = [
      '--- a/f',
      '+++ b/f',
      '@@ -1,2 +1,2 @@',
      ' a',
      '-b',
      '\\ No newline at end of file',
      '+B',
      '\\ No newline at end of file'
    ].join('\n')
    const { diff } = expandDiffContext(noEol, new Map(), 2)

    expect(diff).toBe(noEol)
  })
})
