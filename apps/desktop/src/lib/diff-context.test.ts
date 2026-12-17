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

const lines = (from: number, to: number) => new Map(Array.from({ length: to - from + 1 }, (_, i) => [from + i, `l${from + i}`]))

describe('expandDiffContext', () => {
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
})
