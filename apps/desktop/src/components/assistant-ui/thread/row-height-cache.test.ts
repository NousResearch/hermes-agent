import { describe, expect, it } from 'vitest'

import { createTranscriptRowHeights, TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX, TranscriptRowHeights } from './row-height-cache'

describe('TranscriptRowHeights', () => {
  it('falls back to the TurnRow contain-intrinsic-size height until a row is measured', () => {
    const heights = new TranscriptRowHeights()

    expect(TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX).toBe(600)
    expect(heights.get('row-a')).toBeUndefined()
    expect(heights.heightOrFallback('row-a')).toBe(600)
  })

  it('rounds a measured height and reads it back', () => {
    const heights = new TranscriptRowHeights()
    heights.set('row-a', 123.6)

    expect(heights.get('row-a')).toBe(124)
    expect(heights.heightOrFallback('row-a')).toBe(124)
    expect(heights.size).toBe(1)
  })

  it('ignores heights that cannot size a row', () => {
    const heights = new TranscriptRowHeights()

    heights.set('row-a', 0)
    heights.set('row-b', -5)
    heights.set('row-c', Number.NaN)
    heights.set('row-d', Number.POSITIVE_INFINITY)

    expect(heights.size).toBe(0)
  })

  it('snapshots its entries and seeds a cache from a snapshot (warm start)', () => {
    const heights = new TranscriptRowHeights()
    heights.set('row-a', 100)
    heights.set('row-b', 200)

    const snapshot = heights.entries()
    const next = createTranscriptRowHeights()
    next.seed(snapshot)

    expect(snapshot).toEqual([
      ['row-a', 100],
      ['row-b', 200]
    ])
    expect(next.get('row-a')).toBe(100)
    expect(next.get('row-b')).toBe(200)
  })

  it('deletes and clears measured heights', () => {
    const heights = new TranscriptRowHeights()
    heights.set('row-a', 100)
    heights.set('row-b', 200)
    heights.delete('row-a')

    expect(heights.get('row-a')).toBeUndefined()
    expect(heights.size).toBe(1)
    heights.clear()
    expect(heights.size).toBe(0)
  })
})
