import { describe, expect, it } from 'vitest'

import { createTranscriptRowHeights, TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX } from './row-height-cache'
import { mountedWindowKeys, splitTranscriptWindow, TRANSCRIPT_WINDOW_OVERSCAN_PX } from './window-split'

const keys = (count: number) => Array.from({ length: count }, (_, index) => `row-${index}`)

function heights(count: number, heightPx = 100) {
  const cache = createTranscriptRowHeights()

  for (const key of keys(count)) {
    cache.set(key, heightPx)
  }

  return cache
}

describe('splitTranscriptWindow', () => {
  it('mounts the rows intersecting the viewport and sizes the placeholder bands', () => {
    const split = splitTranscriptWindow({
      heights: heights(10),
      overscanPx: 0,
      rowKeys: keys(10),
      scrollTop: 0,
      viewportHeight: 300
    })

    expect(split).toEqual({ end: 4, headHeightPx: 0, start: 0, tailHeightPx: 600, totalHeightPx: 1000 })
  })

  it('walks the prefix sums to the rows at a mid-transcript scroll offset', () => {
    const split = splitTranscriptWindow({
      heights: heights(10),
      overscanPx: 0,
      rowKeys: keys(10),
      scrollTop: 450,
      viewportHeight: 300
    })

    expect(split.start).toBe(3)
    expect(split.end).toBe(8)
    expect(split.headHeightPx).toBe(300)
    expect(split.tailHeightPx).toBe(200)
  })

  it('keeps an overscan band mounted above and below the viewport', () => {
    const split = splitTranscriptWindow({
      heights: heights(10),
      overscanPx: 100,
      rowKeys: keys(10),
      scrollTop: 450,
      viewportHeight: 300
    })

    expect(split.start).toBe(2)
    expect(split.end).toBe(9)
    expect(split.headHeightPx).toBe(200)
    expect(split.tailHeightPx).toBe(100)
  })

  it('uses the 600 px fallback for rows that were never measured', () => {
    const split = splitTranscriptWindow({
      heights: createTranscriptRowHeights(),
      overscanPx: 0,
      rowKeys: keys(10),
      scrollTop: 0,
      viewportHeight: 600
    })

    expect(TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX).toBe(600)
    expect(split.totalHeightPx).toBe(6000)
    expect(split.end).toBe(2)
    expect(split.tailHeightPx).toBe(4800)
  })

  it('splits measured heights, not the fallback, once a row has been measured', () => {
    const cache = heights(10)
    cache.set('row-2', 500)
    const split = splitTranscriptWindow({
      heights: cache,
      overscanPx: 0,
      rowKeys: keys(10),
      scrollTop: 0,
      viewportHeight: 300
    })

    expect(split.totalHeightPx).toBe(1400)
    // row-0 100, row-1 100, row-2 500: the viewport reaches into row-2 only
    expect(split.end).toBe(3)
    expect(split.tailHeightPx).toBe(700)
  })

  it('clamps a scroll offset past the end to the last row', () => {
    const split = splitTranscriptWindow({
      heights: heights(10),
      overscanPx: 0,
      rowKeys: keys(10),
      scrollTop: 950,
      viewportHeight: 300
    })

    expect(split.start).toBe(8)
    expect(split.end).toBe(10)
    expect(split.headHeightPx).toBe(800)
    expect(split.tailHeightPx).toBe(0)
  })

  it('returns an empty window for an empty transcript', () => {
    expect(
      splitTranscriptWindow({
        heights: createTranscriptRowHeights(),
        rowKeys: [],
        scrollTop: 0,
        viewportHeight: 300
      })
    ).toEqual({ end: 0, headHeightPx: 0, start: 0, tailHeightPx: 0, totalHeightPx: 0 })
  })

  it('returns the mounted row keys in document order', () => {
    const input = { heights: heights(10), overscanPx: 0, rowKeys: keys(10), scrollTop: 450, viewportHeight: 300 }

    expect(mountedWindowKeys(input)).toEqual(['row-3', 'row-4', 'row-5', 'row-6', 'row-7'])
  })

  it('defaults the overscan to one fallback row above and below', () => {
    expect(TRANSCRIPT_WINDOW_OVERSCAN_PX).toBe(600)
  })
})
