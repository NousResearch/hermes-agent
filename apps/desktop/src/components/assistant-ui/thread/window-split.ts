/**
 * Pure split of the transcript row list into a mounted window and the placeholder
 * bands around it. The window is the contiguous range of rows intersecting the
 * viewport plus an overscan; rows before `start` and after `end` stay as
 * height-preserving placeholders (see TranscriptPlaceholderRow).
 *
 * Heights come from TranscriptRowHeights (measured, else the 600 px fallback that
 * matches TurnRow's contain-intrinsic-size:auto_37.5rem), so the prefix sums this
 * walks are the same scrollHeight the browser will see once the window is mounted.
 * No React, no DOM, no scrollTop writes: the caller owns all of that.
 */

import type { TranscriptRowHeights } from './row-height-cache'

/** One fallback row of overscan above and below the viewport. */
export const TRANSCRIPT_WINDOW_OVERSCAN_PX = 600

export interface TranscriptWindowInput {
  /** Row keys in document order (the row-keys ledger order TurnRow renders). */
  rowKeys: readonly string[]
  /** Measured heights; missing rows use TranscriptRowHeights' fallback. */
  heights: TranscriptRowHeights
  /** Current scroll offset of the transcript viewport, in CSS pixels. */
  scrollTop: number
  /** Height of the transcript viewport, in CSS pixels. */
  viewportHeight: number
  /** Extra pixels kept mounted above and below the viewport. */
  overscanPx?: number
}

export interface TranscriptWindowSplit {
  /** Index of the first mounted row (inclusive); == rowKeys.length when none. */
  start: number
  /** Index one past the last mounted row (exclusive). */
  end: number
  /** Sum of every row's height (cached or fallback), in CSS pixels. */
  totalHeightPx: number
  /** Height reserved by placeholders before `start`. */
  headHeightPx: number
  /** Height reserved by placeholders after `end`. */
  tailHeightPx: number
}

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

/** Largest index i in [0, prefix.length) with prefix[i] <= target (prefix is non-decreasing). */
function lastAtOrBelow(prefix: readonly number[], target: number): number {
  let lo = 0
  let hi = prefix.length - 1

  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1

    if (prefix[mid] <= target) {
      lo = mid
    } else {
      hi = mid - 1
    }
  }

  return lo
}

/**
 * Split `rowKeys` into mounted window [start, end) and placeholder bands.
 * prefix[i] is the top edge of row i (prefix[rowKeys.length] is the total).
 */
export function splitTranscriptWindow(input: TranscriptWindowInput): TranscriptWindowSplit {
  const { rowKeys, heights, scrollTop, viewportHeight } = input
  const overscan = Math.max(0, input.overscanPx ?? TRANSCRIPT_WINDOW_OVERSCAN_PX)
  const count = rowKeys.length

  if (count === 0) {
    return { start: 0, end: 0, totalHeightPx: 0, headHeightPx: 0, tailHeightPx: 0 }
  }

  const prefix: number[] = [0]

  for (const key of rowKeys) {
    prefix.push(prefix[prefix.length - 1] + heights.heightOrFallback(key))
  }

  const totalHeightPx = prefix[count]
  const top = clamp(scrollTop - overscan, 0, totalHeightPx)
  const bottom = clamp(scrollTop + viewportHeight + overscan, 0, totalHeightPx)

  // First row whose bottom edge is past `top`.
  const start = clamp(lastAtOrBelow(prefix, top) - 1, 0, count)
  // One past the last row whose top edge is before `bottom`.
  const end = clamp(lastAtOrBelow(prefix, bottom) + 1, start, count)

  return {
    start,
    end,
    totalHeightPx,
    headHeightPx: prefix[start],
    tailHeightPx: totalHeightPx - prefix[end]
  }
}

/** Row keys the split keeps mounted (same order as the input). */
export function mountedWindowKeys(input: TranscriptWindowInput): string[] {
  const split = splitTranscriptWindow(input)

  return input.rowKeys.slice(split.start, split.end)
}
