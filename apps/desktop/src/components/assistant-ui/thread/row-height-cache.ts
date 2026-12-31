/**
 * Measured row heights for the viewport window. Rows keep their identity across
 * prepends and backfill through the row-keys ledger (TranscriptRowKeys.resolve /
 * groupRowKey in list.tsx), so heights are keyed by that same row key and scoped
 * per session: a height measured for session A is never read for session B.
 *
 * window-rows.tsx feeds this cache from the mounted TurnRows' rects after every
 * commit and reads it back to size the placeholder rows for the turns outside
 * the viewport window. A pinned revisit seeds it from the pin (warm start).
 */

/** Matches the static `contain-intrinsic-size:auto_37.5rem` fallback on TurnRow. */
export const TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX = 600

export class TranscriptRowHeights {
  private readonly heights = new Map<string, number>()

  get(rowKey: string): number | undefined {
    return this.heights.get(rowKey)
  }

  /** Height used for a row that has never been measured. */
  heightOrFallback(rowKey: string): number {
    return this.heights.get(rowKey) ?? TRANSCRIPT_ROW_FALLBACK_HEIGHT_PX
  }

  set(rowKey: string, heightPx: number): void {
    if (!Number.isFinite(heightPx) || heightPx <= 0) {
      return
    }

    this.heights.set(rowKey, Math.round(heightPx))
  }

  delete(rowKey: string): void {
    this.heights.delete(rowKey)
  }

  /** Snapshot of the measured heights (the L1 pin carries this across a switch). */
  entries(): Array<[string, number]> {
    return [...this.heights.entries()]
  }

  /** Seed measured heights from a pin snapshot (warm start). */
  seed(entries: ReadonlyArray<readonly [string, number]>): void {
    for (const [rowKey, heightPx] of entries) {
      this.set(rowKey, heightPx)
    }
  }

  clear(): void {
    this.heights.clear()
  }

  get size(): number {
    return this.heights.size
  }
}

/** Per-session cache holder: switching sessions swaps the cache, never mixes heights. */
export function createTranscriptRowHeights(): TranscriptRowHeights {
  return new TranscriptRowHeights()
}
