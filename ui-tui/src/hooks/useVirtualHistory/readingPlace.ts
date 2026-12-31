import type { ScrollBoxHandle } from '@hermes/ink'

import { safeSignedGeometry, safeUnsignedGeometry, upperBound } from './geometry.js'

// `line` rows into row `index` of `height` rows. Once a reflow has used it only
// the fraction counts, so narrowing and widening again returns to the same line.
interface ReadingPlace {
  fraction: number
  height: number
  index: number
  key: string
  line: null | number
  width: number
}

const topOf = (at: ReadingPlace, rowTop: number, rowHeight: number): number =>
  safeUnsignedGeometry(rowTop + Math.min(Math.max(0, rowHeight - 1), Math.round(at.fraction * rowHeight)))

/** Remembers what a scrolled-up reader has at the top of the viewport, and puts it back after a width change. */
export class ReadingPlaceKeeper {
  private columns = 0
  private items: readonly { key: string }[] = []
  private place: null | ReadingPlace = null
  private restoring = false
  private seen = { intent: 0, pending: 0 }

  reset() {
    this.place = null
    this.restoring = false
  }

  /** Call on every render, before offsets are read. */
  follow(items: readonly { key: string }[], columns: number, nativeMode: boolean) {
    const resized = this.columns > 0 && columns > 0 && this.columns !== columns
    const at = this.place

    // Same width: rows were added or dropped, find the row again. A width
    // change renames every row and keeps the order.
    if (at && items !== this.items && at.key !== items[at.index]?.key) {
      const index = resized ? at.index : items.findIndex(i => i.key === at.key)

      this.place = items[index] ? { ...at, index, key: items[index].key } : null
    }

    this.items = items

    if (resized) {
      this.restoring = !nativeMode && this.place !== null
    }

    this.columns = columns
  }

  /**
   * Call on every scroll change. The renderer also moves the viewport by itself:
   * a width change shrinks the page for a frame, which cuts scrollTop to the new
   * maximum and then follows the bottom. Only a requested move sets the place.
   */
  note(s: null | ScrollBoxHandle, offsets: ArrayLike<number>, n: number) {
    const width = s?.getViewportWidth()

    // Not mounted or not laid out: every read is 0.
    if (!s || !width) {
      return
    }

    const intent = s.getScrollIntent()
    const pending = safeSignedGeometry(s.getPendingDelta())
    const requested = intent !== this.seen.intent || this.seen.pending !== 0

    this.seen = { intent, pending }

    if (requested) {
      this.restoring = false
    }

    if (s.isSticky()) {
      if (requested || width === this.place?.width) {
        this.place = null
      }
    } else if (requested) {
      this.place = this.placeAt(safeUnsignedGeometry(s.getScrollTop()), width, offsets, n)
    }
  }

  /** Where the viewport belongs after a width change, else null. */
  restoredTop(s: null | ScrollBoxHandle, offsets: ArrayLike<number>): null | number {
    const at = s && this.held(s)
    const rowTop = offsets[at?.index ?? 0] ?? 0

    return at && topOf(at, rowTop, (offsets[at.index + 1] ?? 0) - rowTop)
  }

  /** Layout-effect half of the restore: false when there is nothing to restore. */
  restore(
    s: ScrollBoxHandle,
    offsets: ArrayLike<number>,
    anchorDelta: number,
    heights: ReadonlyMap<string, number>
  ): boolean {
    const at = this.place

    if (!at) {
      return false
    }

    const height = heights.get(at.key) ?? at.height

    if (this.held(s)) {
      s.restoreScrollTop(topOf(at, (offsets[at.index] ?? 0) + anchorDelta, height))
      this.place = { ...at, height, line: null, width: s.getViewportWidth() }

      return true
    }

    // The row was scrolled to on an estimated height that is now measured.
    if (at.line !== null && height !== at.height && s.getViewportWidth() === at.width) {
      this.place = { ...at, fraction: Math.min(1, at.line / height), height }
    }

    return false
  }

  // Rows are measured over several commits, more on a busy machine, so the row is held until
  // the reader asks to scroll. A request not noted yet already counts.
  private held(s: ScrollBoxHandle): null | ReadingPlace {
    return this.restoring && s.getScrollIntent() === this.seen.intent ? this.place : null
  }

  private placeAt(top: number, width: number, offsets: ArrayLike<number>, n: number): null | ReadingPlace {
    const index = upperBound(offsets, top, n + 1) - 1
    // The reply being streamed renders below the last row; no row is under a reader there.
    const key = index < n ? this.items[index]?.key : undefined

    if (key === undefined) {
      return null
    }

    const rowTop = offsets[index] ?? 0
    const height = (offsets[index + 1] ?? 0) - rowTop
    const line = Math.max(0, top - rowTop)

    return { fraction: height > 0 ? line / height : 0, height, index, key, line, width }
  }
}
