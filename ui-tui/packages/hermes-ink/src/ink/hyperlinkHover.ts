import { cellAt, cellAtIndex, CellWidth, type Screen, setCellStyleId, type StylePool } from './screen.js'

/**
 * Highlight every cell whose OSC 8 hyperlink matches `hoveredUrl` by inverting
 * its style. This is the cursor-hover affordance for clickable links: terminal
 * applications can't change the system mouse cursor, so we light up the link
 * itself when the pointer is over it. Same overlay machinery as
 * applySearchHighlight — post-layout, pure SGR, picked up by the diff.
 *
 * Returns true if any cell was highlighted. The caller decides whether to
 * promote that into a full-frame damage request — for hover specifically,
 * full damage is only useful on enter/leave/change transitions (so the
 * previous frame's inverted cells get re-emitted), not on every steady-state
 * frame the pointer sits on the link.
 */
export function applyHyperlinkHoverHighlight(
  screen: Screen,
  hoveredUrl: string | undefined,
  stylePool: StylePool
): boolean {
  if (!hoveredUrl) {
    return false
  }

  const w = screen.width
  const height = screen.height
  let applied = false

  for (let row = 0; row < height; row++) {
    const rowOff = row * w

    for (let col = 0; col < w; col++) {
      const cell = cellAtIndex(screen, rowOff + col)

      // Skip SpacerTail — the head cell at col-1 owns the hyperlink, and
      // setCellStyleId on the tail would split the styling of a wide-char
      // glyph mid-cell. The head's restyle covers both halves.
      if (cell.width === CellWidth.SpacerTail) {
        continue
      }

      if (cell.hyperlink !== hoveredUrl) {
        continue
      }

      applied = true
      setCellStyleId(screen, col, row, stylePool.withInverse(cell.styleId))
    }
  }

  return applied
}

/**
 * The OSC 8 hyperlink under the mouse pointer. Feeds the hover highlight
 * (applyHyperlinkHoverHighlight) and React subscribers (useHoveredLink), the
 * closest a terminal gets to a browser's pointer cursor and status bubble.
 *
 * Only OSC 8 cells count: a plain-text URL already shows its own target, and
 * the highlight could not match its cells anyway.
 */
export class LinkHover {
  url: string | undefined = undefined
  private painted: string | undefined = undefined
  private pointer: { col: number; row: number } | null = null
  private readonly listeners = new Set<() => void>()

  /** The pointer moved to (col, row). Returns true when the hovered link changed. */
  moveTo(screen: Screen, col: number, row: number): boolean {
    this.pointer = { col, row }

    return this.refresh(screen)
  }

  /**
   * Highlight the hovered link on a finished frame. Returns true when the frame needs full damage:
   * the highlight moved, so the previous frame's inverted cells must be re-emitted.
   */
  paint(screen: Screen, stylePool: StylePool): boolean {
    this.refresh(screen)
    const moved = this.url !== this.painted
    this.painted = this.url

    return applyHyperlinkHoverHighlight(screen, this.url, stylePool) && moved
  }

  /** Re-read the cell under a still pointer: scrolling or streaming may have replaced it. */
  private refresh(screen: Screen): boolean {
    return this.set(this.pointer ? linkAt(screen, this.pointer.col, this.pointer.row) : undefined)
  }

  /** The pointer is no longer ours to track (window blurred, alt screen left). */
  clear(): boolean {
    this.pointer = null
    this.painted = undefined

    return this.set(undefined)
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)

    return () => this.listeners.delete(listener)
  }

  private set(url: string | undefined): boolean {
    if (url === this.url) {
      return false
    }

    this.url = url

    for (const listener of this.listeners) {
      listener()
    }

    return true
  }
}

function linkAt(screen: Screen, col: number, row: number): string | undefined {
  const cell = cellAt(screen, col, row)

  // SpacerTail (second half of a wide glyph) keeps its hyperlink on the head cell at col-1.
  return cell?.hyperlink || cell?.width !== CellWidth.SpacerTail || col === 0
    ? cell?.hyperlink
    : cellAt(screen, col - 1, row)?.hyperlink
}
