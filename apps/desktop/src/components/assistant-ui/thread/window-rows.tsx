/**
 * Viewport-window transcript rows: mounts only the contiguous slice of rows
 * intersecting the scroll viewport (plus an overscan) and replaces the bands
 * above and below with height-preserving placeholders.
 *
 * The window is an ADDITIVE render constraint: list.tsx still computes the same
 * weightedGroups / budgetCut / rowKeys / rows array (and the backfill, settle-hold,
 * Show earlier triggers and anchor math are untouched). This component only chooses
 * WHICH of the already-built row elements mount: the contiguous slice intersecting
 * the scroll viewport (plus overscan, splitTranscriptWindow) is rendered, and the
 * bands above/below become height-preserving TranscriptPlaceholderRow stand-ins.
 *
 * Heights: mounted TurnRows carry data-row-key (list.tsx); a layout effect
 * measures their real getBoundingClientRect().height into TranscriptRowHeights, and
 * unmeasured rows use the 600 px fallback (the same value as TurnRow's
 * contain-intrinsic-size auto_37.5rem). The window stays INERT until at least one
 * height has been measured, so an unlaid-out environment (jsdom: rects are 0, no
 * heights) mounts exactly what list.tsx asked for, unchanged.
 *
 * Pinned warm start: a pin from an earlier visit to the session (same content
 * version) seeds the height cache and the scroll position on the switch, so the
 * first render already mounts the window slice instead of the inert full list.
 * The pin is re-put after each commit and refreshed once the transcript has been
 * idle for PINNED_WINDOW_IDLE_REFRESH_MS (late layout: fonts, images, scrollbar).
 *
 * No scrollTop writes here: the scroll listener is passive and only mirrors
 * scrollTop/clientHeight into local state to recompute the split.
 */

import { memo, useEffect, useLayoutEffect, useState } from 'react'
import type { ReactElement, ReactNode, RefObject } from 'react'

import { PINNED_WINDOW_IDLE_REFRESH_MS, pinnedWindows } from './pinned-window'
import { TranscriptPlaceholderRow } from './placeholder-row'
import { createTranscriptRowHeights } from './row-height-cache'
import { splitTranscriptWindow } from './window-split'

/**
 * Transcripts with at most this many rows render exactly as before: the window
 * cannot save a mount there, and short transcripts keep every row in the DOM
 * (find-in-page, selection, anchor lookups).
 */
export const TRANSCRIPT_WINDOW_MIN_ROWS = 8

export interface TranscriptWindowRowsProps {
  /** The row elements list.tsx already built (same order, React keys = row keys). */
  rows: readonly ReactNode[]
  /** The transcript scroll viewport element (read-only: scrollTop / clientHeight). */
  scrollRef: RefObject<HTMLElement | null>
  /** Session the row keys belong to; a change resets the height cache. */
  sessionKey: string | null | undefined
  /** Pin content version (pinnedWindowVersion of the structural signature); null disables the pin. */
  pinVersion?: string | null
  /** Render budget the list has reached for this session (carried in the pin). */
  renderBudget?: number
}

function rowKeyOf(row: ReactNode, index: number): string {
  const key = (row as ReactElement | null)?.key

  return typeof key === 'string' && key.length > 0 ? key : `row:${index}`
}

export const TranscriptWindowRows = memo(function TranscriptWindowRows({
  rows,
  scrollRef,
  sessionKey,
  pinVersion = null,
  renderBudget = 0
}: TranscriptWindowRowsProps) {
  // A pin from an earlier visit to this session (same content version) warm-starts
  // the window: the heights and the scroll position are restored on the switch, so
  // the first render already mounts the window slice instead of the inert full list.
  const pin = pinVersion ? pinnedWindows.get(sessionKey, pinVersion) : null
  const [cache, setCache] = useState(() => {
    const heights = createTranscriptRowHeights()

    if (pin) {
      heights.seed(pin.heights)
    }

    return { sessionKey, heights }
  })

  if (cache.sessionKey !== sessionKey) {
    const heights = createTranscriptRowHeights()

    if (pin) {
      heights.seed(pin.heights)
    }

    setCache({ sessionKey, heights })
  }

  const [viewport, setViewport] = useState(() =>
    pin ? { scrollTop: pin.scrollTop, height: pin.viewportHeight } : { scrollTop: 0, height: 0 }
  )
  const [pinSessionKey, setPinSessionKey] = useState(sessionKey)

  if (pinSessionKey !== sessionKey) {
    setPinSessionKey(sessionKey)

    if (pin) {
      setViewport({ scrollTop: pin.scrollTop, height: pin.viewportHeight })
    }
  }

  const [, setMeasureTick] = useState(0)

  useEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    let raf = 0

    const read = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(() => {
        setViewport(current => {
          const next = { scrollTop: el.scrollTop, height: el.clientHeight }

          return next.scrollTop === current.scrollTop && next.height === current.height ? current : next
        })
      })
    }

    read()
    el.addEventListener('scroll', read, { passive: true })
    const observer = new ResizeObserver(read)
    observer.observe(el)

    return () => {
      cancelAnimationFrame(raf)
      el.removeEventListener('scroll', read)
      observer.disconnect()
    }
  }, [scrollRef])

  // Measure the mounted rows (data-row-key from TurnRow) after every commit. A
  // zero-height rect (jsdom, hidden pane) is ignored, so nothing is ever cached
  // from an unlaid-out environment.
  // eslint-disable-next-line react-hooks/exhaustive-deps -- intentional: measures after every commit; setState is guarded by 'changed' and converges
  useLayoutEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    let changed = false

    el.querySelectorAll<HTMLElement>('[data-row-key]').forEach(node => {
      const key = node.dataset.rowKey
      const height = node.getBoundingClientRect().height

      if (key && height > 0 && cache.heights.get(key) !== Math.round(height)) {
        cache.heights.set(key, height)
        changed = true
      }
    })

    if (changed) {
      setMeasureTick(tick => tick + 1)
    }

    // Remember this session's window for the next visit (heights, scroll
    // position, the budget the list reached).
    if (pinVersion && sessionKey && viewport.height > 0 && cache.heights.size > 0) {
      pinnedWindows.put({
        sessionKey,
        version: pinVersion,
        renderBudget,
        heights: cache.heights.entries(),
        scrollTop: viewport.scrollTop,
        viewportHeight: viewport.height
      })
    }
  })

  // Idle pin refresh. Late layout (fonts, images, a scrollbar appearing) changes
  // measured heights and scrollTop after the last commit without a React commit;
  // once the transcript has been quiet for PINNED_WINDOW_IDLE_REFRESH_MS, re-put
  // the pin from the live state so a revisit warm-starts settled instead of
  // mid-measure.
  useEffect(() => {
    if (!pinVersion || !sessionKey) {
      return
    }

    const timer = window.setTimeout(() => {
      const el = scrollRef.current

      if (!el || cache.heights.size === 0) {
        return
      }

      pinnedWindows.put({
        sessionKey,
        version: pinVersion,
        renderBudget,
        heights: cache.heights.entries(),
        scrollTop: el.scrollTop,
        viewportHeight: el.clientHeight
      })
    }, PINNED_WINDOW_IDLE_REFRESH_MS)

    return () => window.clearTimeout(timer)
  })

  // Unlaid-out viewport (clientHeight 0, e.g. jsdom or a hidden pane), a short
  // transcript, or no measured height yet: mount exactly what list.tsx asked
  // for, unchanged.
  if (rows.length <= TRANSCRIPT_WINDOW_MIN_ROWS || viewport.height <= 0 || cache.heights.size === 0) {
    return <>{rows}</>
  }

  const keys = rows.map(rowKeyOf)
  const split = splitTranscriptWindow({
    rowKeys: keys,
    heights: cache.heights,
    scrollTop: viewport.scrollTop,
    viewportHeight: viewport.height
  })

  if (split.start === 0 && split.end === keys.length) {
    return <>{rows}</>
  }

  return (
    <>
      {split.start > 0 && <TranscriptPlaceholderRow heightPx={split.headHeightPx} rowKey={`head:${split.start}`} />}
      {rows.slice(split.start, split.end)}
      {split.end < keys.length && (
        <TranscriptPlaceholderRow heightPx={split.tailHeightPx} rowKey={`tail:${split.end}`} />
      )}
    </>
  )
})
