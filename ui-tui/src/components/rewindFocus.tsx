import type { ScrollBoxHandle } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useRef } from 'react'

import { $backtrackPrime, $pendingRewind } from '../app/backtrackStore.js'
import { $rewindFocus, $rewindScrollRestore, rewindFocusIndex } from '../app/rewindFocusStore.js'
import { upperBound } from '../hooks/useVirtualHistory/geometry.js'
import { useT } from '../i18n/useT.js'
import type { Msg } from '../types.js'

/** While backtrack browsing is open, keep the selected prompt in view: scroll so its row sits a few
 *  lines below the viewport top. The position browsing started from is remembered; Esc (back)
 *  returns to it, any other exit leaves the scroll where it is (sticky-bottom resumes on the next send). */
export function RewindFocusScroller({ messages, offsets, scrollRef }: RewindFocusScrollerProps) {
  const focus = useStore($rewindFocus)

  return (
    <FocusRowScroller
      active={Boolean(focus)}
      count={messages.length}
      offsets={offsets}
      restore={takeRewindRestore}
      row={rewindFocusIndex(messages, focus)}
      scrollRef={scrollRef}
    />
  )
}

const takeRewindRestore = () => {
  const restore = $rewindScrollRestore.get()

  $rewindScrollRestore.set(false)

  return restore
}

/** Scroll so transcript `row` sits a few lines below the viewport top while `active`; the place on
 *  screen when it became active is remembered and returned to on close when `restore()` says so. */
export function FocusRowScroller({ active, count, offsets, restore, row, scrollRef }: FocusRowScrollerProps) {
  const top = row >= 0 ? offsets[row] : undefined
  const origin = useRef<null | { at: RowPlace; sticky: boolean }>(null)
  const aim = useRef<null | { intent: number; row: number; width: number }>(null)

  useEffect(() => {
    const scroll = scrollRef.current

    if (active && !origin.current && scroll) {
      origin.current = { at: rowPlaceAt(offsets, count, scroll.getScrollTop()), sticky: scroll.isSticky() }
    }

    if (!active && origin.current) {
      const back = origin.current

      origin.current = null

      if (restore()) {
        back.sticky ? scroll?.scrollToBottom() : scroll?.scrollTo(rowPlaceTop(offsets, count, back.at))
      }
    }
  }, [active, count, offsets, restore, scrollRef])

  useEffect(() => {
    const scroll = scrollRef.current

    if (top === undefined || !scroll) {
      aim.current = null

      return
    }

    // Same row, new offset: rows above it were measured, so aim again. Not after the reader scrolled
    // away, and not across a width change, where a scroll request would end the transcript's own hold
    // on the reading place (ReadingPlaceKeeper) while the rows are still being measured.
    if (aim.current?.row === row) {
      const { intent, width } = aim.current

      if (scroll.getScrollIntent() !== intent || scroll.getViewportWidth() !== width) {
        aim.current = { intent: -1, row, width }

        return
      }
    }

    scroll.scrollTo(Math.max(0, top - 2))
    aim.current = { intent: scroll.getScrollIntent(), row, width: scroll.getViewportWidth() }
  }, [row, scrollRef, top])

  return null
}

/** A viewport top as `line` rows into transcript row `row` of `height` rows, so it survives a reflow.
 *  `row === count` is the reply still streaming below the last row. */
interface RowPlace {
  height: number
  line: number
  row: number
}

const rowHeight = (offsets: ArrayLike<number>, count: number, row: number) =>
  row < count ? (offsets[row + 1] ?? 0) - (offsets[row] ?? 0) : 0

function rowPlaceAt(offsets: ArrayLike<number>, count: number, top: number): RowPlace {
  const row = Math.max(0, upperBound(offsets, top, count + 1) - 1)

  return { height: rowHeight(offsets, count, row), line: top - (offsets[row] ?? 0), row }
}

function rowPlaceTop(offsets: ArrayLike<number>, count: number, { height, line, row }: RowPlace) {
  const now = rowHeight(offsets, count, row)
  const into = height > 0 && now > 0 ? Math.min(now - 1, Math.round((line / height) * now)) : line

  return (offsets[row] ?? 0) + into
}

/** The focused row's index in `messages`, -1 when not browsing (drawn in reverse video). */
export function useRewindFocusIndex(messages: readonly Msg[]) {
  return rewindFocusIndex(messages, useStore($rewindFocus))
}

/** The composer's one-line backtrack hint: the primed Esc (`esc again…`, only with an earlier
 *  prompt to go back to), else the armed edit, else null. */
export function useBacktrackHint(): null | string {
  const R = useT().prompt.rewind
  const prime = useStore($backtrackPrime)
  const pending = useStore($pendingRewind)

  if (prime?.count) {
    return R.prime
  }

  return pending ? R.pending(String(pending.target.turn)) : null
}

interface FocusRowScrollerProps {
  active: boolean
  /** Transcript rows; `offsets` has one more entry, the end of the last row. */
  count: number
  offsets: ArrayLike<number>
  restore: () => boolean
  row: number
  scrollRef: RefObject<null | ScrollBoxHandle>
}

interface RewindFocusScrollerProps {
  messages: readonly Msg[]
  offsets: ArrayLike<number>
  scrollRef: RefObject<null | ScrollBoxHandle>
}
