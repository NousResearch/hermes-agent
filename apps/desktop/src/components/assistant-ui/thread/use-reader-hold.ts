import { type RefObject, useCallback, useMemo, useRef, useState } from 'react'
import { type GetTargetScrollTop, useStickToBottom } from 'use-stick-to-bottom'

import { readThreadScrollResizeMetrics, threadScrollEndTolerance, threadScrollTranscriptHeight } from '@/store/thread-scroll'

import { threadScrollDistanceFromElement } from './use-thread-bottom-follow'

// The stick library also reports “at bottom” within 70px and re-locks on
// shrink. Neither means a reader has returned to the end. Gate its target
// synchronously (including pending animation frames), and publish the same
// decision to the jump button, paging and scrollback release.
export function useReaderHold(
  historical: boolean,
  resolve: GetTargetScrollTop,
  hasTranscriptTextSelection: (el: HTMLElement | null) => boolean
) {
  /** The composer's space under the last message. It is not transcript, so it never counts as something new. */
  const clearanceRef = useRef<HTMLDivElement>(null)
  const [reading, setReading] = useState(false)
  const history = useRef(historical)
  history.current = historical
  const hold = useMemo<ReaderHold>(
    () => ({
      active: false,
      // Only a direct scroll can make a hold eligible for a near-tail send.
      // Restored offsets, selections and timeline jumps stay put.
      set(value, readerScroll = false) {
        this.readerScroll = readerScroll
        this.fold = undefined
        this.replyStart = false
        if (this.active !== value) {
          this.active = value
          setReading(value)
        }
      }
    }),
    []
  )
  const targetScrollTop = useCallback<GetTargetScrollTop>(
    (target, context) => {
      if (history.current || hold.active) {
        return context.scrollElement.scrollTop
      }
      return resolve(target, context)
    },
    [hold, resolve]
  )

  // use-stick-to-bottom owns scrollTop (single writer): follow while locked,
  // escape on user scroll-up, re-lock at bottom. Snap instantly, not spring — a
  // spring can't tell live-token growth from a session-switch bulk relayout, and
  // chasing the latter reads as the view scrolling to random spots before
  // settling. Its refs hang off our own DOM so the sticky human bubbles survive.
  const stick = useStickToBottom({ initial: 'instant', resize: 'instant', targetScrollTop })
  const { scrollRef, scrollToBottom } = stick
  const isAtBottom = stick.isAtBottom && !reading

  // #115464: explicit snaps go through the same selection pin as the resize
  // follow above — without this a snap still flips isAtBottom and kicks an
  // animation while the user is selecting transcript text.
  const scrollToBottomUnlessSelecting = useCallback(
    (...args: Parameters<typeof scrollToBottom>) => {
      if (hold.active || hasTranscriptTextSelection(scrollRef.current)) {
        return undefined
      }

      return scrollToBottom(...args)
    },
    [hasTranscriptTextSelection, hold, scrollRef, scrollToBottom]
  )

  const onFoldToggle = useFoldHold(hold, scrollRef, clearanceRef)

  return { clearanceRef, hold, onFoldToggle, reading, stick, isAtBottom, scrollToBottomUnlessSelecting }
}

/**
 * A reader who opens a "Worked for" line or a long command answer at the end of the chat reads down from it. Following the grown
 * bottom would scroll the line they pressed out of view, so the view holds, and lets go again when the
 * line leaves it at the end (it was closed, or its rows fit), or when `foldHoldIsOver`.
 */
function useFoldHold(
  hold: ReaderHold,
  scrollRef: RefObject<HTMLElement | null>,
  clearanceRef: RefObject<HTMLElement | null>
): (opening: boolean) => void {
  return useCallback(
    (opening: boolean) => {
      const scroller = scrollRef.current

      if (opening && !hold.active && scroller) {
        const height = threadScrollTranscriptHeight(readThreadScrollResizeMetrics(scroller, clearanceRef.current))
        hold.set(true, true)
        hold.fold = { height, width: scroller.clientWidth }
      }

      requestAnimationFrame(() => {
        const el = scrollRef.current

        if (hold.fold && el && threadScrollDistanceFromElement(el) <= threadScrollEndTolerance()) {
          hold.set(false)
        }
      })
    },
    [clearanceRef, hold, scrollRef]
  )
}

/**
 * Whether no "Worked for" line or long command answer is open any more and the transcript is no taller than before the hold. A page
 * re-read while a line is open can leave the view short of the end after that, though the reader never moved.
 * Anything new below makes it taller, and the view stays where the reader is. At another width the text wraps
 * again and the heights no longer compare, so the view stays then too, as it does beside a line still open.
 */
export function foldHoldIsOver({ fold }: ReaderHold, scroller: HTMLElement, transcriptHeight: number): boolean {
  return (
    fold !== undefined &&
    scroller.clientWidth === fold.width &&
    transcriptHeight <= fold.height + threadScrollEndTolerance() &&
    !scroller.querySelector(
      '[data-slot="aui_turn-work-summary"] [aria-expanded="true"], [data-slot="aui_command-output"][data-opened]'
    )
  )
}

export interface ReaderHold {
  active: boolean
  /** Held by opening a "Worked for" line, not scrolled since: the reader's next send follows again.
   *  `height` and `width` are the transcript's from before it. */
  fold?: { height: number; width: number }
  readerScroll?: boolean
  /** Held at the start of a long reply (reply-start.ts), read on from there or not: the reader's next
   *  send follows again, from wherever in that reply they are. */
  replyStart?: boolean
  set(value: boolean, readerScroll?: boolean): void
}
