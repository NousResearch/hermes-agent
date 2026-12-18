import { useCallback, useMemo, useRef, useState } from 'react'
import { type GetTargetScrollTop, useStickToBottom } from 'use-stick-to-bottom'

// The stick library also reports “at bottom” within 70px and re-locks on
// shrink. Neither means a reader has returned to the end. Gate its target
// synchronously (including pending animation frames), and publish the same
// decision to the jump button, paging and scrollback release.
export function useReaderHold(
  historical: boolean,
  resolve: GetTargetScrollTop,
  hasTranscriptTextSelection: (el: HTMLElement | null) => boolean
) {
  const [reading, setReading] = useState(false)
  const history = useRef(historical)
  history.current = historical
  const hold = useMemo(
    () => ({
      active: false,
      // 'clearance': latched only by composer-dock growth while parked at the
      // end (keeps the reading line still, but is not the reader leaving).
      cause: 'scroll' as 'scroll' | 'clearance',
      set(value: boolean, cause: 'scroll' | 'clearance' = 'scroll') {
        if (this.active !== value) {
          this.active = value
          this.cause = value ? cause : 'scroll'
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
  // A hold latched only by composer-dock (clearance) growth keeps the reading
  // line still while parked at the end; the reader did not leave the end, so
  // it must not flip isAtBottom / show the jump pill.
  const isAtBottom = stick.isAtBottom && !(reading && hold.cause !== 'clearance')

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

  return { hold, reading, stick, isAtBottom, scrollToBottomUnlessSelecting }
}

export type ReaderHold = ReturnType<typeof useReaderHold>['hold']
