import { type Dispatch, type SetStateAction, startTransition, useEffect, useRef } from 'react'

/**
 * Pages a reader scrolled back through (Show earlier, top-edge paging) stay
 * mounted only while they read them. Back at the live bottom every mounted row
 * still pays for each streaming flush: on a 250-turn tool-heavy chat read back
 * to its start, 190 mounted turns (127k DOM nodes) streamed at 23fps with 18
 * long tasks in 8s, against 59fps on the same chat freshly opened. So a reader
 * who rests at the live bottom drops back to one pane page, the state a fresh
 * open of the chat already has, and the released turns stay one Show earlier
 * away. Only a pause counts, so touching the bottom on the way back up keeps
 * the pages.
 *
 * The release is ONE commit. Stepping it a backfill page per frame measured
 * worse: every step restyles the whole remaining transcript, so 18 ~100ms
 * frames replaced one ~360ms frame.
 */
export const SCROLLBACK_RELEASE_DELAY_MS = 1500

export const shouldReleaseScrollback = ({
  followingBottom,
  paneBudget,
  paneVisible,
  renderBudget
}: {
  followingBottom: boolean
  paneBudget: number
  paneVisible: boolean
  renderBudget: number
}): boolean => followingBottom && paneVisible && renderBudget > paneBudget

interface ScrollbackReleaseOptions {
  followingBottom: boolean
  paneBudget: number
  paneVisible: boolean
  renderBudget: number
  setRenderBudget: Dispatch<SetStateAction<number>>
  /** True while something else owns the budget or the reader's rows: an unsettled load, a pending
   *  restore anchor, an in-flight window page, or a transcript text selection. */
  isBusy: () => boolean
}

/**
 * Release scrolled-back pages once the reader rests at the live bottom. The cut
 * lands as a transition at the TOP of the transcript while the view is pinned
 * at the bottom, so use-stick-to-bottom keeps following; nothing here writes
 * scrollTop. A busy moment waits another delay instead of giving up.
 */
export function useScrollbackRelease({
  followingBottom,
  isBusy,
  paneBudget,
  paneVisible,
  renderBudget,
  setRenderBudget
}: ScrollbackReleaseOptions): void {
  const release = shouldReleaseScrollback({ followingBottom, paneBudget, paneVisible, renderBudget })
  const isBusyRef = useRef(isBusy)
  isBusyRef.current = isBusy

  useEffect(() => {
    if (!release) {
      return
    }

    let timer = 0

    const attempt = () => {
      if (isBusyRef.current()) {
        timer = window.setTimeout(attempt, SCROLLBACK_RELEASE_DELAY_MS)

        return
      }

      startTransition(() => setRenderBudget(budget => Math.min(budget, paneBudget)))
    }

    timer = window.setTimeout(attempt, SCROLLBACK_RELEASE_DELAY_MS)

    return () => window.clearTimeout(timer)
  }, [paneBudget, release, setRenderBudget])
}
