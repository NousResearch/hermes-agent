import { atom } from 'nanostores'
import { type GetTargetScrollTop } from 'use-stick-to-bottom'

// DOM is bounded by a render-cost budget, not a message/turn count. The
// currency is `messagePaintWeight`: what a turn actually MOUNTS, which is what
// the grouping decides rather than what the payload weighs. A settled run of
// twelve reads is one grey summary line, a thought is one collapsed
// disclosure, a hoisted `todo` is nothing — while a diff, an image card or a
// wall of markdown really does build DOM and is charged for it.
//
// Pricing by payload instead had the budget counting work that never mounts:
// one tool-heavy turn measured 84-281 units of tool JSON that painted as a
// dozen one-line summaries, so a session spent the whole page in two or three
// turns and offered "Show earlier" over a screen and a half of transcript.
//
// "Show earlier" prepends another page; whole turns stay intact so the sticky
// human bubble never loses its turn. This is the long-session perf lever WITHOUT
// a virtualizer — pure rendering, never touches scrollTop, so it can't fight
// use-stick-to-bottom (the single scroll owner).
//
// 600 units ≈ 10-20 agentic turns on measured real sessions (a tool-heavy turn
// prices at 30-90, a plain exchange at 5-10), and a whole session of ordinary
// work now fits one page instead of paging three times to reach its start.
// What the DOM can hold is bounded above by the store window regardless
// (TRANSCRIPT_WINDOW_BUDGET), so this cannot admit more than one window's
// content.
export const RENDER_BUDGET = 600
// Every mounted transcript list registers here (see the mount effect). The
// budget above is sized for ONE full-height pane; a grid split shows several
// panes at once, each a fraction of the screen — yet each was still mounting
// the full budget. Four visible panes meant 4x the mounted message fibers,
// and every streaming flush pays selector re-runs and React commit traversal
// over ALL of them — measured as the 4-zone collapse in the long-session
// matrix (worst-second 8fps while 1-2 zones held 50+). Sharing the budget
// keeps "screens of scrollback" constant instead of "turns per pane": a pane
// gets its proportional share of the page (MIN_VISIBLE_GROUPS still floors the
// turn count regardless of weight).
// Panes that already backfilled keep their mounted content when the count
// changes — the share only caps where NEW backfills stop.
export const $mountedTranscriptPanes = atom(0)
// Never offer "Show earlier" over fewer turns than this, however heavy they
// are. A weight-only cut on a session of enormous turns put the button two
// turns from the bottom, where it reads as broken rather than as paging — the
// user has not been given enough transcript to have gone looking for more. The
// store window caps what the DOM can reach at all, so a floor here stays
// bounded.
export const MIN_VISIBLE_GROUPS = 8
// Synchronous remount commit. A parked tab mounts this many paint-units before
// the first frame; applyTarget then forces layout of exactly those rows, and
// that layout is the tab-switch frame. At 20 every one of 24 switches measured
// 520–688ms. At 8 the max was 451ms and the longest task did not regress. At 4
// the max was 365ms, but the following BACKFILL_STEP commit became the longest
// task (974ms). 8 is also the smallest budget that still mounts two ordinary
// turns (about 4 units each): the walk includes the newest turn even when it
// alone outweighs the budget, so the first screen is never empty, and a second
// light turn that lands in the same commit stays on screen.
export const FIRST_PAINT_BUDGET = 8
// A hot-hidden transcript is retained for instant tab return, but keeping its
// full scrollback mounted defeats the bounded pane cache. Preserve only the
// live tail while hidden; revealing it resumes stepped backfill.
export const HIDDEN_TRANSCRIPT_RENDER_BUDGET = 40
// The trim is deferred this long: a flip back unmounts nothing, and the switch commit tears nothing down.
export const HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS = 2000

export const transcriptPaneBudget = (mountedPanes: number, hidden: boolean): number =>
  hidden ? HIDDEN_TRANSCRIPT_RENDER_BUDGET : Math.ceil(RENDER_BUDGET / Math.max(1, mountedPanes))

// Units the backfill adds per committed step once the deferred first paint is
// in (see the backfill effect). A 60-unit step produced ~10 visible prepend
// frames after the first-paint retune (#83681). 290 fills a 600-unit page in
// two interruptible commits — still well under the measured 780ms single-jump
// freeze.
export const BACKFILL_STEP = 290

// Next render budget for one backfill commit. Anything still under the
// synchronous paint climbs only up to it — a +BACKFILL_STEP jump off a smaller
// commit is the long task the 4-unit trial hit. From the paint upward, steps
// are BACKFILL_STEP and never shrink a budget "Show earlier" already raised.
export const nextTranscriptBackfillBudget = (renderBudget: number, paneBudget: number): number => {
  if (renderBudget >= paneBudget) {
    return renderBudget
  }

  const step = renderBudget < FIRST_PAINT_BUDGET ? FIRST_PAINT_BUDGET - renderBudget : BACKFILL_STEP

  return Math.min(paneBudget, renderBudget + step)
}

// Auto-spent budget pages while a parked reading offset waits for the tree
// to cover it (see the grow effect). The real bound is the transcript
// itself; this only stops a truncated-window fetch that never lands from
// re-arming forever.
export const PARKED_OFFSET_MAX_PAGES = 96

/** Keys that mean "take the viewport back" mid-jump. */
export const SMOOTH_JUMP_TAKEOVER_KEYS: Record<string, true> = {
  ' ': true,
  ArrowUp: true,
  Home: true,
  PageUp: true,
  Spacebar: true
}

export const transcriptBackfillFrameCount = (
  firstPaint = FIRST_PAINT_BUDGET,
  step = BACKFILL_STEP,
  budget = RENDER_BUDGET
): number => Math.ceil(Math.max(0, budget - firstPaint) / step)

// Browsers may quantize a requested scrollTop to a nearby device-pixel
// boundary. use-stick-to-bottom otherwise compares the lower actual value to
// the integer target forever, re-requesting the same instant scroll every
// frame. Treat a subpixel remainder as achieved; larger gaps still follow new
// streamed content normally.
export const SCROLL_TARGET_EPSILON_PX = 0.5

// True while the user holds a non-collapsed text selection inside the
// transcript. use-stick-to-bottom only pauses for a selection while the mouse
// button is still down — a selection that persists after mouse-up must also
// pin the viewport, or streaming growth yanks it out from under the user
// (#115464). A collapsed caret (or a selection outside the transcript, e.g.
// in the composer) never pins.
export function hasTranscriptTextSelection(scrollElement?: Element | null): boolean {
  if (typeof document === 'undefined') {
    return false
  }

  const selection = document.getSelection()

  // Check DOM range collapse before `selection.isCollapsed`: in Blink,
  // `DOMSelection.isCollapsed` triggers a synchronous style/layout update on a
  // dirty transcript even when the caret is collapsed in the composer.
  if (
    !selection ||
    selection.rangeCount === 0 ||
    (selection.rangeCount === 1 && selection.getRangeAt(0).collapsed) ||
    selection.isCollapsed
  ) {
    return false
  }

  if (!scrollElement) {
    return true
  }

  const { anchorNode, focusNode } = selection

  return Boolean((anchorNode && scrollElement.contains(anchorNode)) || (focusNode && scrollElement.contains(focusNode)))
}

export const resolveThreadScrollTarget: GetTargetScrollTop = (targetScrollTop, { scrollElement }) => {
  if (hasTranscriptTextSelection(scrollElement)) {
    return scrollElement.scrollTop
  }

  const currentScrollTop = scrollElement.scrollTop
  const remaining = targetScrollTop - currentScrollTop

  return remaining >= 0 && remaining <= SCROLL_TARGET_EPSILON_PX ? currentScrollTop : targetScrollTop
}

/** Near-bottom slack for a run-start snap. Wider than the subpixel epsilon
 *  use-stick-to-bottom uses for resize follow — a follow-up sent a line or two
 *  off the bottom should still track, but a reader in history must not yank. */
export const RUN_START_SNAP_THRESHOLD_PX = 64

export function shouldSnapOnRunStart(remainingPx: number, thresholdPx = RUN_START_SNAP_THRESHOLD_PX): boolean {
  return remainingPx < thresholdPx
}

// True when the pin-to-bottom settle should re-arm. A same-session refresh
// (transcript briefly emptied and repopulated under the same key) must keep
// the reader's position; only a session switch or a cold-load arrival re-pins.
export function shouldRePinOnTranscriptReload(opts: { sessionSwitched: boolean; settledNonEmpty: boolean }): boolean {
  return opts.sessionSwitched || !opts.settledNonEmpty
}
