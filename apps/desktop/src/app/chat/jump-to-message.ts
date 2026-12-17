// Jump-to-message for the sidebar search results.
//
// The transcript already owns a reveal pipeline: `useTimelineReveal` answers
// TIMELINE_REVEAL_EVENT on a viewport by finding (or page-loading) a durable row
// and reporting the mounted message id back. The sidebar has no React handle on
// that component tree, so this module drives the same event from the DOM — the
// same door the timeline rail's own jump uses.
//
// Landing is TURN-shaped, not message-shaped: `[data-message-id]` exists only on
// user bubbles, so a hit inside an assistant/tool row reveals the turn its
// prompt owns and the matched words are found by marking the turn's text. That
// is why the scroll aims at the first visible mark rather than at the turn top —
// in a long answer the prompt sits thousands of pixels above the keyword.
import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from '@/components/assistant-ui/thread/timeline-data'

import { clearTermHighlights, highlightTerms } from './message-term-highlight'

const VIEWPORT = '[data-slot="aui_thread-viewport"]'
const SURFACE = '[data-session-anchor]'
const TURN = '[data-slot="aui_turn-pair"]'
const HIT_MARK = 'mark.search-hit-term'
const USER_BUBBLE = '[data-message-id]'

/** TEMPORARY measurement hook (jump-bug round 3): no-ops unless the probing
 *  script created window.__jumpTrace first. Removed once the failing path is
 *  pinned down. */
interface TraceWindow {
  __jumpTrace?: { ev: string; t: number;[key: string]: unknown }[]
}
const trace = (ev: string, data: Record<string, unknown> = {}) => {
  (window as unknown as TraceWindow).__jumpTrace?.push({ ev, t: Math.round(performance.now()), ...data })
}

/** ONE jump at a time. A newer click cancels the older one outright: the old
 *  loop kept re-dispatching every 250ms for its whole deadline, and every
 *  dispatch aborts the reveal already in flight on that viewport — so clicking
 *  several hits in a row landed on an EARLIER row (or nowhere), while the
 *  surface page-loaded the same around-window over and over. */
let activeJump: AbortController | null = null
let cancelActiveScroll: (() => void) | null = null
/** The reader scrolled/flashed a gesture during this jump: stop re-aiming. */
let userTookOver = false

const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>(resolve => {
    const done = () => {
      window.clearTimeout(timer)
      signal.removeEventListener('abort', done)
      resolve()
    }

    const timer = window.setTimeout(done, ms)

    signal.addEventListener('abort', done, { once: true })
  })

const visible = (element: HTMLElement) =>
  element.isConnected && element.getClientRects().length > 0 && element.offsetParent !== null

/** Surfaces showing this session. A session can be open in a tile AND in the
 *  workspace, and kept-alive panes hold other sessions, so the owner is matched
 *  by its stored id: dispatching into a surface that shows a DIFFERENT session
 *  made that transcript page-load around a row id it does not own (one click
 *  fanned out to every mounted pane — hundreds of wasted around-reads). */
function candidateViewports(sessionId: string | null): HTMLElement[] {
  const surfaces = [...document.querySelectorAll<HTMLElement>(SURFACE)].filter(
    surface =>
      visible(surface) &&
      (sessionId === null ||
        surface.dataset.sessionStoredId === sessionId ||
        surface.dataset.sessionAnchor === `session-tile:${sessionId}`)
  )

  // Focused surface first (the one the eye is on), tiles before the workspace.
  const rank = (surface: HTMLElement) =>
    (surface.hasAttribute('data-chat-unfocused') ? 2 : 0) +
    (surface.dataset.sessionAnchor === 'workspace' ? 1 : 0)

  const out: HTMLElement[] = []

  for (const surface of surfaces.sort((a, b) => rank(a) - rank(b))) {
    const viewport = surface.querySelector<HTMLElement>(VIEWPORT)

    if (viewport && visible(viewport) && !out.includes(viewport)) {
      out.push(viewport)
    }
  }

  return out
}

/** Ask one viewport to reveal a durable row; resolves with the mounted message
 *  id, or false when this surface does not own it. */
function requestReveal(
  viewport: HTMLElement,
  rowId: number,
  timeoutMs: number,
  outer: AbortSignal
): Promise<string | false> {
  const controller = new AbortController()
  const cancel = () => controller.abort()

  outer.addEventListener('abort', cancel, { once: true })

  return new Promise<string | false>(resolve => {
    let settled = false

    const finish = (value: string | false) => {
      if (settled) {
        return
      }

      settled = true
      window.clearTimeout(timer)
      outer.removeEventListener('abort', cancel)
      controller.abort()
      resolve(value)
    }

    const timer = window.setTimeout(() => finish(false), timeoutMs)

    if (outer.aborted) {
      finish(false)

      return
    }

    const detail: TimelineRevealRequest = {
      complete: finish,
      id: `history:${rowId}`,
      rowId,
      signal: controller.signal
    }

    viewport.dispatchEvent(new CustomEvent(TIMELINE_REVEAL_EVENT, { detail }))
  })
}

function flash(node: HTMLElement) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches

  if (reduced) {
    return
  }

  node.animate(
    [
      { boxShadow: 'inset 0 0 0 2px rgba(96, 165, 250, 0.9)', backgroundColor: 'rgba(96, 165, 250, 0.16)' },
      { boxShadow: 'inset 0 0 0 2px rgba(96, 165, 250, 0)', backgroundColor: 'rgba(96, 165, 250, 0)' }
    ],
    { duration: 1500, easing: 'ease-out' }
  )
}

/** Where the element sits inside the scroll content right now. Read live on
 *  every frame: a reveal swaps a whole page in and a render-budget raise mounts
 *  more turns ABOVE the target, so a destination measured once goes stale
 *  mid-flight and the jump lands short. */
const contentTop = (viewport: HTMLElement, element: HTMLElement) =>
  element.getBoundingClientRect().top - viewport.getBoundingClientRect().top + viewport.scrollTop

/** Height of the pinned "your question" bubble at the top of the transcript.
 *  That bubble is `position: sticky` (~58px collapsed, ~103px expanded), so any
 *  point aimed at `viewportTop + 96` lands UNDER it and reads as "the jump never
 *  moved": the keyword is painted, just behind the question. Measured live,
 *  because the header grows when the prompt is multi-line. */
function stickyCover(viewport: HTMLElement) {
  const box = viewport.getBoundingClientRect()
  let cover = 0

  for (const node of viewport.querySelectorAll<HTMLElement>('[class*="sticky"]')) {
    const style = getComputedStyle(node)

    if (style.position !== 'sticky' && style.position !== 'fixed') {
      continue
    }

    const rect = node.getBoundingClientRect()

    if (rect.height === 0 || rect.bottom <= box.top || rect.top > box.top + 8) {
      continue
    }

    cover = Math.max(cover, rect.bottom - box.top)
  }

  return cover
}

/** Eased scroll identical to the timeline rail's jump, then a snap phase that
 *  keeps re-aiming while late layout (deferred markdown, budget growth) moves
 *  the target. User input cancels it, and so does a newer jump. */
function scrollIntoViewport(viewport: HTMLElement, element: HTMLElement, offset: number) {
  // A newer aim (turn → mark) replaces this one instead of racing it frame by
  // frame: two rAF writers on one scrollTop read as a stutter, and the loser
  // leaves the view between the two targets.
  cancelActiveScroll?.()

  const start = viewport.scrollTop
  const goalNow = () => Math.max(0, contentTop(viewport, element) - offset)

  if (Math.abs(goalNow() - start) < 2) {
    trace('aim-skip', { goal: Math.round(goalNow()), start: Math.round(start) })

    return
  }

  // A long jump (a hit far above the mounted page) cannot be eased: the
  // stick-to-bottom hook rewrites scrollTop every frame and wins the race, so the
  // view springs back to the newest message. Drive every ancestor scroller at
  // once, then place the element at `offset` from the top.
  if (Math.abs(goalNow() - start) > viewport.clientHeight * 2) {
    trace('aim-jump', { goal: Math.round(goalNow()), start: Math.round(start) })
    element.scrollIntoView({ block: 'start' })

    const top = element.getBoundingClientRect().top - viewport.getBoundingClientRect().top

    viewport.scrollBy(0, top - offset)

    return
  }

  trace('aim-start', { goal: Math.round(goalNow()), start: Math.round(start) })

  const duration = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 200
  const began = performance.now()
  let frame = 0
  let frames = 0
  let stable = 0
  let stopped = false

  const stop = () => {
    if (stopped) {
      return
    }

    stopped = true
    cancelAnimationFrame(frame)
    viewport.removeEventListener('wheel', onInput)
    viewport.removeEventListener('touchstart', onInput)
    viewport.removeEventListener('pointerdown', onInput)

    if (cancelActiveScroll === stop) {
      cancelActiveScroll = null
    }
  }

  const onInput = () => {
    trace('aim-input')
    userTookOver = true
    stop()
  }

  const finish = () => {
    stop()
  }

  viewport.addEventListener('wheel', onInput, { passive: true })
  viewport.addEventListener('touchstart', onInput, { passive: true })
  viewport.addEventListener('pointerdown', onInput, { passive: true })
  cancelActiveScroll = stop

  const settle = () => {
    if (stopped) {
      return
    }

    const delta = goalNow() - viewport.scrollTop

    if (Math.abs(delta) <= 1) {
      stable += 1

      if (stable >= 3) {
        finish()

        return
      }
    } else {
      stable = 0
      trace('aim-write', { delta: Math.round(delta), st: Math.round(viewport.scrollTop) })
      viewport.scrollTop += delta
    }

    frames += 1

    // Late layout (streamdown mounts, budget raises on big around-pages) keeps
    // moving the target for seconds; a short cap abandoned the chase mid-flight
    // and parked the view short of the mark. Stability (3 quiet frames) still
    // ends the aim early on a settled page.
    if (frames > 240) {
      finish()

      return
    }

    frame = requestAnimationFrame(settle)
  }

  const step = (now: number) => {
    if (stopped) {
      return
    }

    const progress = duration ? Math.min(1, (now - began) / duration) : 1
    viewport.scrollTop = start + (goalNow() - start) * (1 - (1 - progress) ** 3)

    if (progress < 1) {
      frame = requestAnimationFrame(step)

      return
    }

    frames = 0
    settle()
  }

  frame = requestAnimationFrame(step)
}

/** The first mark the reader can actually see. Collapsed tool blocks and
 *  virtualized rows keep their text in the DOM with no layout box, so a naive
 *  `querySelector(mark)` can aim at something invisible. */
function firstVisibleMark(root: HTMLElement, skipPromptEcho: boolean): HTMLElement | null {
  const marks = [...root.querySelectorAll<HTMLElement>(HIT_MARK)].filter(mark => mark.getClientRects().length > 0)

  if (!skipPromptEcho) {
    return marks[0] ?? null
  }

  // An assistant/tool hit usually repeats the word in the prompt above it; land
  // in the answer, not on the question the reader already wrote.
  return marks.find(mark => !mark.closest(USER_BUBBLE)) ?? marks[0] ?? null
}

interface MarkOptions {
  onMarked?: (mark: HTMLElement) => void
  /** Skip matches inside the turn's prompt bubble. */
  skipPromptEcho: boolean
  /** The thread viewport, used to widen the search when the turn holds no match. */
  viewport: HTMLElement
}

/** Mark the query terms inside the landed turn and hand back the first visible
 *  mark. The turn may still be painting right after the reveal (and React
 *  re-renders — a budget raise, a virtualized row materializing — take our marks
 *  with it), so a bounded series of passes re-applies and re-reports. */
function markTerms(
  resolveTurn: () => HTMLElement | null,
  terms: readonly string[],
  signal: AbortSignal,
  options: MarkOptions
) {
  if (!terms.length) {
    return
  }

  const timers: number[] = []

  const stop = () => {
    for (const timer of timers) {
      window.clearTimeout(timer)
    }
  }

  const run = () => {
    if (signal.aborted || userTookOver) {
      trace('pass-dead', { aborted: signal.aborted, tookOver: userTookOver })

      return
    }

    // Re-resolve on EVERY pass instead of holding the node we aimed at. Aiming
    // at a deep hit makes the transcript swap its page ~60ms later (scrollHeight
    // collapses, scrollTop drops to 0) and that swap replaces the turn element —
    // a chain holding the old node then early-returns forever, which is exactly
    // the "mark exists, term 8511px above the viewport, no scroll writes at all"
    // trace. The anchor bubble survives the swap, so re-resolving finds the new
    // turn and the later passes re-mark and re-aim.
    const node = resolveTurn()

    if (!node) {
      trace('pass-no-node')

      return
    }

    let added = 0

    if (!node.querySelector(HIT_MARK)) {
      // Whether the page already carries marks — read BEFORE any highlightTerms
      // call: those clear every mark in the document first, so a check placed
      // after one can only ever see "none". Placed after, it made every pass
      // of a markless turn re-insert the whole page's marks, and repeated
      // clicks buried the renderer in that churn (render-process-gone).
      const pageHasMarks = options.viewport.querySelector(HIT_MARK) !== null
      const text = (node.textContent ?? '').toLowerCase()
      const holdable = terms.some(term => {
        const needle = term.trim().toLowerCase()

        return needle !== '' && text.includes(needle)
      })

      // A turn whose text cannot hold the match (a neighbouring prompt resolved
      // for an archived hit, an image-only message) must not re-run the marking:
      // highlightTerms would first WIPE the page-wide marks the earlier pass
      // inserted and then add nothing. Only mark the turn when it can actually
      // hold a term or the page is empty.
      const wiped = holdable || !pageHasMarks

      if (wiped) {
        added = highlightTerms(node, terms)
      }

      if (added === 0) {
        // The words may sit inside collapsed tool output, which renders no text
        // until its disclosure opens. Open the rows once; a later pass re-marks
        // the turn once their payload mounts.
        expandCollapsedToolRows(node)

        if (wiped) {
          // The wipe (or an empty page) took the page-wide marks: re-insert
          // them BOUNDED — an around-page can hold thousands of occurrences
          // and only the first visible one matters for landing.
          highlightTerms(options.viewport, terms, 30000, { limit: MAX_PAGE_MARKS })
        }
      }
    }

    // Report on EVERY pass, not only when the element is new: late layout (a
    // budget raise, streamdown mounts) moves an already-reported mark after its
    // aim settled, and without a fresh report nothing re-aims — the reader is
    // left parked at the bottom of the session with the match off-screen.
    // Reporting a mark that is already readable is free: onMarked no-ops while
    // the mark sits inside the readable band.
    const scope = node.querySelector(HIT_MARK) ? node : options.viewport
    const mark = firstVisibleMark(scope, options.skipPromptEcho)

    trace('pass', {
      added,
      marksInNode: node.querySelectorAll(HIT_MARK).length,
      reported: mark !== null,
      conn: node.isConnected,
      tag: node.tagName,
      cls: (node.className || '').toString().slice(0, 50)
    })

    if (mark) {
      options.onMarked?.(mark)
    }
  }

  signal.addEventListener('abort', stop, { once: true })

  // Two late passes force the match into view even when every earlier aim lost
  // to a page swap or to React restoring the scroll position: by 5s and 7s the
  // transcript has settled, so a hard centered snap is what the reader needs —
  // the alternative is a mark that exists 3000px above the viewport.
  const passes: { delay: number; snap: boolean }[] = [
    { delay: 0, snap: false },
    { delay: 60, snap: false },
    { delay: 300, snap: false },
    { delay: 900, snap: false },
    { delay: 2000, snap: false },
    { delay: 3500, snap: false },
    { delay: 5000, snap: true },
    { delay: 7000, snap: true }
  ]

  for (const { delay, snap } of passes) {
    if (delay === 0) {
      run()

      continue
    }

    timers.push(
      window.setTimeout(() => {
        run()

        if (!snap || signal.aborted || userTookOver) {
          return
        }

        const scope = resolveTurn() ?? options.viewport
        const mark = scope.querySelector<HTMLElement>(HIT_MARK) ?? options.viewport.querySelector<HTMLElement>(HIT_MARK)

        if (!mark) {
          return
        }

        const box = options.viewport.getBoundingClientRect()
        const rect = mark.getBoundingClientRect()
        const cover = stickyCover(options.viewport)

        if (rect.top >= box.top + cover + 8 && rect.bottom <= box.bottom) {
          return
        }

        trace('snap', { top: Math.round(rect.top), cover: Math.round(cover) })

        // Hard snap on purpose: the stick-to-bottom hook rewrites scrollTop every
        // frame, so an eased aim loses the race and the view springs back to the
        // newest message. scrollIntoView() drives every ancestor scroller at once
        // and wins; the sticky header is corrected right after, on the same frame.
        mark.scrollIntoView({ block: 'center' })

        const settled = mark.getBoundingClientRect()
        const floor = box.top + landingOffset(options.viewport)

        if (settled.top < floor) {
          options.viewport.scrollBy(0, settled.top - floor)
        }
      }, delay)
    )
  }
}

/** 96px of context above the keyword, so the match is not glued to the frame. */
const MARK_OFFSET = 96

/** Landing distance from the top of the transcript. The pinned question header is
 *  58px collapsed and ~103px expanded, and it EXPANDS after the aim (the pointer
 *  lands in the transcript), so an offset measured in the collapsed state leaves
 *  the keyword under it — the "it did not jump" report. Keep a floor above the
 *  expanded height plus breathing room. */
function landingOffset(viewport: HTMLElement) {
  return Math.max(MARK_OFFSET, stickyCover(viewport) + 32, 176)
}

/** Cap on the page-wide highlight (the fallback for a match outside the landed
 *  turn). An around-page can hold thousands of occurrences; re-wrapping all of
 *  them — once per pass, per click — is the DOM churn that crashed the renderer
 *  on repeated clicks. Only the first visible mark matters for landing. */
const MAX_PAGE_MARKS = 50

/** A hit inside collapsed tool output has no text nodes to mark: the payload
 *  only mounts once the row's disclosure opens. Open the rows (the same toggle
 *  the reader would click) so a later marking pass can find the words. Bounded:
 *  a turn with a dozen rows opens at most these. */
const MAX_TOOL_ROWS_TO_OPEN = 8

function expandCollapsedToolRows(node: HTMLElement): void {
  const toggles = node.querySelectorAll<HTMLButtonElement>("button[aria-expanded='false']")

  for (const toggle of [...toggles].slice(0, MAX_TOOL_ROWS_TO_OPEN)) {
    if (toggle.closest('[data-slot="tool-block"]') !== null) {
      toggle.click()
    }
  }
}

/**
 * Reveal one durable message row in whichever chat surface is showing its
 * session, then land on the matched words. Waits for a surface to mount, so
 * callers can fire it in the same tick as the open/resume click.
 *
 * Resolves false when nothing mounted the row (truncated/compacted away, or the
 * session never opened) — the caller may keep the session open as a fallback.
 */
export async function revealMessageByRowId(
  rowId: number,
  options: {
    role?: string | null
    sessionId?: string | null
    terms?: readonly string[]
    timeoutMs?: number
  } = {}
): Promise<boolean> {
  if (!Number.isSafeInteger(rowId) || rowId <= 0) {
    return false
  }

  activeJump?.abort()
  cancelActiveScroll?.()

  // A newer click starts from a clean slate: the older jump's marks are wiped
  // by the next highlightTerms call anyway, but that call can be seconds away
  // (the reveal has to land first), and rapid clicks would carry several mark
  // sets at once.
  clearTermHighlights()

  const controller = new AbortController()

  activeJump = controller
  userTookOver = false

  const { signal } = controller
  const sessionId = options.sessionId ?? null
  const terms = options.terms ?? []
  const deadline = performance.now() + (options.timeoutMs ?? 12000)

  // A surface answers at most twice per jump: the first dispatch is the real
  // attempt, the second covers a page that was still mounting when it answered.
  // Unbounded re-dispatch is what queued hundreds of identical around-reads.
  const attempts = new Map<HTMLElement, { anchor: string; count: number }>()
  let delay = 100

  trace('jump-start', { rowId, sessionId, role: options.role ?? null, terms: terms.length })

  while (!signal.aborted && performance.now() < deadline) {
    for (const viewport of candidateViewports(sessionId)) {
      if (signal.aborted) {
        return false
      }

      const anchor = viewport.closest<HTMLElement>(SURFACE)?.dataset.sessionAnchor ?? ''
      const seen = attempts.get(viewport)
      const count = seen && seen.anchor === anchor ? seen.count : 0

      if (count >= 2) {
        continue
      }

      attempts.set(viewport, { anchor, count: count + 1 })

      const remaining = deadline - performance.now()

      if (remaining <= 0) {
        break
      }

      trace('dispatch', { rowId, anchor, attempt: count + 1 })

      const revealed = await requestReveal(viewport, rowId, Math.min(6000, remaining), signal)

      trace('revealed', { rowId, revealed })

      if (signal.aborted) {
        return false
      }

      if (!revealed) {
        continue
      }

      const bubble = viewport.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(revealed)}"]`)

      if (!bubble) {
        trace('no-bubble', { revealed })

        continue
      }

      // Mark and aim at the whole TURN, not the anchor bubble: the bubble is
      // `position: sticky`, so its rect lies about its content offset the moment
      // it pins, and the answer that matched the query is a SIBLING of it.
      const turn = bubble.closest<HTMLElement>(TURN) ?? bubble

      trace('landing', {
        revealed,
        turnKind: turn === bubble ? 'standalone' : 'pair',
        turnTop: Math.round(turn.getBoundingClientRect().top - viewport.getBoundingClientRect().top),
        st: Math.round(viewport.scrollTop)
      })

      // Put the turn at the top first so the reader sees where they landed even
      // if the match never paints (collapsed tool output). The flash runs with
      // the scroll rather than at its end — the aim is replaced by the mark
      // pass a frame later, which would cancel the end-of-animation callback.
      flash(turn)
      scrollIntoViewport(viewport, turn, landingOffset(viewport))

      // The turn element does not survive a page swap, so hand the passes a
      // resolver (see markTerms) instead of the node captured here.
      const resolveTurn = () => {
        const anchor = viewport.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(revealed)}"]`)

        return anchor ? (anchor.closest<HTMLElement>(TURN) ?? anchor) : null
      }

      markTerms(resolveTurn, terms, signal, {
        onMarked: mark => {
          if (signal.aborted || userTookOver) {
            return
          }

          const box = viewport.getBoundingClientRect()
          const rect = mark.getBoundingClientRect()
          const cover = stickyCover(viewport)

          // Already readable where it landed: never nudge the view for it. The
          // pinned question header counts as covered, not as readable space.
          if (rect.top >= box.top + cover + 24 && rect.bottom <= box.bottom - 24) {
            return
          }

          trace('onMarked-aim', {
            rectTop: Math.round(rect.top - box.top),
            cover: Math.round(cover),
            boxH: Math.round(box.height)
          })

          scrollIntoViewport(viewport, mark, landingOffset(viewport))
        },
        skipPromptEcho: (options.role ?? 'user') !== 'user',
        viewport
      })

      return true
    }

    // Nothing to ask (no surface shows this session yet) or every surface
    // answered: wait for the navigation/layout, backing off so a slow open never
    // turns into a request storm.
    await sleep(delay, signal)
    delay = Math.min(Math.round(delay * 1.6), 400)
  }

  trace('jump-fail', { rowId })

  return false
}
