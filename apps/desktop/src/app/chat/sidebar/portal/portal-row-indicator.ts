import { type CSSProperties, type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { sessionDotLabel } from '@/app/chat/session-status-dot'
import type { Translations } from '@/i18n'
import type { InterfaceMode } from '@/store/interface-mode'
import type { SessionDotState } from '@/store/session-dot-state'

import type { TypeLabelSegment } from './portal-type-label'

type RowCopy = Translations['sidebar']['row']

const TITLE_REVEAL_DURATION_MS = 650

function reducedMotionActive(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-renderer-animations-paused')) {
    return true
  }

  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches
  }

  return false
}

/** What a running row (working, stalled, delegating, background) says about itself, in the copy its
 *  status label shows and its accessible name repeats; null for the states that show something else.
 *  Live subagents speak over everything else. A script that outlived the turn is named as one: the
 *  agent itself is no longer working. */
export function rowRunningStatusText(
  state: SessionDotState,
  activeSubagents: number,
  mode: InterfaceMode,
  r: RowCopy
): null | string {
  if (state !== 'working' && state !== 'stalled' && state !== 'delegating' && state !== 'background') {
    return null
  }

  if (activeSubagents > 0) {
    return mode === 'simple' ? r.statusDelegatingSimple(activeSubagents) : r.statusDelegatingAdvanced(activeSubagents)
  }

  return state === 'background' ? r.statusBackground : r.statusWorking
}

/** The state a row's leading mark draws. A script left running must not hide a reply nobody has read;
 *  the label beside it still names the script. */
export const rowMarkState = (state: SessionDotState, unread: boolean): SessionDotState =>
  state === 'background' && unread ? 'unread' : state

/** What the row's accessible name says about it: the status label, then anything only the mark shows. */
export function rowStateLabel(
  state: SessionDotState,
  unread: boolean,
  activeSubagents: number,
  mode: InterfaceMode,
  r: RowCopy
): string | undefined {
  const mark = rowMarkState(state, unread)
  const label = rowRunningStatusText(state, activeSubagents, mode, r) ?? sessionDotLabel(state, r)

  return mark === state ? label : `${label}, ${sessionDotLabel(mark, r)}`
}

/** Build the right-hand label segments for a Portal sidebar chat row (HADESK-284 § 1 & § 5). */
export function buildRowStatusSegments(
  state: SessionDotState,
  activeSubagents: number,
  mode: InterfaceMode,
  ageText: string,
  r: RowCopy
): TypeLabelSegment[] {
  const running = rowRunningStatusText(state, activeSubagents, mode, r)

  if (running !== null) {
    return [{ text: running, tone: 'brand' }]
  }

  if (state === 'needs-input') {
    return [{ text: mode === 'simple' ? r.statusNeedsYou : r.statusNeedsInput, tone: 'attention' }]
  }

  return [{ text: ageText, tone: 'muted' }]
}

interface RevealState {
  delayMs: number
  fromPx: number
  toPx: number
}

interface PendingReveal {
  delayMs: number
  prevWidth: number
  seq: number
}

// One ResizeObserver serves every sidebar row: its callback reads `contentRect.width`, which the
// browser computed with the layout it already did, so recording a row's title width never forces
// a synchronous layout (HADESK-1008). The WeakMap lets an unmounted row's entry go with the row.
const titleWidthListeners = new WeakMap<Element, (width: number) => void>()
let sharedTitleObserver: { ctor: typeof ResizeObserver; observer: ResizeObserver } | null = null

/** Record `el`'s width through the shared observer; returns the teardown. */
function observeTitleWidth(el: Element, onWidth: (width: number) => void): () => void {
  titleWidthListeners.set(el, onWidth)

  const ctor = typeof ResizeObserver === 'undefined' ? undefined : ResizeObserver

  if (!ctor) {
    return () => titleWidthListeners.delete(el)
  }

  // Test stubs replace the global class between files; a cached observer made from the previous
  // one would silently stop delivering.
  if (sharedTitleObserver?.ctor !== ctor) {
    sharedTitleObserver?.observer.disconnect()
    sharedTitleObserver = {
      ctor,
      observer: new ctor(entries => {
        for (const entry of entries) {
          titleWidthListeners.get(entry.target)?.(entry.contentRect.width)
        }
      })
    }
  }

  sharedTitleObserver.observer.observe(el)

  return () => {
    titleWidthListeners.delete(el)
    sharedTitleObserver?.observer.unobserve(el)
  }
}

export interface TitleRevealMaskState {
  onTransitionStart: (delayMs: number) => void
  revealing: boolean
  titleRef: RefObject<HTMLSpanElement | null>
  titleStyle: CSSProperties | undefined
}

/** Smoothly reveals newly uncovered title text with a 32px soft mask edge over 650ms
 *  when the trailing status label shrinks (HADESK-284 § 2). */
export function useTitleRevealMask(): TitleRevealMaskState {
  const titleRef = useRef<HTMLSpanElement | null>(null)
  // The title's width as of the row's last commit. The label calls `onTransitionStart` from a layout
  // effect of the commit that already laid out its new, shorter text, so the title has widened by then;
  // the width to reveal from is this record, taken before the label changed. Only a resize (or the
  // one mount read below when there is no ResizeObserver) writes it — never a render.
  const committedWidthRef = useRef(0)
  const [pending, setPending] = useState<PendingReveal | null>(null)
  const [reveal, setReveal] = useState<RevealState | null>(null)

  const onTransitionStart = useCallback((revealAtMs: number) => {
    const prevWidth = committedWidthRef.current

    if (prevWidth > 0 && !reducedMotionActive()) {
      setPending(cur => ({ delayMs: revealAtMs, prevWidth, seq: (cur?.seq ?? 0) + 1 }))
    }
  }, [])

  useLayoutEffect(() => {
    if (!pending) {
      return
    }

    const el = titleRef.current

    if (!el) {
      return
    }

    const nextWidth = el.clientWidth

    if (nextWidth > pending.prevWidth + 4 && el.scrollWidth > pending.prevWidth) {
      setReveal({ delayMs: pending.delayMs, fromPx: pending.prevWidth + 32, toPx: nextWidth })
    }
  }, [pending])

  // One observation for the row's lifetime. The old dependency-less layout effect read
  // `clientWidth` after every render of every row — a forced synchronous layout across the whole
  // sidebar on each commit (HADESK-1008). Without ResizeObserver (minimal jsdom), seed once on
  // mount so the reveal still has a width to start from.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- DOM measurement cache written from a resize callback, not an atom mirror.
  useEffect(() => {
    const el = titleRef.current

    if (!el) {
      return
    }

    if (typeof ResizeObserver === 'undefined') {
      committedWidthRef.current = el.clientWidth

      return
    }

    return observeTitleWidth(el, width => {
      committedWidthRef.current = width
    })
  }, [])

  useEffect(() => {
    if (!reveal) {
      return
    }

    const timer = window.setTimeout(() => setReveal(null), reveal.delayMs + TITLE_REVEAL_DURATION_MS + 32)

    return () => window.clearTimeout(timer)
  }, [reveal])

  const titleStyle: CSSProperties | undefined = reveal
    ? ({
        '--rv-from': `${reveal.fromPx}px`,
        '--rv-to': `${reveal.toPx}px`,
        animationDelay: `${reveal.delayMs}ms`
      } as CSSProperties)
    : undefined

  return {
    onTransitionStart,
    revealing: reveal !== null,
    titleRef,
    titleStyle
  }
}
