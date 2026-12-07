import {
  type CSSProperties,
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore
} from 'react'

/**
 * Motion contract for a tool drawer (HADESK-328).
 *
 * The height rides ONE element as a measured pixel value — never
 * `grid-template-rows`, never `max-height`, and never a transform. Heights are
 * read from the mounted body (or the element's computed height mid-motion) so
 * a click during a transition reverses from wherever the drawer actually is.
 * `height: auto` is only ever the resting state after the open animation has
 * landed, so streaming content can still grow the body while it is open.
 */
export const TOOL_DRAWER_HEIGHT_MS = 460
export const TOOL_DRAWER_OPEN_OPACITY_MS = 300
export const TOOL_DRAWER_OPEN_OPACITY_DELAY_MS = 120
export const TOOL_DRAWER_CLOSE_OPACITY_MS = 380
export const TOOL_DRAWER_SUMMARY_CROSSFADE_MS = 160
/** The next step's line ("Thinking") lands just before the drawer finishes. */
export const TOOL_DRAWER_LANDED_MS = 390
export const TOOL_DRAWER_HEIGHT_EASE = 'cubic-bezier(0.45, 0, 0.25, 1)'
export const TOOL_DRAWER_OPACITY_EASE = 'cubic-bezier(0.4, 0, 0.6, 1)'

export type DrawerPhase = 'closed' | 'closing' | 'open' | 'opening'

export function drawerAnimationsPaused(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-renderer-animations-paused')) {
    return true
  }

  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches
  }

  return false
}

let motionInstantSnapshot: boolean | null = null
const motionListeners = new Set<() => void>()
let motionObserver: MutationObserver | null = null
let motionMedia: MediaQueryList | null = null

function readMotionInstant(): boolean {
  // With no mounted drawer there is no observer keeping the cache honest, so
  // a test or a window that toggled the switch while the transcript was away
  // must be read fresh.
  if (motionListeners.size === 0 || motionInstantSnapshot === null) {
    motionInstantSnapshot = drawerAnimationsPaused()
  }

  return motionInstantSnapshot
}

function notifyMotionInstant() {
  motionInstantSnapshot = drawerAnimationsPaused()

  for (const listener of motionListeners) {
    listener()
  }
}

/**
 * One document-level watcher for every drawer: a transcript can hold dozens of
 * rows, and each one installing its own MutationObserver/media-query listener
 * would be a real cost for a boolean that is identical everywhere.
 */
function subscribeMotionInstant(listener: () => void): () => void {
  motionListeners.add(listener)

  if (motionListeners.size === 1 && typeof window !== 'undefined') {
    motionObserver ??=
      typeof MutationObserver === 'function'
        ? new MutationObserver(notifyMotionInstant)
        : null
    motionObserver?.observe(document.documentElement, {
      attributeFilter: ['data-renderer-animations-paused']
    })
    motionMedia ??= typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null
    motionMedia?.addEventListener?.('change', notifyMotionInstant)
  }

  return () => {
    motionListeners.delete(listener)

    if (motionListeners.size === 0) {
      motionObserver?.disconnect()
      motionObserver = null
      motionMedia?.removeEventListener?.('change', notifyMotionInstant)
      motionMedia = null
    }
  }
}

/**
 * `true` when the drawer must land instantly: OS reduced motion or the
 * renderer's animations-paused switch (a backgrounded window, a capture).
 * Auto-retract still runs — only the motion is skipped.
 */
export function useDrawerMotionInstant(): boolean {
  return useSyncExternalStore(subscribeMotionInstant, readMotionInstant, () => false)
}

function readHeight(el: HTMLElement | null): number {
  if (!el) {
    return 0
  }

  const rect = el.getBoundingClientRect?.()
  const measured = rect && Number.isFinite(rect.height) && rect.height > 0 ? rect.height : el.scrollHeight

  return Number.isFinite(measured) && measured > 0 ? measured : 0
}

function readOpacity(el: HTMLElement | null): number {
  if (!el || typeof window === 'undefined' || typeof window.getComputedStyle !== 'function') {
    return 1
  }

  const parsed = Number.parseFloat(window.getComputedStyle(el).opacity)

  return Number.isFinite(parsed) ? parsed : 1
}

interface DrawerStyleInput {
  height: number | 'auto'
  instant: boolean
  opacity: number
  phase: DrawerPhase
}

/** The inline transition/high/opacity triple the drawer element carries. */
export function drawerStyle({ height, instant, opacity, phase }: DrawerStyleInput): CSSProperties {
  if (instant) {
    return {
      height: height === 'auto' ? 'auto' : `${height}px`,
      opacity,
      overflow: 'hidden',
      transition: 'none'
    }
  }

  const transition =
    phase === 'opening'
      ? `height ${TOOL_DRAWER_HEIGHT_MS}ms ${TOOL_DRAWER_HEIGHT_EASE}, opacity ${TOOL_DRAWER_OPEN_OPACITY_MS}ms ease-out ${TOOL_DRAWER_OPEN_OPACITY_DELAY_MS}ms`
      : phase === 'closing'
        ? `height ${TOOL_DRAWER_HEIGHT_MS}ms ${TOOL_DRAWER_HEIGHT_EASE}, opacity ${TOOL_DRAWER_CLOSE_OPACITY_MS}ms ${TOOL_DRAWER_OPACITY_EASE}`
        : 'none'

  return {
    height: height === 'auto' ? 'auto' : `${height}px`,
    opacity,
    overflow: 'hidden',
    transition
  }
}

export interface ToolDrawerBodyProps {
  children: ReactNode
  /**
   * The header toggle. When a retract starts while focus is inside the body,
   * focus moves here before the body is made inert and unmounted.
   */
  focusRef?: RefObject<HTMLButtonElement | null>
  /**
   * Force this drawer's motion to land instantly. Used when the collapse is a
   * layout hand-off (a run growing into its ticker), not a user-facing close.
   */
  instant?: boolean
  /** True while the drawer is open. Collapsed content is never rendered. */
  open: boolean
}

/**
 * The animated height/opacity body of a tool row or run.
 *
 * Mounted only while open (and for the close animation). On open the body
 * measures its natural height, animates `0 → px`, then rests at `auto` so
 * streaming content can grow it. On close it reads the CURRENT computed height
 * first, so a mid-motion click reverses from where the drawer visually is
 * instead of snapping. The focused-inside case hands focus back to the header
 * toggle synchronously, before the content turns inert.
 */
export function ToolDrawerBody({ children, focusRef, instant: forceInstant, open }: ToolDrawerBodyProps) {
  const instant = useDrawerMotionInstant() || Boolean(forceInstant)
  const outerRef = useRef<HTMLDivElement>(null)
  const innerRef = useRef<HTMLDivElement>(null)
  const wasOpen = useRef(open)
  const run = useRef(0)
  const frame = useRef<number | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const landingTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [mounted, setMounted] = useState(open)
  const [height, setHeight] = useState<number | 'auto'>(open ? 'auto' : 0)
  const [opacity, setOpacity] = useState(open ? 1 : 0)
  const [phase, setPhase] = useState<DrawerPhase>(open ? 'open' : 'closed')
  // The frame at which the outgoing content has visually landed and the next
  // step's summary line owns the space, 70ms before the height transition ends.
  const [landed, setLanded] = useState(!open)

  const cancel = () => {
    run.current += 1

    if (frame.current !== null) {
      cancelAnimationFrame(frame.current)
      frame.current = null
    }

    if (timer.current !== null) {
      clearTimeout(timer.current)
      timer.current = null
    }

    if (landingTimer.current !== null) {
      clearTimeout(landingTimer.current)
      landingTimer.current = null
    }
  }

  useLayoutEffect(() => {
    if (open === wasOpen.current) {
      return
    }

    wasOpen.current = open

    if (!open) {
      const body = outerRef.current

      // Focus inside a drawer that is about to leave has nowhere to live.
      if (body && typeof document !== 'undefined' && body.contains(document.activeElement)) {
        focusRef?.current?.focus()
      }
    }

    cancel()

    if (instant) {
      setMounted(open)
      setHeight(open ? 'auto' : 0)
      setOpacity(open ? 1 : 0)
      setPhase(open ? 'open' : 'closed')
      setLanded(!open)

      return
    }

    const current = run.current

    if (open) {
      // A click while the drawer is still closing reverses from the frame on
      // screen; a fresh open starts at 0. `outerRef` exists in the first case.
      const from = outerRef.current
      setMounted(true)
      setPhase('opening')
      setLanded(false)
      setHeight(from ? readHeight(from) : 0)
      setOpacity(from ? Math.min(1, Math.max(0, readOpacity(from))) : 0)

      // Measure only after the body has painted at height 0. The inner
      // wrapper keeps its natural height inside the clipped outer element.
      frame.current = requestAnimationFrame(() => {
        if (run.current !== current) {
          return
        }

        const target = readHeight(innerRef.current)
        setHeight(target)
        setOpacity(1)

        timer.current = setTimeout(() => {
          if (run.current === current) {
            setPhase('open')
            setHeight('auto')
          }
        }, TOOL_DRAWER_HEIGHT_MS)
      })

      return
    }

    // Reverse from the height and opacity currently on screen. `height` may
    // still be `auto` — read the painted value before pinning it to pixels.
    const fromHeight = readHeight(outerRef.current) || readHeight(innerRef.current)
    setPhase('closing')
    setHeight(fromHeight)
    setOpacity(readOpacity(outerRef.current))

    frame.current = requestAnimationFrame(() => {
      if (run.current !== current) {
        return
      }

      // Flush the pinned pixel height before asking for 0. Without this read
      // the browser folds `auto → 0px` into one style change and the 460ms
      // height curve never runs; the drawer snaps shut on frame 0.
      void outerRef.current?.offsetHeight

      setHeight(0)
      setOpacity(0)

      landingTimer.current = setTimeout(() => {
        if (run.current === current) {
          setLanded(true)
        }
      }, TOOL_DRAWER_LANDED_MS)

      timer.current = setTimeout(() => {
        if (run.current === current) {
          setMounted(false)
          setPhase('closed')
        }
      }, TOOL_DRAWER_HEIGHT_MS)
    })
  }, [focusRef, instant, open])

  useEffect(() => cancel, [])

  if (!mounted) {
    return null
  }

  return (
    <div
      aria-hidden={!open || undefined}
      data-drawer-landed={landed && !open ? '' : undefined}
      data-drawer-open={open ? '' : undefined}
      data-drawer-phase={phase}
      data-slot="tool-drawer-body"
      inert={open ? undefined : true}
      ref={outerRef}
      style={drawerStyle({ height, instant, opacity, phase })}
    >
      <div data-slot="tool-drawer-inner" ref={innerRef}>
        {children}
      </div>
    </div>
  )
}

/**
 * A summary line whose text crossfades when it changes (160ms end to end).
 *
 * The run summary moves from present to past tense as the agent starts its
 * next step; swapping the string outright read as a flicker. The first half of
 * the crossfade fades the old line, then the new one fades in. Under reduced
 * motion the swap is instant.
 */
export function DrawerSummary({
  className,
  instant,
  live,
  text
}: {
  className?: string
  instant: boolean
  live: boolean
  text: string
}) {
  const [shown, setShown] = useState(text)
  const [fading, setFading] = useState(false)

  useEffect(() => {
    if (shown === text) {
      return
    }

    if (instant) {
      setShown(text)
      setFading(false)

      return
    }

    setFading(true)
    const timer = setTimeout(() => {
      setShown(text)
      setFading(false)
    }, TOOL_DRAWER_SUMMARY_CROSSFADE_MS / 2)

    return () => clearTimeout(timer)
  }, [instant, shown, text])

  return (
    <span
      className={className}
      data-drawer-summary=""
      style={{
        display: 'block',
        opacity: fading ? 0 : 1,
        transition: instant ? 'none' : `opacity ${TOOL_DRAWER_SUMMARY_CROSSFADE_MS / 2}ms ease-out`
      }}
    >
      {live ? <span className="shimmer">{shown}</span> : shown}
    </span>
  )
}
