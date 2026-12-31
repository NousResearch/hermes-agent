import { type CSSProperties, type ReactNode, useEffect, useLayoutEffect, useRef, useState } from 'react'

export const RESPONSE_REVEAL_LINE_DURATION_MS = 320
export const RESPONSE_REVEAL_LINE_DELAY_MS = 120

export interface VisualLineBand {
  bottom: number
  top: number
}

/**
 * Group rendered `Range.getClientRects()` text boxes inside `root` into
 * top-to-bottom visual line bands at the container's current width.
 *
 * Returns coordinates relative to `root`'s top edge so callers can reserve
 * height and drive line-by-line clipping reveals based on actual wrapping.
 */
export function measureVisualLines(root: HTMLElement): VisualLineBand[] {
  const doc = root.ownerDocument

  if (typeof doc.createTreeWalker !== 'function' || typeof doc.createRange !== 'function') {
    return []
  }

  const rootRect = root.getBoundingClientRect()
  const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const rawRects: VisualLineBand[] = []
  let node = walker.nextNode()

  while (node) {
    if (node.nodeValue && node.nodeValue.trim().length > 0) {
      const range = doc.createRange()

      range.selectNodeContents(node)
      const clientRects = range.getClientRects()

      for (let i = 0; i < clientRects.length; i++) {
        const rect = clientRects[i]

        if (rect.height > 0 && rect.width > 0) {
          rawRects.push({
            bottom: rect.bottom - rootRect.top,
            top: rect.top - rootRect.top
          })
        }
      }
    }

    node = walker.nextNode()
  }

  if (rawRects.length === 0) {
    return []
  }

  rawRects.sort((a, b) => a.top - b.top)

  const bands: VisualLineBand[] = []
  const tolerancePx = 4

  for (const rect of rawRects) {
    const prev = bands.at(-1)

    if (prev && Math.abs(rect.top - prev.top) <= tolerancePx) {
      prev.top = Math.min(prev.top, rect.top)
      prev.bottom = Math.max(prev.bottom, rect.bottom)
    } else {
      bands.push({ bottom: rect.bottom, top: rect.top })
    }
  }

  return bands
}

/**
 * Line-by-line response reveal (`tool-call-motion.md`).
 *
 * When a turn with tool work settles into its final reply, reveals the rendered
 * response one wrapped visual line at a time (320ms/line, `lineIndex * 120ms`
 * stagger, `-7px -> 0px`, `opacity 0.15 -> 1`, `inset(0 0 100% 0) -> inset(0 0 0 0)`).
 *
 * - Reserves the final height before animating so there is zero layout shift.
 * - Keeps the real DOM text selectable and single-instance for screen readers.
 * - Cancels immediately and shows final text if the container width changes
 *   mid-reveal, or whenever reduced motion / instant mode is active.
 */
export function ResponseLineReveal({
  children,
  enabled,
  instant
}: {
  children: ReactNode
  enabled: boolean
  instant?: boolean
}) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const [revealState, setRevealState] = useState<null | {
    height: number
    lines: VisualLineBand[]
    width: number
  }>(null)
  const triggeredRef = useRef(false)

  useLayoutEffect(() => {
    if (!enabled || instant || triggeredRef.current) {
      return
    }

    const root = containerRef.current

    if (!root) {
      return
    }

    const reduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (reduced) {
      triggeredRef.current = true

      return
    }

    const rect = root.getBoundingClientRect()
    const lines = measureVisualLines(root)

    triggeredRef.current = true

    if (lines.length === 0 || rect.height <= 0) {
      return
    }

    setRevealState({
      height: rect.height,
      lines,
      width: Math.round(rect.width)
    })
  }, [enabled, instant])

  useEffect(() => {
    if (!revealState) {
      return
    }

    const root = containerRef.current
    const totalMs =
      (revealState.lines.length - 1) * RESPONSE_REVEAL_LINE_DELAY_MS + RESPONSE_REVEAL_LINE_DURATION_MS + 40
    const timer = window.setTimeout(() => {
      setRevealState(null)
    }, totalMs)

    let observer: ResizeObserver | null = null

    if (root && typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(entries => {
        const entry = entries[0]

        if (!entry) {
          return
        }

        const nextWidth = Math.round(entry.contentRect.width)

        if (nextWidth > 0 && Math.abs(nextWidth - revealState.width) > 1) {
          setRevealState(null)
        }
      })
      observer.observe(root)
    }

    return () => {
      window.clearTimeout(timer)
      observer?.disconnect()
    }
  }, [revealState])

  const active = Boolean(revealState) && !instant

  return (
    <div
      className={active ? 'response-reveal relative min-w-0' : 'min-w-0'}
      data-response-reveal={active ? 'active' : undefined}
      ref={containerRef}
      style={active && revealState ? ({ minHeight: `${revealState.height}px` } as CSSProperties) : undefined}
    >
      <div className={active ? 'response-reveal__content' : undefined}>{children}</div>
      {active && revealState && (
        <div aria-hidden="true" className="response-reveal__masks pointer-events-none absolute inset-0">
          {revealState.lines.map((line, index) => (
            <div
              className="response-reveal__line"
              data-response-reveal-line={index}
              key={`${line.top}:${line.bottom}`}
              style={
                {
                  '--response-line-delay': `${index * RESPONSE_REVEAL_LINE_DELAY_MS}ms`,
                  height: `${Math.max(1, line.bottom - line.top)}px`,
                  top: `${line.top}px`
                } as CSSProperties
              }
            />
          ))}
        </div>
      )}
    </div>
  )
}
