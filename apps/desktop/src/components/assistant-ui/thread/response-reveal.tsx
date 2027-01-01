import { type CSSProperties, type ReactNode, useEffect, useLayoutEffect, useRef, useState } from 'react'

export const RESPONSE_REVEAL_LINE_DURATION_MS = 320
export const RESPONSE_REVEAL_LINE_DELAY_MS = 120
export const RESPONSE_REVEAL_MAX_LINES = 12

const UNSUPPORTED_REVEAL_DESCENDANT_SELECTOR = 'video, audio, iframe, embed, object, canvas, pre, img, svg'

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

      if (typeof range.getClientRects !== 'function') {
        return []
      }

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

function buildSanitizedClone(source: HTMLElement): HTMLElement {
  const clone = source.cloneNode(true) as HTMLElement

  clone.classList.remove('response-reveal__content')
  clone.removeAttribute('id')
  clone.removeAttribute('data-reply-content')

  for (const el of clone.querySelectorAll('[id], [data-reply-content]')) {
    el.removeAttribute('id')
    el.removeAttribute('data-reply-content')
  }

  clone.setAttribute('aria-hidden', 'true')
  clone.inert = true

  return clone
}

/**
 * Mounts an inert, `aria-hidden` DOM clone of `source` clipped to one visual
 * line band `[top, bottom]` and animates the content itself (`-7px -> 0px`,
 * `opacity 0.15 -> 1`, `inset(0 0 100% 0) -> inset(0 0 0 0)`). Because it
 * animates real content rather than background-colored overlays, it works on
 * opaque themes, Portal artwork, and transparent Glass surfaces alike.
 */
function VisualLineSlice({
  band,
  containerHeight,
  index,
  source
}: {
  band: VisualLineBand
  containerHeight: number
  index: number
  source: HTMLElement
}) {
  const slotRef = useRef<HTMLDivElement | null>(null)

  useLayoutEffect(() => {
    const slot = slotRef.current

    if (!slot) {
      return
    }

    const clone = buildSanitizedClone(source)

    slot.replaceChildren(clone)

    return () => {
      slot.replaceChildren()
    }
  }, [source])

  const bottomInset = Math.max(0, containerHeight - band.bottom)

  return (
    <div
      className="response-reveal__slice"
      data-response-reveal-line={index}
      style={
        {
          clipPath: `inset(${band.top}px 0 ${bottomInset}px 0)`
        } as CSSProperties
      }
    >
      <div
        className="response-reveal__slice-inner"
        ref={slotRef}
        style={
          {
            '--response-line-delay': `${index * RESPONSE_REVEAL_LINE_DELAY_MS}ms`
          } as CSSProperties
        }
      />
    </div>
  )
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
  const contentRef = useRef<HTMLDivElement | null>(null)
  const [revealState, setRevealState] = useState<null | {
    height: number
    lines: VisualLineBand[]
    source: HTMLElement
    width: number
  }>(null)
  const triggeredRef = useRef(false)

  useLayoutEffect(() => {
    if (!enabled || instant || triggeredRef.current) {
      return
    }

    const root = containerRef.current
    const content = contentRef.current

    if (!root || !content) {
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

    const startReveal = (): boolean => {
      if (content.querySelector(UNSUPPORTED_REVEAL_DESCENDANT_SELECTOR)) {
        triggeredRef.current = true

        return true
      }

      const rect = content.getBoundingClientRect()
      const lines = measureVisualLines(content)

      if (lines.length === 0 || rect.height <= 0) {
        return false
      }

      if (lines.length > RESPONSE_REVEAL_MAX_LINES) {
        triggeredRef.current = true

        return true
      }

      triggeredRef.current = true
      setRevealState({
        height: rect.height,
        lines,
        source: content,
        width: Math.round(rect.width)
      })

      return true
    }

    if (startReveal()) {
      return
    }

    // MarkdownTextSurface defers text updates via useDeferredValue; retry once
    // on the next frame so lines that land right at completion still animate.
    const raf = window.requestAnimationFrame(() => {
      if (!triggeredRef.current) {
        startReveal()
        triggeredRef.current = true
      }
    })

    return () => {
      window.cancelAnimationFrame(raf)
    }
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
      data-slot="response-reveal"
      ref={containerRef}
      style={active && revealState ? ({ minHeight: `${revealState.height}px` } as CSSProperties) : undefined}
    >
      <div className={active ? 'response-reveal__content' : undefined} ref={contentRef}>
        {children}
      </div>
      {active && revealState && (
        <div aria-hidden="true" className="response-reveal__slices pointer-events-none absolute inset-0 select-none">
          {revealState.lines.map((band, index) => (
            <VisualLineSlice
              band={band}
              containerHeight={revealState.height}
              index={index}
              key={`${band.top}:${band.bottom}`}
              source={revealState.source}
            />
          ))}
        </div>
      )}
    </div>
  )
}
