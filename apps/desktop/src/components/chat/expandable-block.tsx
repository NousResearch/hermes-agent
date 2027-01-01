'use client'

import { type ReactNode, useCallback, useRef, useState } from 'react'

import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'

interface ExpandableBlockProps {
  children: ReactNode
  className?: string
  /** Show the whole block until the reader folds it. The reader's own choice always wins. */
  defaultExpanded?: boolean
  /** Fade the text itself instead of laying the chat surface's colour over it, for a block that lies
   *  on the bare chat background: that one differs per shell and theme and can be a picture. */
  fadesContent?: boolean
  /** Told before the block changes height because the reader opened or folded it. */
  onToggle?: (opening: boolean) => void
}

/** The edges where content is cut off, and the classes that fade the text there. */
function cutEdges(below: boolean, belowAtEnd: boolean, aside: boolean, asideAtEnd: boolean) {
  const bottom = below && !belowAtEnd
  const right = aside && !asideAtEnd

  return {
    bottom,
    right,
    mask: cn(bottom && 'mask-b-from-[calc(100%-1.75rem)]', right && 'mask-r-from-[calc(100%-1.25rem)]')
  }
}

export function ExpandableBlock({
  children,
  className,
  defaultExpanded = false,
  fadesContent = false,
  onToggle
}: ExpandableBlockProps) {
  const { t } = useI18n()
  const innerRef = useRef<HTMLDivElement>(null)
  const [choice, setChoice] = useState<boolean | null>(null)
  const expanded = choice ?? defaultExpanded
  const [overflowing, setOverflowing] = useState(false)
  const [verticalAtEnd, setVerticalAtEnd] = useState(false)
  const [horizontalOverflowing, setHorizontalOverflowing] = useState(false)
  const [horizontalAtEnd, setHorizontalAtEnd] = useState(false)

  // Measure inside ResizeObserver timing only (layout is clean there). A
  // synchronous mount-time scrollHeight read forces a reflow per instance,
  // and a tool-heavy transcript mounts dozens of these on a session switch.
  const measure = useCallback(() => {
    const el = innerRef.current

    if (el) {
      setOverflowing(el.scrollHeight > 121)
      setVerticalAtEnd(el.scrollTop + el.clientHeight >= el.scrollHeight - 1)
      // The sideways cue belongs to the browser host, whose code fences are
      // sized to their longest line (shiki-highlighter.tsx) and whose touch
      // screens show no scrollbar. Native Desktop keeps main's block.
      const hasHorizontalOverflow = hostHas('sidewaysCodeFences') && el.scrollWidth > el.clientWidth + 1

      setHorizontalOverflowing(hasHorizontalOverflow)
      setHorizontalAtEnd(!hasHorizontalOverflow || el.scrollLeft + el.clientWidth >= el.scrollWidth - 1)
    }
  }, [])

  const handleScroll = useCallback(() => {
    const el = innerRef.current

    if (!el) {
      return
    }

    setVerticalAtEnd(el.scrollTop + el.clientHeight >= el.scrollHeight - 1)

    if (!horizontalOverflowing) {
      return
    }

    setHorizontalAtEnd(el.scrollLeft + el.clientWidth >= el.scrollWidth - 1)
  }, [horizontalOverflowing])

  useResizeObserver(measure, innerRef)

  const toggle = () => {
    onToggle?.(!expanded)
    setChoice(!expanded)
  }

  const cut = cutEdges(overflowing && !expanded, verticalAtEnd, horizontalOverflowing, horizontalAtEnd)
  const toggleLabel = expanded ? t.common.collapse : t.common.expand

  return (
    <>
      <div className="relative">
        <div
          className={cn(
            // `scrollbar-overlay` opts out of the app-wide classic thin gutters so
            // this scroller keeps platform overlay bars (no always-on track).
            // Collapsed is a 7.5rem preview; expanded is natural height so the
            // block never keeps a wheel-scroll trap inside itself.
            'scrollbar-overlay overflow-y-auto overflow-x-auto',
            expanded ? 'max-h-none' : 'max-h-[7.5rem]',
            fadesContent && cut.mask,
            className
          )}
          data-horizontal-overflow={horizontalOverflowing ? '' : undefined}
          onScroll={handleScroll}
          ref={innerRef}
        >
          {children}
        </div>
        {cut.right && !fadesContent && (
          <div
            aria-hidden
            className="pointer-events-none absolute inset-y-0 right-0 w-5 bg-linear-to-l from-[var(--expandable-fade-from,var(--ui-chat-surface-background))] to-transparent"
            data-slot="expandable-horizontal-fade"
          />
        )}
        {overflowing && !expanded && (
          // The fade is a pure overflow cue and must not intercept pointer events:
          // it spans the full bottom edge (over the horizontal scrollbar of a wide
          // code block AND the block's last line), so making it clickable killed
          // both sideways scrolling and text selection. Keep the fade
          // `pointer-events-none` and pin the only clickable target — a compact
          // toggle — to the right edge, clear of the draggable scrollbar track.
          //
          // The gradient itself only belongs there while content is clipped below
          // it: scrolled to the last line of the 7.5rem preview, there is nothing
          // left to dissolve into, so the final line draws at full opacity and the
          // expand toggle stays. An expanded block renders no fade at all.
          <div
            className={cn(
              'pointer-events-none absolute inset-x-0 bottom-0 flex h-7 justify-end',
              cut.bottom &&
                !fadesContent &&
                'bg-linear-to-t from-[var(--expandable-fade-from,var(--ui-chat-surface-background))] to-transparent'
            )}
            data-slot="expandable-bottom-fade"
          >
            <button
              aria-expanded={expanded}
              aria-label={toggleLabel}
              className="pointer-events-auto flex h-7 w-9 cursor-pointer items-end justify-center pb-1 text-muted-foreground/70 transition-colors hover:text-foreground"
              onClick={toggle}
              type="button"
            >
              <ChevronDown className="size-3.5 transition-transform" />
            </button>
          </div>
        )}
      </div>
      {overflowing && expanded && (
        // Expanded content is at natural height: a bottom overlay or fade would
        // sit on the final line. The collapse control sits below the relative
        // wrapper so the sideways fade's `inset-y-0` never stretches over it.
        <div className="flex justify-end" data-slot="expandable-expanded-toggle">
          <button
            aria-expanded={expanded}
            aria-label={toggleLabel}
            className="flex h-7 w-9 cursor-pointer items-center justify-center text-muted-foreground/70 transition-colors hover:text-foreground"
            onClick={toggle}
            type="button"
          >
            <ChevronDown className="size-3.5 rotate-180 transition-transform" />
          </button>
        </div>
      )}
    </>
  )
}
