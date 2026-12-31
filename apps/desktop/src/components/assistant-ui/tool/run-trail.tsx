import { ChevronDownIcon } from 'lucide-react'
import { Children, type CSSProperties, isValidElement, type ReactNode } from 'react'

/**
 * Step-aware scroll duration from the tool-call motion spec (`tool-call-motion.md`):
 * - Step 1: 0ms (starts centered without an entrance animation)
 * - Steps 2–3: 650ms
 * - Step 4: 595ms
 * - Step 5: 530ms
 * - Step 6: 450ms
 * - Step 7+: 370ms
 */
export function trailScrollDurationMs(visibleCount: number): number {
  if (visibleCount <= 1) {
    return 0
  }

  if (visibleCount <= 3) {
    return 650
  }

  if (visibleCount === 4) {
    return 595
  }

  if (visibleCount === 5) {
    return 530
  }

  if (visibleCount === 6) {
    return 450
  }

  return 370
}

type TrailPosition = 'center' | 'next' | 'offscreen' | 'prev'

function trailPosition(visibleIndex: number, activeIndex: number): TrailPosition {
  const delta = visibleIndex - activeIndex

  if (delta === 0) {
    return 'center'
  }

  if (delta === -1) {
    return 'prev'
  }

  if (delta === 1) {
    return 'next'
  }

  return 'offscreen'
}

/**
 * Scrolling-row live tool reel (`tool-call-motion.md`).
 *
 * Keeps the active logo, service name and action sharp in the center of a
 * stationary 56px masked viewport (23px row pitch) while the track shifts
 * upward one row per tool call. The progress counter (without a fabricated
 * denominator) and keyboard-operable disclosure chevron stay stationary on the
 * right.
 *
 * For chat runs (`!summarized`), this ALWAYS renders one stable wrapper tree
 * (bar -> viewport -> `[data-tool-steps]` reel -> keyed row wrapper) regardless
 * of row count or whether `active` is true or false, so React never unmounts or
 * remounts tool rows and keyboard focus is preserved across every transition.
 *
 * Summarized record views (`summarized`) keep the plain direct-child grid that
 * record-view CSS expects.
 */
export function ToolRunTrail({
  active,
  children,
  instant,
  onToggleExpand,
  silentFlags,
  summarized
}: {
  active: boolean
  children: ReactNode
  instant?: boolean
  onToggleExpand?: () => void
  silentFlags?: readonly boolean[]
  summarized?: boolean
}) {
  if (summarized) {
    return (
      <div className="grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)" data-tool-steps="">
        {children}
      </div>
    )
  }

  const rows = Children.toArray(children)
  const visibleIndices: number[] = []
  let visibleCount = 0

  for (let index = 0; index < rows.length; index++) {
    if (silentFlags?.[index]) {
      visibleIndices.push(-1)
    } else {
      visibleIndices.push(visibleCount)
      visibleCount += 1
    }
  }

  const engaged = active && visibleCount >= 2
  const activeVisibleIndex = engaged ? visibleCount - 1 : 0
  const durationMs = instant ? 0 : trailScrollDurationMs(visibleCount)

  return (
    <div className={engaged ? 'tool-trail-bar flex min-w-0 max-w-full items-center gap-2' : 'min-w-0 max-w-full'}>
      <div
        className={engaged ? 'tool-trail min-w-0 flex-1' : 'min-w-0 max-w-full'}
        data-tool-trail={engaged ? '' : undefined}
        data-tool-trail-faded={engaged ? '' : undefined}
        data-tool-trail-instant={engaged && instant ? '' : undefined}
      >
        <div
          className={
            engaged
              ? 'tool-trail__reel grid grid-cols-1 min-w-0 max-w-full'
              : 'grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)'
          }
          data-tool-steps=""
          style={
            engaged
              ? ({
                  '--tool-trail-duration': `${durationMs}ms`,
                  '--tool-trail-offset': activeVisibleIndex
                } as CSSProperties)
              : undefined
          }
        >
          {rows.map((row, index) => {
            const silent = silentFlags?.[index] === true
            const visibleIndex = visibleIndices[index]
            const pos = engaged && !silent ? trailPosition(visibleIndex, activeVisibleIndex) : undefined
            const hiddenFromAt = engaged && !silent && pos !== 'center'

            return (
              <div
                aria-hidden={hiddenFromAt || undefined}
                className={silent ? 'contents' : engaged ? 'tool-trail__row' : 'min-w-0'}
                data-tool-trail-pos={pos}
                inert={hiddenFromAt || undefined}
                key={isValidElement(row) ? (row.key ?? index) : index}
              >
                {row}
              </div>
            )
          })}
        </div>
      </div>
      {engaged && (
        <div className="tool-trail__chrome flex shrink-0 items-center gap-1.5" data-tool-trail-chrome="">
          <span
            aria-hidden="true"
            className="text-[length:calc(0.6875rem*var(--conversation-meta-scale,1))] tabular-nums text-(--conversation-scaffold-meta)"
            data-tool-trail-counter=""
          >
            {visibleCount}
          </span>
          {onToggleExpand && (
            <button
              aria-expanded={false}
              aria-label={`Show all ${visibleCount} steps`}
              className="tool-trail__toggle inline-flex size-5 items-center justify-center rounded-sm text-(--conversation-scaffold-meta) transition-colors hover:text-(--ui-text-primary) focus-visible:outline-2 focus-visible:outline-(--ui-focus-ring)"
              data-tool-trail-toggle=""
              onClick={onToggleExpand}
              type="button"
            >
              <ChevronDownIcon className="size-3.5" />
            </button>
          )}
        </div>
      )}
    </div>
  )
}
