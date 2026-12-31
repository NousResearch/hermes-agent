import { Children, type CSSProperties, isValidElement, type ReactNode } from 'react'

/**
 * A 2-row faded trail for a live chat tool run (past + active, never fake future).
 *
 * For chat runs (`!summarized`), this ALWAYS renders one stable wrapper tree
 * (outer container -> `[data-tool-steps]` reel -> keyed row wrapper) regardless
 * of row count or whether `active` is true or false. Toggling clipping, mask,
 * transform offset, `aria-hidden` and `inert` without changing the element tree
 * guarantees React never unmounts or remounts tool rows, preserving keyboard
 * focus, stateful tool instances, and drawer open/close animations.
 *
 * Summarized record views (`summarized`) keep the plain direct-child grid that
 * record-view CSS expects.
 */
export function ToolRunTrail({
  active,
  children,
  instant,
  silentFlags,
  summarized
}: {
  active: boolean
  children: ReactNode
  instant?: boolean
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
  const offset = engaged ? Math.max(0, visibleCount - 2) : 0

  return (
    <div
      className={engaged ? 'tool-trail min-w-0 max-w-full' : 'min-w-0 max-w-full'}
      data-tool-trail={engaged ? '' : undefined}
      data-tool-trail-faded={engaged ? '' : undefined}
      data-tool-trail-instant={engaged && instant ? '' : undefined}
    >
      <div
        className={
          engaged
            ? 'tool-trail__reel grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)'
            : 'grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)'
        }
        data-tool-steps=""
        style={engaged ? ({ '--tool-trail-offset': offset } as CSSProperties) : undefined}
      >
        {rows.map((row, index) => {
          const silent = silentFlags?.[index] === true
          const visibleIndex = visibleIndices[index]
          const scrolledOut = engaged && !silent && visibleIndex < offset

          return (
            <div
              aria-hidden={scrolledOut || undefined}
              className={silent ? 'contents' : engaged ? 'tool-trail__row' : 'min-w-0'}
              inert={scrolledOut || undefined}
              key={isValidElement(row) ? (row.key ?? index) : index}
            >
              {row}
            </div>
          )
        })}
      </div>
    </div>
  )
}
