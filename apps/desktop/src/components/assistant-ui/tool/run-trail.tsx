import { Children, type CSSProperties, isValidElement, type ReactNode } from 'react'

/**
 * A 2-row faded trail for a live tool run (past + active, never fake future).
 *
 * While a multi-step run is actively streaming and no row drawer is open, this
 * clips the run to the last two calls: the previous settled call fades softly
 * at the top via an alpha mask (zero blur) while the current active call sits
 * crisp below it. Older rows slide smoothly up and out on a GPU transform.
 *
 * The moment the user opens any row drawer, or the run settles, `active` drops
 * to `false` and the full `[data-tool-steps]` list renders without clipping.
 */
export function ToolRunTrail({
  active,
  children,
  instant
}: {
  active: boolean
  children: ReactNode
  instant?: boolean
}) {
  const rows = Children.toArray(children)

  if (!active || rows.length < 2) {
    return (
      <div className="grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)" data-tool-steps="">
        {children}
      </div>
    )
  }

  const offset = Math.max(0, rows.length - 2)

  return (
    <div
      className="tool-trail min-w-0 max-w-full"
      data-tool-trail=""
      data-tool-trail-faded=""
      data-tool-trail-instant={instant ? '' : undefined}
    >
      <div
        className="tool-trail__reel grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)"
        data-tool-steps=""
        style={{ '--tool-trail-offset': offset } as CSSProperties}
      >
        {rows.map((row, index) => {
          const scrolledOut = index < offset

          return (
            <div
              aria-hidden={scrolledOut || undefined}
              className="tool-trail__row"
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
