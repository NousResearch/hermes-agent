import type { CSSProperties, ReactNode } from 'react'

import { SERIES_COLORS } from './chart-format'
import type { ChartAnchor } from './chart-plot'

interface SeriesSwatchProps {
  series: number
}

export function SeriesSwatch({ series }: SeriesSwatchProps) {
  return <span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: SERIES_COLORS[series] }} />
}

interface ChartTooltipProps {
  anchor: ChartAnchor
  /** Set for a category: the tooltip sits this far to the side of the anchor,
   *  beside the hovered column, so it never covers that column's values.
   *  Unset (a scatter point), it sits above the anchor. */
  beside?: number
  children: ReactNode
  width: number
}

const GAP = 6

function placement({ anchor, beside, width }: Omit<ChartTooltipProps, 'children'>): CSSProperties {
  const fraction = anchor.x / width

  if (beside === undefined) {
    // Near an edge the box grows inward instead of clipping.
    const shiftX = fraction < 0.25 ? '0%' : fraction > 0.75 ? '-100%' : '-50%'

    return { left: anchor.x, top: anchor.y, transform: `translate(${shiftX}, calc(-100% - ${GAP + 4}px))` }
  }

  return fraction < 0.6
    ? { left: anchor.x + beside + GAP, top: anchor.y }
    : { left: anchor.x - beside - GAP, top: anchor.y, transform: 'translateX(-100%)' }
}

// HTML over the SVG at the mark's position (viewBox units are px).
export function ChartTooltip({ children, ...position }: ChartTooltipProps) {
  return (
    <div
      className="pointer-events-none absolute z-10 flex max-w-64 min-w-24 flex-col gap-0.5 rounded-md border border-(--ui-stroke-secondary) bg-popover px-2 py-1 text-xs wrap-anywhere text-popover-foreground shadow-md"
      role="tooltip"
      style={placement(position)}
    >
      {children}
    </div>
  )
}

interface TooltipRowProps {
  label: string
  series: number
  value: string
}

export function TooltipRow({ label, series, value }: TooltipRowProps) {
  return (
    <span className="flex items-center gap-1.5">
      <SeriesSwatch series={series} />
      {label && <span className="text-muted-foreground">{label}</span>}
      <span className="ms-auto font-medium tabular-nums">{value}</span>
    </span>
  )
}
