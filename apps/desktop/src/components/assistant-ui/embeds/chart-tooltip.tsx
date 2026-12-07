import type { ReactNode } from 'react'

import { type ChartAnchor, HEIGHT, SERIES_COLORS, WIDTH } from './chart-plot'

export const valueFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 })

export function SeriesSwatch({ series }: { series: number }) {
  return <span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: SERIES_COLORS[series] }} />
}

// HTML over the SVG, placed in percent of the viewBox: the SVG keeps its
// aspect ratio, so the percentages land on the mark at any column width.
// Near an edge the box grows inward instead of clipping.
export function ChartTooltip({
  anchor,
  children,
  above
}: {
  above: boolean
  anchor: ChartAnchor
  children: ReactNode
}) {
  const left = anchor.x / WIDTH
  const shiftX = left < 0.25 ? '0%' : left > 0.75 ? '-100%' : '-50%'
  const shiftY = above ? 'calc(-100% - 10px)' : '0%'

  return (
    <div
      className="pointer-events-none absolute z-10 flex min-w-24 flex-col gap-0.5 rounded-md border border-border bg-popover px-2 py-1 text-xs text-popover-foreground shadow-sm"
      role="tooltip"
      style={{
        left: `${left * 100}%`,
        top: `${(anchor.y / HEIGHT) * 100}%`,
        transform: `translate(${shiftX}, ${shiftY})`
      }}
    >
      {children}
    </div>
  )
}

export function TooltipRow({ label, series, value }: { label: string; series: number; value: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <SeriesSwatch series={series} />
      {label && <span className="text-muted-foreground">{label}</span>}
      <span className="ms-auto font-medium tabular-nums">{value}</span>
    </span>
  )
}
