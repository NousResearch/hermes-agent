import type { ReactNode } from 'react'

import { formatValue } from './chart-format'
import type { ChartSpec } from './chart-spec'
import { EMBED_MAX_H } from './embed-size'

interface CellProps {
  children: ReactNode
  header?: boolean
}

function Cell({ children, header }: CellProps) {
  const Tag = header ? 'th' : 'td'

  return (
    <Tag className="border-b border-(--ui-stroke-tertiary) px-2 py-1 text-start font-normal first:text-muted-foreground not-first:text-end not-first:tabular-nums">
      {children}
    </Tag>
  )
}

// Every value the chart draws, as a plain table: the exact numbers, and the
// way a screen reader reads the chart.
interface ChartTableProps {
  spec: ChartSpec
}

export function ChartTable({ spec }: ChartTableProps) {
  const [head, rows] =
    spec.kind === 'points'
      ? [
          ['', 'x', 'y'],
          spec.series.flatMap(entry => entry.points.map(([x, y]) => [entry.name, formatValue(x), formatValue(y)]))
        ]
      : [
          ['', ...spec.series.map(entry => entry.name)],
          spec.x.map((label, i) => [label, ...spec.series.map(entry => formatValue(entry.values[i]))])
        ]

  return (
    <div className="overflow-auto" style={{ maxHeight: EMBED_MAX_H }}>
      <table className="w-full text-xs">
        <thead>
          <tr>
            {head.map((label, i) => (
              <Cell header key={i}>
                {label}
              </Cell>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r}>
              {row.map((cell, i) => (
                <Cell key={i}>{cell}</Cell>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
