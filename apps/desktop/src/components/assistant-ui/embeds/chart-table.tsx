import type { ReactNode } from 'react'

import { chartRows } from './chart-data'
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
// way a screen reader reads the chart. Same rows and units as the CSV export.
interface ChartTableProps {
  spec: ChartSpec
}

export function ChartTable({ spec }: ChartTableProps) {
  const { head, rows } = chartRows(spec)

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
                <Cell key={i}>{typeof cell === 'string' ? cell : formatValue(cell)}</Cell>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
