import { useMemo, useState } from 'react'

import { useI18n } from '@/i18n'
import {
  buildTypedTable,
  parseDelimited,
  sortTableRows,
  type TableCell,
  type TableDelimiter,
  type TableSort,
  UnterminatedQuoteError
} from '@/lib/delimited-table'
import { cn } from '@/lib/utils'

// Bounds the DOM, not the data: counts, typing and sorting use every record,
// including only complete records when the file reader returned a prefix.
export const TABLE_MAX_ROWS = 500
const MAX_COLUMNS = 100

function nextSort(current: null | TableSort, column: number): null | TableSort {
  if (current?.column !== column) {
    return { column, direction: 'asc' }
  }

  return current.direction === 'asc' ? { column, direction: 'desc' } : null
}

function CellValue({ cell, emptyLabel, missingLabel }: { cell: TableCell; emptyLabel: string; missingLabel: string }) {
  if (cell == null) {
    return (
      <span className="italic text-muted-foreground/70" data-cell="missing" title={missingLabel}>
        {missingLabel}
      </span>
    )
  }

  if (cell === '') {
    return (
      <span className="font-mono text-muted-foreground/70" data-cell="empty" title={emptyLabel}>
        &quot;&quot;
      </span>
    )
  }

  return <>{cell}</>
}

export function DelimitedTablePreview({
  delimiter,
  label,
  text,
  truncated = false
}: {
  delimiter: TableDelimiter
  label: string
  text: string
  /** Only the head of the file was read: say so beside every count. */
  truncated?: boolean
}) {
  const { t } = useI18n()
  const copy = t.preview.table
  const [sort, setSort] = useState<null | TableSort>(null)

  const parsed = useMemo(() => {
    try {
      return { table: buildTypedTable(parseDelimited(text, delimiter, truncated)) }
    } catch (error) {
      if (error instanceof UnterminatedQuoteError) {
        return { error: true as const }
      }

      throw error
    }
  }, [delimiter, text, truncated])

  const table = 'table' in parsed ? parsed.table : null
  const sortedRows = useMemo(() => (table ? sortTableRows(table, sort) : []), [table, sort])

  if (!table) {
    return (
      <p className="px-4 py-3 text-sm text-muted-foreground" role="alert">
        {copy.unterminatedQuote}
      </p>
    )
  }

  if (table.columns.length === 0) {
    return <p className="px-4 py-3 text-sm text-muted-foreground">{truncated ? copy.partialFile : copy.empty}</p>
  }

  const totalRows = table.rows.length
  const columnCount = table.columns.length
  const columns = table.columns.slice(0, MAX_COLUMNS)
  const shownRows = Math.min(totalRows, TABLE_MAX_ROWS)

  return (
    <div className="flex min-h-full flex-col" data-preview-table="">
      <div
        className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-border/60 bg-muted/35 px-3 py-1.5 text-[0.68rem] text-muted-foreground"
        role="status"
      >
        <span data-table-summary="">{copy.summary(totalRows, columnCount)}</span>
        {(shownRows < totalRows || columns.length < columnCount) && (
          <span data-table-clipped="">{copy.clipped(shownRows, totalRows, columns.length, columnCount)}</span>
        )}
        {truncated && <span data-table-partial="">{copy.partialFile}</span>}
        <span>{copy.viewOnly}</span>
      </div>
      <div aria-label={copy.regionLabel(label)} className="min-h-0 flex-1" role="region" tabIndex={0}>
        <table className="w-full border-collapse text-xs">
          <thead className="sticky top-0 z-10 bg-muted">
            <tr>
              <th
                className="w-10 border-b border-border px-2 py-1.5 text-right font-mono text-[0.65rem] font-normal text-muted-foreground"
                scope="col"
              >
                #
              </th>
              {columns.map(column => {
                const active = sort?.column === column.index
                const name = column.name ?? copy.column(column.index + 1)

                return (
                  <th
                    aria-sort={active ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'}
                    className={cn(
                      'whitespace-nowrap border-b border-border p-0 font-medium text-foreground',
                      column.kind === 'number' ? 'text-right' : 'text-left'
                    )}
                    data-column-kind={column.kind}
                    key={column.index}
                    scope="col"
                  >
                    <button
                      aria-label={copy.sortBy(name)}
                      className="flex w-full items-center gap-1 px-3 py-1.5 hover:bg-accent/50"
                      onClick={() => setSort(current => nextSort(current, column.index))}
                      type="button"
                    >
                      <span className={cn('min-w-0 flex-1 truncate', column.kind === 'number' && 'text-right')}>
                        {name}
                      </span>
                      <span aria-hidden="true" className="w-3 text-muted-foreground">
                        {active ? (sort.direction === 'asc' ? '▲' : '▼') : ''}
                      </span>
                    </button>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {sortedRows.slice(0, TABLE_MAX_ROWS).map(row => (
              <tr className="even:bg-muted/25 hover:bg-accent/40" data-row-id={row.id} key={row.id}>
                <th
                  className="border-b border-border/40 px-2 py-1 text-right align-top font-mono text-[0.65rem] font-normal text-muted-foreground"
                  scope="row"
                >
                  {row.id}
                </th>
                {columns.map(column => (
                  <td
                    className={cn(
                      'whitespace-pre-wrap border-b border-border/40 px-3 py-1 align-top',
                      column.kind === 'number' && 'text-right tabular-nums'
                    )}
                    key={column.index}
                  >
                    <CellValue
                      cell={row.cells[column.index] ?? null}
                      emptyLabel={copy.emptyText}
                      missingLabel={copy.missing}
                    />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
