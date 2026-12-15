import { useVirtualizer } from '@tanstack/react-virtual'
import { useMemo, useRef, useState } from 'react'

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

// Every loaded record is reachable by scrolling; only the rows near the viewport
// (plus overscan) are mounted, so the DOM stays bounded however long the file is.
// Counts, typing and sorting use every record (only complete records when the
// file reader returned a prefix).
const ROW_ESTIMATE_PX = 25
export const TABLE_OVERSCAN_ROWS = 20
const HEADER_ESTIMATE_PX = 30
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
  const scrollRef = useRef<HTMLDivElement>(null)

  const virtualizer = useVirtualizer({
    count: sortedRows.length,
    estimateSize: () => ROW_ESTIMATE_PX,
    getItemKey: index => sortedRows[index]?.id ?? index,
    getScrollElement: () => scrollRef.current,
    // jsdom-friendly default; the real rect takes over on first observe.
    initialRect: { height: 600, width: 800 },
    overscan: TABLE_OVERSCAN_ROWS,
    // The sticky header sits above the first row inside the scroller.
    paddingStart: HEADER_ESTIMATE_PX,
    scrollPaddingStart: HEADER_ESTIMATE_PX
  })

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
  const items = virtualizer.getVirtualItems()
  const top = (virtualizer.scrollOffset ?? 0) + HEADER_ESTIMATE_PX
  const bottom = (virtualizer.scrollOffset ?? 0) + (virtualizer.scrollRect?.height ?? 0)
  // Rows actually in view (not overscan), as positions in the current order.
  const inView = items.filter(item => item.end > top && item.start < bottom)
  const firstShown = (inView[0]?.index ?? 0) + 1
  const lastShown = (inView.at(-1)?.index ?? -1) + 1
  const padTop = (items[0]?.start ?? HEADER_ESTIMATE_PX) - HEADER_ESTIMATE_PX
  const padBottom = virtualizer.getTotalSize() - (items.at(-1)?.end ?? HEADER_ESTIMATE_PX)

  return (
    <div className="flex h-full flex-col" data-preview-table="">
      <div
        className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-border/60 bg-muted/35 px-3 py-1.5 text-[0.68rem] text-muted-foreground"
        role="status"
      >
        <span data-table-summary="">{copy.summary(totalRows, columnCount)}</span>
        {lastShown > 0 && <span data-table-range="">{copy.range(firstShown, lastShown, totalRows)}</span>}
        {columns.length < columnCount && (
          <span data-table-clipped="">{copy.columnsClipped(columns.length, columnCount)}</span>
        )}
        {truncated && <span data-table-partial="">{copy.partialFile}</span>}
        <span>{copy.viewOnly}</span>
      </div>
      {/* The scroller itself takes focus, so arrows, Page Up/Down, Home and End scroll every loaded row. */}
      <div
        aria-label={copy.regionLabel(label)}
        className="min-h-0 flex-1 overflow-auto"
        data-owns-page-keys=""
        data-table-scroller=""
        ref={scrollRef}
        role="region"
        tabIndex={0}
      >
        <table aria-rowcount={totalRows + 1} className="w-full border-collapse text-xs">
          <thead className="sticky top-0 z-10 bg-muted">
            <tr aria-rowindex={1}>
              <th
                className="sticky left-0 z-20 w-10 border-b border-border bg-muted px-2 py-1.5 text-right font-mono text-[0.65rem] font-normal text-muted-foreground"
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
            {padTop > 0 && <tr aria-hidden="true" style={{ height: padTop }} />}
            {items.map(item => {
              const row = sortedRows[item.index]

              if (!row) {
                return null
              }

              return (
                <tr
                  aria-rowindex={item.index + 2}
                  className={cn('hover:bg-accent/40', item.index % 2 === 1 && 'bg-muted/25')}
                  data-index={item.index}
                  data-row-id={row.id}
                  key={item.key}
                  ref={virtualizer.measureElement}
                >
                  <th
                    className="sticky left-0 border-b border-border/40 bg-background px-2 py-1 text-right align-top font-mono text-[0.65rem] font-normal text-muted-foreground"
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
              )
            })}
            {padBottom > 0 && <tr aria-hidden="true" style={{ height: padBottom }} />}
          </tbody>
        </table>
      </div>
    </div>
  )
}
