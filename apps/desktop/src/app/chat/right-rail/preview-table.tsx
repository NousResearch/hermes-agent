import { useVirtualizer } from '@tanstack/react-virtual'
import { type KeyboardEvent, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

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
import { registerFindVirtualSource } from '@/lib/find-virtual-source'
import { cn } from '@/lib/utils'

import { usePreviewSelectAll } from './preview-select-all'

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

function BlankCell({ cell, emptyLabel, missingLabel }: { cell: TableCell; emptyLabel: string; missingLabel: string }) {
  return cell === null ? (
    <span className="italic text-muted-foreground/70" data-cell="missing" title={missingLabel}>
      {missingLabel}
    </span>
  ) : (
    <span className="font-mono text-muted-foreground/70" data-cell="empty" title={emptyLabel}>
      &quot;&quot;
    </span>
  )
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
  const scrollRef = useRef<HTMLDivElement | null>(null)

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

  // Find-in-page counts every loaded row, mounted or not. Only the cells tagged
  // `data-find-row` below are searched: no row numbers, no blank placeholders.
  const findRows = useMemo(
    () => sortedRows.map(row => row.cells.slice(0, MAX_COLUMNS).filter(Boolean).join('\n')),
    [sortedRows]
  )

  useLayoutEffect(() => {
    const node = scrollRef.current

    if (!node) {
      return
    }

    return registerFindVirtualSource(node, {
      revealRow: index => {
        const offset = virtualizer.getOffsetForIndex(index, 'center')?.[0]

        if (offset === undefined || node.querySelector(`tr[data-index="${index}"]`)) {
          return
        }

        node.scrollTop = offset
        // The browser reports the scroll a frame later; the walker needs the row's DOM now.
        flushSync(() => node.dispatchEvent(new Event('scroll')))
      },
      rows: findRows
    })
  }, [findRows, virtualizer])

  const { onKeyDown: onSelectAllKey, ref: selectAllRef, ...selectAllProps } = usePreviewSelectAll(text)

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    onSelectAllKey(event)

    // The browser's End stops at the estimated height, short of the last row when rows wrap;
    // this one keeps correcting until the measured last row is in view.
    if (event.key === 'End' && !event.defaultPrevented && !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      event.preventDefault()
      virtualizer.scrollToIndex(sortedRows.length - 1, { align: 'end' })
    }
  }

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
        className="min-h-0 flex-1 scroll-pl-12 scroll-pt-8 overflow-auto"
        data-owns-page-keys=""
        data-selectable-text="true"
        data-table-scroller=""
        onKeyDown={onKeyDown}
        ref={node => {
          scrollRef.current = node

          return selectAllRef(node)
        }}
        role="region"
        {...selectAllProps}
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
                  {columns.map(column => {
                    const cell = row.cells[column.index] ?? null

                    return (
                      <td
                        className={cn(
                          'whitespace-pre-wrap border-b border-border/40 px-3 py-1 align-top',
                          column.kind === 'number' && 'text-right tabular-nums'
                        )}
                        data-find-row={cell ? item.index : undefined}
                        key={column.index}
                      >
                        {/* A bare string child, so React replaces find's marks when the file reloads. */}
                        {cell || <BlankCell cell={cell} emptyLabel={copy.emptyText} missingLabel={copy.missing} />}
                      </td>
                    )
                  })}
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
