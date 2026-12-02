import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import type { CSSProperties } from 'react'
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorState } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { DesktopFileMissingError, desktopFsCacheKey, readDesktopFileDataUrl } from '@/lib/desktop-fs'
import { Info } from '@/lib/icons'
import type { XlsxCell, XlsxSheet, XlsxWorkbook } from '@/lib/xlsx-preview-model'
import { markPreviewTabMissing, type PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

export interface XlsxPreviewProps {
  target: PreviewTarget
  reloadKey: number
  sessionId?: string
  onClose?: () => void
}

function offsets(sizes: number[]) {
  const result = [0]

  for (const size of sizes) {
    result.push(result[result.length - 1] + size)
  }

  return result
}

interface CellGeometry {
  cell: XlsxCell
  left: number
  top: number
  width: number
  height: number
  rowSpan: number
  columnSpan: number
}

function firstIntersecting(offsets: number[], position: number) {
  let low = 0
  let high = offsets.length - 1

  while (low < high) {
    const middle = Math.floor((low + high) / 2)

    if (offsets[middle + 1] <= position) {
      low = middle + 1
    } else {
      high = middle
    }
  }

  return low
}

function sheetGeometry(sheet: XlsxSheet) {
  const rows = offsets(sheet.rowHeights)
  const columns = offsets(sheet.columnWidths)
  const byRow = new Map<number, CellGeometry[]>()
  const merged: CellGeometry[] = []
  const mergesByRow = new Map<number, XlsxSheet['merges']>()

  for (const merge of sheet.merges) {
    for (let row = merge.top; row <= merge.bottom; row++) {
      const ranges = mergesByRow.get(row) ?? []
      ranges.push(merge)
      mergesByRow.set(row, ranges)
    }
  }

  for (const cell of sheet.cells) {
    const merge = mergesByRow.get(cell.row)?.find(range => cell.column >= range.left && cell.column <= range.right)

    if (merge && (cell.row !== merge.top || cell.column !== merge.left)) {
      continue
    }

    const bottom = merge ? merge.bottom + 1 : cell.row + 1
    const right = merge ? merge.right + 1 : cell.column + 1

    const geometry = {
      cell,
      rowSpan: bottom - cell.row,
      columnSpan: right - cell.column,
      left: columns[cell.column],
      top: rows[cell.row],
      width: columns[right] - columns[cell.column],
      height: rows[bottom] - rows[cell.row]
    }

    if (merge) {
      merged.push(geometry)
    } else {
      const bucket = byRow.get(cell.row) ?? []
      bucket.push(geometry)
      byRow.set(cell.row, bucket)
    }
  }

  return { rows, columns, byRow, merged }
}

function SheetViewport({ sheet }: { sheet: XlsxSheet }) {
  const layout = useMemo(() => sheetGeometry(sheet), [sheet])
  const viewportRef = useRef<HTMLDivElement>(null)
  const [viewport, setViewport] = useState({ left: 0, top: 0, width: 0, height: 0 })
  useLayoutEffect(() => {
    const element = viewportRef.current!

    const measure = () =>
      setViewport({
        left: element.scrollLeft,
        top: element.scrollTop,
        width: element.clientWidth,
        height: element.clientHeight
      })

    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)

    return () => observer.disconnect()
  }, [])

  const intersects = (cell: CellGeometry) =>
    cell.width > 0 &&
    cell.height > 0 &&
    cell.left < viewport.left + viewport.width &&
    cell.left + cell.width > viewport.left &&
    cell.top < viewport.top + viewport.height &&
    cell.top + cell.height > viewport.top

  const { t } = useI18n()
  const visible = layout.merged.filter(intersects)
  const firstRow = firstIntersecting(layout.rows, viewport.top)
  // Spatial virtualization alone cannot bound DOM work: tiny positive row
  // heights can put an entire hostile workbook inside one viewport.
  const visibleCellLimit = 10_000

  for (let row = firstRow; row < sheet.rowHeights.length && layout.rows[row] < viewport.top + viewport.height; row++) {
    for (const cell of layout.byRow.get(row) ?? []) {
      if (intersects(cell)) {
        visible.push(cell)
      }

      if (visible.length > visibleCellLimit) {
        break
      }
    }

    if (visible.length > visibleCellLimit) {
      break
    }
  }

  if (visible.length > visibleCellLimit) {
    return <ErrorState description={t.preview.xlsxLimits} title={t.preview.xlsxError} />
  }

  const visibleRows = new Map<number, CellGeometry[]>()

  for (const cell of visible) {
    const bucket = visibleRows.get(cell.cell.row) ?? []
    bucket.push(cell)
    visibleRows.set(cell.cell.row, bucket)
  }

  return (
    // Workbook colors belong to the document, never to the surrounding app theme.
    <div
      className="min-h-0 flex-1 overflow-auto"
      data-xlsx-viewport=""
      onScroll={event => {
        const element = event.currentTarget
        setViewport({
          left: element.scrollLeft,
          top: element.scrollTop,
          width: element.clientWidth,
          height: element.clientHeight
        })
      }}
      ref={viewportRef}
      style={{ backgroundColor: '#ffffff', color: '#000000' }}
    >
      <div
        aria-colcount={sheet.columnWidths.length}
        aria-label={sheet.name}
        aria-rowcount={sheet.rowHeights.length}
        role="table"
        style={{
          position: 'relative',
          width: layout.columns.at(-1),
          height: layout.rows.at(-1),
          fontFamily: 'Calibri, Arial, sans-serif',
          fontSize: 14
        }}
      >
        {[...visibleRows.entries()]
          .sort(([a], [b]) => a - b)
          .map(([row, cells]) => (
            <div aria-rowindex={row + 1} key={row} role="row" style={{ display: 'contents' }}>
              {cells
                .sort((a, b) => a.cell.column - b.cell.column)
                .map(({ cell, left, top, width, height, rowSpan, columnSpan }) => (
                  <div
                    aria-colindex={cell.column + 1}
                    aria-colspan={columnSpan > 1 ? columnSpan : undefined}
                    aria-rowindex={cell.row + 1}
                    aria-rowspan={rowSpan > 1 ? rowSpan : undefined}
                    key={`${cell.row}:${cell.column}`}
                    role="cell"
                    style={{
                      ...(cell.style as CSSProperties),
                      position: 'absolute',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent:
                        cell.style.verticalAlign === 'middle'
                          ? 'center'
                          : cell.style.verticalAlign === 'top'
                            ? 'flex-start'
                            : 'flex-end',
                      lineHeight: 'normal',
                      boxSizing: 'border-box',
                      overflow: 'hidden',
                      whiteSpace: (cell.style as CSSProperties).whiteSpace ?? 'pre',
                      left,
                      top,
                      width,
                      height
                    }}
                  >
                    {cell.text}
                  </div>
                ))}
            </div>
          ))}
      </div>
    </div>
  )
}

export function XlsxPreview({ target, reloadKey, sessionId, onClose }: XlsxPreviewProps) {
  const { t } = useI18n()
  const connection = useStore($connection)
  const ownerKey = desktopFsCacheKey(connection)
  const filePath = target.path || fileUrlToNativePath(target.url) || target.url
  const [error, setError] = useState<{ message: string; missing?: boolean } | 'timeout'>()
  const [workbook, setWorkbook] = useState<XlsxWorkbook>()
  const [sheetIndex, setSheetIndex] = useState(0)
  const tabsId = useId()

  useEffect(() => {
    let active = true
    let worker: Worker | undefined
    let timer: ReturnType<typeof setTimeout> | undefined
    setError(undefined)
    setWorkbook(undefined)
    setSheetIndex(0)
    void (async () => {
      const dataUrl = target.dataUrl || (await readDesktopFileDataUrl(filePath, { sessionId }))

      if (!active) {
        return
      }

      const payload = dataUrl.slice(dataUrl.indexOf(',') + 1)
      const bytes = Uint8Array.from(atob(decodeURIComponent(payload)), character => character.charCodeAt(0))
      worker = new Worker(new URL('../../../lib/xlsx-preview.worker.ts', import.meta.url), { type: 'module' })
      timer = setTimeout(() => {
        if (!active) {
          return
        }

        active = false
        worker?.terminate()
        worker = undefined
        setError('timeout')
      }, 20_000)

      worker.onmessage = ({
        data
      }: MessageEvent<{ ok: true; workbook: XlsxWorkbook } | { ok: false; error: string }>) => {
        if (!active) {
          return
        }

        active = false
        clearTimeout(timer)

        if (data.ok) {
          setWorkbook(data.workbook)
        } else {
          setError({ message: data.error })
        }

        worker?.terminate()
        worker = undefined
      }

      worker.onerror = event => {
        event.preventDefault()

        if (!active) {
          return
        }

        active = false
        clearTimeout(timer)
        worker?.terminate()
        worker = undefined
        setError({ message: event.message })
      }

      worker.postMessage(bytes.buffer, [bytes.buffer])
    })().catch(cause => {
      if (!active) {
        return
      }

      active = false
      clearTimeout(timer)
      worker?.terminate()
      worker = undefined
      const missing = cause instanceof DesktopFileMissingError

      if (missing) {
        markPreviewTabMissing(target.url)
      }

      setError({ message: cause instanceof Error ? cause.message : String(cause), missing })
    })

    return () => {
      clearTimeout(timer)
      active = false

      if (worker) {
        worker.onmessage = null
        worker.onerror = null
        worker.terminate()
      }
    }
  }, [filePath, ownerKey, reloadKey, sessionId, target.dataUrl, target.url])

  if (error && error !== 'timeout' && error.missing) {
    return (
      <EmptyState className="h-full" description={t.preview.missingBody(target.label)} title={t.preview.missingTitle} />
    )
  }

  if (error) {
    return (
      <div className="grid h-full place-items-center p-4">
        <ErrorState
          description={error === 'timeout' ? t.preview.xlsxTimeout : error.message}
          title={t.preview.xlsxError}
        >
          {onClose && (
            <Button onClick={onClose} size="sm" variant="ghost">
              {t.common.close}
            </Button>
          )}
        </ErrorState>
      </div>
    )
  }

  if (!workbook) {
    return <PageLoader label={t.preview.xlsxLoading} />
  }

  if (!workbook.sheets.length) {
    return <EmptyState className="h-full" title={t.preview.xlsxNoSheets} />
  }

  return (
    <div className="flex h-full flex-col overflow-hidden text-(--ui-text-primary)">
      <details className="shrink-0 px-3 py-1 text-xs text-(--ui-text-secondary)">
        <summary aria-label={t.preview.xlsxLimits} className="w-fit cursor-pointer">
          <Info aria-hidden="true" className="inline size-3.5" />
        </summary>
        <p className="mt-1 whitespace-pre-wrap">{t.preview.xlsxLimits}</p>
        {workbook.warnings.map((warning, index) => (
          <p key={index}>{warning}</p>
        ))}
      </details>
      <div aria-label={t.preview.xlsxSheets} className="flex shrink-0 gap-1 overflow-x-auto px-3 py-1" role="tablist">
        {workbook.sheets.map((sheet, index) => (
          <Button
            aria-controls={`${tabsId}-panel`}
            aria-selected={index === sheetIndex}
            id={`${tabsId}-tab-${index}`}
            key={index}
            onClick={() => setSheetIndex(index)}
            onKeyDown={event => {
              const tabs = Array.from(
                event.currentTarget.parentElement!.querySelectorAll<HTMLButtonElement>('[role="tab"]')
              )

              const next = {
                ArrowRight: (index + 1) % tabs.length,
                ArrowLeft: (index - 1 + tabs.length) % tabs.length,
                Home: 0,
                End: tabs.length - 1
              }[event.key]

              if (next !== undefined) {
                event.preventDefault()
                event.stopPropagation()
                tabs[next].focus()
              }
            }}
            role="tab"
            size="xs"
            tabIndex={index === sheetIndex ? 0 : -1}
            type="button"
            variant={index === sheetIndex ? 'secondary' : 'ghost'}
          >
            {sheet.name}
          </Button>
        ))}
      </div>
      {workbook.sheets[sheetIndex] && (
        <div
          aria-labelledby={`${tabsId}-tab-${sheetIndex}`}
          className="flex min-h-0 flex-1 flex-col"
          id={`${tabsId}-panel`}
          role="tabpanel"
        >
          <SheetViewport key={sheetIndex} sheet={workbook.sheets[sheetIndex]} />
        </div>
      )}
    </div>
  )
}
