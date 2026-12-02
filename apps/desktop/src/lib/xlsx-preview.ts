import type { Cell, CellValue, Worksheet } from 'exceljs'
import ExcelJS from 'exceljs/dist/exceljs.min.js'
import { format } from 'ssf'

import type { XlsxCell, XlsxSheet, XlsxWorkbook } from './xlsx-preview-model'
import { preflightXlsx, rangeReference, XLSX_PREVIEW_LIMITS } from './xlsx-preview-security'
import { cellCss, cssBorder, themeColors } from './xlsx-preview-style'

function displayValue(value: CellValue | undefined, numFmt: string, date1904: boolean): string {
  if (value === null || value === undefined) {
    return ''
  }

  if (value instanceof Date) {
    const serial = value.getTime() / 86_400_000 + 25569 - (date1904 ? 1462 : 0)

    try {
      return format(numFmt || 'yyyy-mm-dd', serial, { date1904 })
    } catch {
      return value.toISOString()
    }
  }

  if (typeof value === 'number') {
    try {
      return format(numFmt || 'General', value, { date1904 })
    } catch {
      return String(value)
    }
  }

  if (typeof value === 'boolean') {
    return value ? 'TRUE' : 'FALSE'
  }

  if (typeof value === 'string') {
    return value
  }

  if ('richText' in value) {
    return value.richText.map(run => run.text).join('')
  }

  if ('text' in value) {
    return value.text
  }

  if ('error' in value) {
    return value.error
  }

  return ''
}

/** Excel "General" alignment derived from the effective value: numbers and
 *  dates right, booleans and errors centered, text left. Explicit horizontal
 *  alignment in cellCss always wins over this default. */
function generalAlignment(value: CellValue | undefined): string | undefined {
  if (value === null || value === undefined || value === '') {
    return undefined
  }

  if (value instanceof Date || typeof value === 'number') {
    return 'right'
  }

  if (typeof value === 'boolean' || (typeof value === 'object' && 'error' in value)) {
    return 'center'
  }

  return 'left'
}

function previewCell(cell: Cell, date1904: boolean, warnings: Set<string>, theme: string[]): XlsxCell {
  let value = cell.value
  let formula: string | undefined

  if (value && typeof value === 'object' && ('formula' in value || 'sharedFormula' in value)) {
    formula = cell.formula
    value = value.result ?? null

    if (value === null) {
      warnings.add('Some formulas have no cached result. Formulas are never calculated in this preview.')
    }
  }

  const effectiveValue = value
  const style = cellCss(cell.style, theme)

  if (style.textAlign === undefined) {
    const alignment = generalAlignment(effectiveValue)

    if (alignment) {
      style.textAlign = alignment
    }
  }

  return {
    row: Number(cell.row) - 1,
    column: Number(cell.col) - 1,
    text: displayValue(value, cell.numFmt, date1904),
    style,
    ...(formula === undefined ? {} : { formula })
  }
}

function mergedBorders(
  sheet: Worksheet,
  range: XlsxSheet['merges'][number],
  style: XlsxCell['style'],
  theme: string[]
): void {
  for (let column = range.left; column <= range.right; column++) {
    const top = cssBorder(sheet.getCell(range.top + 1, column + 1).border?.top, theme)
    const bottom = cssBorder(sheet.getCell(range.bottom + 1, column + 1).border?.bottom, theme)

    if (top) {
      style.borderTop = top
    }

    if (bottom) {
      style.borderBottom = bottom
    }
  }

  for (let row = range.top; row <= range.bottom; row++) {
    const left = cssBorder(sheet.getCell(row + 1, range.left + 1).border?.left, theme)
    const right = cssBorder(sheet.getCell(row + 1, range.right + 1).border?.right, theme)

    if (left) {
      style.borderLeft = left
    }

    if (right) {
      style.borderRight = right
    }
  }
}

export async function parseXlsx(bytes: ArrayBuffer): Promise<XlsxWorkbook> {
  const warnings = new Set<string>()
  let displayCharacters = 0
  const book = new ExcelJS.Workbook()
  await book.xlsx.load(preflightXlsx(bytes).buffer as ArrayBuffer)
  const theme = themeColors(Object.values(book.model.themes ?? {}).join(''))
  const visibleSheets = book.worksheets.filter(sheet => sheet.state === 'visible')

  if (visibleSheets.length !== book.worksheets.length) {
    warnings.add('Hidden worksheets are not shown in this preview.')
  }

  const sheets: XlsxSheet[] = visibleSheets.map(sheet => {
    const model = sheet.model as typeof sheet.model & { rows: { cells: { address: string }[] }[] }
    const merges = (model.merges ?? []).map(rangeReference)
    const cells: XlsxCell[] = []

    // Row models enumerate existing cell slots (including styled empty cells),
    // not every location in a potentially sparse rectangular dimension.
    for (const row of model.rows) {
      for (const source of row.cells) {
        const cell = sheet.getCell(source.address)

        if (cell.isMerged && cell.master.address !== cell.address) {
          continue
        }

        const preview = previewCell(cell, !!book.properties.date1904, warnings, theme)
        displayCharacters += preview.text.length + (preview.formula?.length ?? 0)

        if (displayCharacters > XLSX_PREVIEW_LIMITS.displayCharacters) {
          throw new Error('XLSX preview limit: displayed text exceeds 8 MiB')
        }

        cells.push(preview)
      }
    }

    const byPosition = new Map(cells.map(cell => [`${cell.row}:${cell.column}`, cell]))

    for (const range of merges) {
      const master = byPosition.get(`${range.top}:${range.left}`)

      if (master) {
        mergedBorders(sheet, range, master.style, theme)
      }
    }

    const columnCount = cells.reduce(
      (maximum, cell) => Math.max(maximum, cell.column + 1),
      Math.max(sheet.columnCount, sheet.columns?.length ?? 0)
    )

    return {
      name: sheet.name,
      rowHeights: Array.from({ length: sheet.rowCount }, (_, index) => {
        const row = sheet.getRow(index + 1)

        return row.hidden
          ? 0
          : (Math.min(Math.max(row.height ?? sheet.properties.defaultRowHeight ?? 15, 0), 409) * 4) / 3
      }),
      columnWidths: Array.from({ length: columnCount }, (_, index) => {
        const column = sheet.getColumn(index + 1)

        return column.hidden
          ? 0
          : Math.min(Math.max(column.width ?? sheet.properties.defaultColWidth ?? 8.43, 0), 255) * 7 + 5
      }),
      cells,
      merges
    }
  })

  return { sheets, warnings: [...warnings] }
}
