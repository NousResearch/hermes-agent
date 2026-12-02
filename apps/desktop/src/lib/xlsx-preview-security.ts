import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'

export const XLSX_PREVIEW_LIMITS = {
  compressedBytes: 32 * 1024 * 1024,
  uncompressedBytes: 64 * 1024 * 1024,
  zipEntries: 4096,
  cells: 200_000,
  rows: 100_000,
  totalRowSlots: 100_000,
  columns: 1024,
  sheets: 100,
  merges: 2000,
  mergedCells: 200_000,
  xmlElements: 2_000_000,
  xmlDepth: 64,
  numberFormatCharacters: 512,
  displayCharacters: 8 * 1024 * 1024
} as const

export function invalidXlsx(reason: string): never {
  throw new Error(`Invalid XLSX: ${reason}`)
}

function limit(condition: boolean, reason: string): void {
  if (condition) {
    throw new Error(`XLSX preview limit: ${reason}`)
  }
}

function integer(value: string | undefined, maximum: number): number {
  if (!value || !/^[1-9]\d{0,8}$/.test(value)) {
    invalidXlsx('invalid index')
  }

  const number = Number(value)
  limit(number > maximum, 'row/column/index is too large')

  return number
}

export function cellReference(value: string): { row: number; column: number } {
  const match = /^([A-Z]{1,3})([1-9]\d{0,8})$/.exec(value)

  if (!match) {
    invalidXlsx('invalid cell reference')
  }

  let column = 0

  for (const character of match[1]) {
    column = column * 26 + character.charCodeAt(0) - 64
  }

  limit(column > XLSX_PREVIEW_LIMITS.columns, 'too many columns')

  return { row: integer(match[2], XLSX_PREVIEW_LIMITS.rows) - 1, column: column - 1 }
}

export function rangeReference(value: string): { top: number; left: number; bottom: number; right: number } {
  const parts = value.split(':')

  if (parts.length > 2) {
    invalidXlsx('invalid range')
  }

  const start = cellReference(parts[0])
  const end = cellReference(parts[1] ?? parts[0])

  if (end.row < start.row || end.column < start.column) {
    invalidXlsx('reversed range')
  }

  return { top: start.row, left: start.column, bottom: end.row, right: end.column }
}

interface Budget {
  rowSlots: number
  currentSheetRows: number
  cells: number
  sheets: number
  merges: number
  mergedCells: number
  elements: number
}

function checkElement(name: string, attrs: Record<string, string>, budget: Budget, worksheet: boolean): void {
  if (name === 'numFmt') {
    limit((attrs.formatCode?.length ?? 0) > XLSX_PREVIEW_LIMITS.numberFormatCharacters, 'number format is too long')
  }

  if (name === 'sheet') {
    limit(++budget.sheets > XLSX_PREVIEW_LIMITS.sheets, 'too many sheets')
    integer(attrs.sheetId, XLSX_PREVIEW_LIMITS.rows)
  }

  if (!worksheet) {
    return
  }

  if (name === 'row') {
    integer(attrs.r, XLSX_PREVIEW_LIMITS.rows)
  }

  if (name === 'c') {
    limit(++budget.cells > XLSX_PREVIEW_LIMITS.cells, 'too many cells')
    cellReference(attrs.r ?? '')
  }

  if (name === 'dimension') {
    rangeReference(attrs.ref ?? '')
  }

  if (name === 'col') {
    const min = integer(attrs.min, XLSX_PREVIEW_LIMITS.columns)
    const max = integer(attrs.max, XLSX_PREVIEW_LIMITS.columns)

    if (max < min) {
      invalidXlsx('reversed columns')
    }
  }

  if (name === 'mergeCell') {
    limit(++budget.merges > XLSX_PREVIEW_LIMITS.merges, 'too many merges')
    const range = rangeReference(attrs.ref ?? '')
    budget.mergedCells += (range.bottom - range.top + 1) * (range.right - range.left + 1)
    limit(budget.mergedCells > XLSX_PREVIEW_LIMITS.mergedCells, 'merged cell expansion')
  }
}

// A strict, non-expanding XML lexical pass. References are accepted only in their
// literal canonical spelling, so entities cannot hide sparse allocations.
function inspectXml(xml: string, budget: Budget, worksheet: boolean): string {
  if (/<!DOCTYPE|<!ENTITY/i.test(xml) || xml.includes('\0')) {
    invalidXlsx('unsupported XML declaration/encoding')
  }

  const tokens = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!\[CDATA\[[\s\S]*?\]\]>|<(?:[^<>"']|"[^"]*"|'[^']*')*>/g
  const stack: string[] = []
  let cursor = 0
  const removals: { start: number; end: number }[] = []
  let stripDepth: number | undefined
  let stripStart = 0

  for (const token of xml.matchAll(tokens)) {
    if (xml.slice(cursor, token.index).includes('<')) {
      invalidXlsx('malformed XML')
    }

    cursor = token.index + token[0].length
    const tag = token[0]

    if (tag.startsWith('<!') || tag.startsWith('<?')) {
      continue
    }

    if (tag.startsWith('</')) {
      if (tag !== `</${stack.pop()}>`) {
        invalidXlsx('unbalanced XML')
      }

      if (stripDepth !== undefined && stack.length === stripDepth) {
        removals.push({ start: stripStart, end: cursor })
        stripDepth = undefined
      }

      continue
    }

    limit(++budget.elements > XLSX_PREVIEW_LIMITS.xmlElements, 'too many XML elements')
    const match = /^<([\w:.-]+)([\s\S]*?)(\/?)>$/.exec(tag)

    if (!match) {
      invalidXlsx('malformed XML tag')
    }

    const attrs: Record<string, string> = Object.create(null)

    const tail = match[2].replace(
      /\s+([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g,
      (_all, key: string, double: string | undefined, single: string | undefined) => {
        if (Object.hasOwn(attrs, key)) {
          invalidXlsx('duplicate XML attribute')
        }

        attrs[key] = double ?? single ?? ''

        return ''
      }
    )

    if (tail.trim()) {
      invalidXlsx('malformed XML attributes')
    }

    checkElement(match[1], attrs, budget, worksheet)

    if (worksheet) {
      let rows = 0

      if (match[1] === 'row') {
        rows = Number(attrs.r)
      }

      if (match[1] === 'c') {
        rows = cellReference(attrs.r).row + 1
      }

      if (match[1] === 'mergeCell' || match[1] === 'dimension') {
        rows = rangeReference(attrs.ref).bottom + 1
      }

      budget.currentSheetRows = Math.max(budget.currentSheetRows, rows)
    }

    const ignored =
      match[1] === 'definedNames' ||
      (worksheet &&
        [
          'dataValidations',
          'conditionalFormatting',
          'extLst',
          'drawing',
          'legacyDrawing',
          'picture',
          'oleObjects',
          'controls',
          'tableParts'
        ].includes(match[1]))

    if (ignored && stripDepth === undefined) {
      if (match[3]) {
        removals.push({ start: token.index, end: cursor })
      } else {
        stripDepth = stack.length
        stripStart = token.index
      }
    }

    if (!match[3]) {
      stack.push(match[1])
    }

    limit(stack.length > XLSX_PREVIEW_LIMITS.xmlDepth, 'XML nesting is too deep')
  }

  if (stack.length || xml.slice(cursor).includes('<')) {
    invalidXlsx('unbalanced XML')
  }

  const chunks: string[] = []
  let start = 0

  for (const removal of removals) {
    chunks.push(xml.slice(start, removal.start))
    start = removal.end
  }

  chunks.push(xml.slice(start))

  return chunks.join('')
}

export function preflightXlsx(bytes: ArrayBuffer): Uint8Array {
  limit(bytes.byteLength > XLSX_PREVIEW_LIMITS.compressedBytes, 'file exceeds 32 MiB')

  if (bytes.byteLength < 22) {
    invalidXlsx('not a ZIP workbook')
  }

  let entryCount = 0
  let totalSize = 0
  const names = new Set<string>()

  // First pass visits every central-directory record with no decompression.
  const filter = (entry: { name: string; size: number; originalSize: number; compression: number }): boolean => {
    limit(++entryCount > XLSX_PREVIEW_LIMITS.zipEntries, 'too many ZIP entries')
    totalSize += entry.originalSize
    limit(totalSize > XLSX_PREVIEW_LIMITS.uncompressedBytes, 'expanded workbook exceeds 64 MiB')

    if (entry.compression !== 0 && entry.compression !== 8) {
      invalidXlsx('unsupported ZIP compression')
    }

    if (entry.compression === 0 && entry.size !== entry.originalSize) {
      invalidXlsx('invalid stored ZIP length')
    }

    if (names.has(entry.name) || entry.name.includes('..') || entry.name.includes('\\') || entry.name.startsWith('/')) {
      invalidXlsx('unsafe or duplicate ZIP path')
    }

    names.add(entry.name)

    return false
  }

  try {
    unzipSync(new Uint8Array(bytes), { filter })
  } catch (error) {
    if (error instanceof Error && /^(Invalid XLSX|XLSX preview limit):/.test(error.message)) {
      throw error
    }

    invalidXlsx('malformed ZIP archive')
  }

  if (!names.has('xl/workbook.xml') || !names.has('[Content_Types].xml')) {
    invalidXlsx('missing workbook parts')
  }

  // Repack only declarative spreadsheet parts. Images, VBA, OLE, external-link
  // packages and arbitrary parser surfaces never reach ExcelJS at all.
  const allowed = (name: string): boolean =>
    /^(?:\[Content_Types\]\.xml|_rels\/\.rels|xl\/(?:workbook\.xml|_rels\/workbook\.xml\.rels|styles\.xml|sharedStrings\.xml|theme\/theme\d+\.xml|worksheets\/sheet\d+\.xml|worksheets\/_rels\/sheet\d+\.xml\.rels))$/.test(
      name
    )

  let files: Record<string, Uint8Array>

  try {
    files = unzipSync(new Uint8Array(bytes), { filter: entry => allowed(entry.name) })
  } catch {
    invalidXlsx('malformed ZIP data')
  }

  const budget: Budget = {
    rowSlots: 0,
    currentSheetRows: 0,
    cells: 0,
    sheets: 0,
    merges: 0,
    mergedCells: 0,
    elements: 0
  }

  let worksheets = 0

  for (const [name, data] of Object.entries(files)) {
    const worksheet = /^xl\/worksheets\/sheet\d+\.xml$/.test(name)

    if (worksheet) {
      limit(++worksheets > XLSX_PREVIEW_LIMITS.sheets, 'too many worksheet parts')
    }

    budget.currentSheetRows = 0
    files[name] = strToU8(inspectXml(strFromU8(data), budget, worksheet))
    budget.rowSlots += budget.currentSheetRows
    limit(budget.rowSlots > XLSX_PREVIEW_LIMITS.totalRowSlots, 'aggregate sparse row dimensions are too large')
  }

  return zipSync(files, { level: 0 })
}
