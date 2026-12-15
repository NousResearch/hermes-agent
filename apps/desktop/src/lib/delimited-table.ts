// CSV/TSV parsing and typing for the file preview's table view. The parser is
// carried over from #137575 (itself a port of paperclipai/paperclip#15445),
// widened here to keep missing cells and to type columns for sorting.

export type TableDelimiter = ',' | '\t'

/** A parsed cell: `null` = missing (an unquoted empty field), `''` = empty text (`""`). */
export type TableCell = null | string

const DELIMITER_BY_EXT: Record<string, TableDelimiter> = { csv: ',', tsv: '\t' }

/** `,` / tab for a `.csv` / `.tsv` path (query/hash ignored), else null. */
export function tableDelimiterForPath(path: string | undefined): TableDelimiter | null {
  const clean = (path || '').split(/[?#]/, 1)[0] || ''
  const ext = /\.([^./\\]+)$/.exec(clean)?.[1]?.toLowerCase() ?? ''

  return DELIMITER_BY_EXT[ext] ?? null
}

export class UnterminatedQuoteError extends Error {}

/** RFC 4180 records: quoted delimiters/newlines, `""` escapes, BOM, CRLF. A
 *  quote opens a quoted field only at the field's start; elsewhere it is literal.
 *  An unquoted empty field is `null` (missing); a quoted empty field is `''`.
 *  Throws UnterminatedQuoteError when a quoted field never closes. */
export function parseDelimited(text: string, delimiter: TableDelimiter = ',', truncated = false): TableCell[][] {
  const source = text.replace(/^\uFEFF/, '')

  if (!source) {
    return []
  }

  const rows: TableCell[][] = []
  let row: TableCell[] = []
  let field = ''
  let wasQuoted = false
  let quoted = false
  let fieldStart = true

  const pushField = () => {
    row.push(field === '' && !wasQuoted ? null : field)
    field = ''
    wasQuoted = false
    fieldStart = true
  }

  for (let i = 0; i < source.length; i++) {
    const char = source[i]

    if (quoted) {
      if (char !== '"') {
        field += char
      } else if (source[i + 1] === '"') {
        field += '"'
        i++
      } else {
        quoted = false
      }

      continue
    }

    if (char === '"' && fieldStart) {
      quoted = true
      wasQuoted = true
      fieldStart = false
    } else if (char === delimiter) {
      pushField()
    } else if (char === '\n' || char === '\r') {
      pushField()
      rows.push(row)
      row = []

      if (char === '\r' && source[i + 1] === '\n') {
        i++
      }
    } else {
      field += char
      fieldStart = false
    }
  }

  // Only a record terminator outside quotes proves a row is complete in a byte-limited preview.
  if (truncated) {
    return rows
  }

  if (quoted) {
    throw new UnterminatedQuoteError('unterminated quoted field')
  }

  // A trailing newline ends the last record; anything after it is one more.
  if (!fieldStart || row.length > 0 || !/[\r\n]$/.test(source)) {
    pushField()
    rows.push(row)
  }

  return rows
}

export type TableColumnKind = 'number' | 'text'

export interface TableColumn {
  index: number
  kind: TableColumnKind
  /** Header text; `null` when the header cell is missing or blank. */
  name: null | string
}

export interface TableRow {
  cells: TableCell[]
  /** 1-based record number in the file; stays with the row through sorting. */
  id: number
}

export interface TypedTable {
  columns: TableColumn[]
  rows: TableRow[]
}

export interface TableSort {
  column: number
  direction: 'asc' | 'desc'
}

const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/
// `007`, `-01`: a leading zero before more digits marks an identifier, not a quantity.
const LEADING_ZERO = /^[+-]?0\d/

// Per-column typing state while walking records: unseen → number → text (text is final).
const UNSEEN = 0
const NUMERIC = 1
const TEXT = 2

/** First record is the header. Columns are typed from every record, not a sample,
 *  so one identifier like `007` keeps the whole column text. One pass reads each
 *  parsed cell once: a ragged file (one wide record among many short ones) costs
 *  its cell count, never width × height. */
export function buildTypedTable(parsed: TableCell[][]): TypedTable {
  const [header = [], ...records] = parsed
  let width = header.length

  for (const row of records) {
    width = Math.max(width, row.length)
  }

  const state = new Uint8Array(width)

  for (const row of records) {
    for (let index = 0; index < row.length; index++) {
      if (state[index] === TEXT) {
        continue
      }

      const cell = row[index]?.trim()

      if (cell == null || cell === '') {
        continue
      }

      state[index] = NUMBER.test(cell) && !LEADING_ZERO.test(cell) ? NUMERIC : TEXT
    }
  }

  const columns = Array.from({ length: width }, (_, index): TableColumn => {
    const name = header[index]

    return { index, kind: state[index] === NUMERIC ? 'number' : 'text', name: name && name.trim() ? name : null }
  })

  return { columns, rows: records.map((cells, index) => ({ cells, id: index + 1 })) }
}

// Missing sorts after empty text, and both after every value, in either direction.
function blankRank(cell: TableCell): number {
  return cell == null ? 2 : cell.trim() === '' ? 1 : 0
}

const collator = new Intl.Collator(undefined, { numeric: false, sensitivity: 'base' })

/** A sorted copy; the table and its row ids are untouched (view-only reorder). */
export function sortTableRows(table: TypedTable, sort: null | TableSort): TableRow[] {
  if (!sort) {
    return table.rows
  }

  const kind = table.columns[sort.column]?.kind ?? 'text'
  const sign = sort.direction === 'asc' ? 1 : -1

  return [...table.rows].sort((a, b) => {
    const left = a.cells[sort.column] ?? null
    const right = b.cells[sort.column] ?? null
    const blank = blankRank(left) - blankRank(right)

    if (blank !== 0 || blankRank(left) > 0) {
      return blank || a.id - b.id
    }

    const order = kind === 'number' ? Number(left) - Number(right) : collator.compare(left as string, right as string)

    return order * sign || a.id - b.id
  })
}
