// CSV/TSV parsing and typing for the file preview's table view. The parser is
// based on one by @cryppadotta, widened here to keep missing cells and to type
// columns for sorting.

import { fileExtension } from './preview-file-target'

export type TableDelimiter = ',' | '\t'

/** A parsed cell: `null` = missing (an unquoted empty field), `''` = empty text (`""`). */
export type TableCell = null | string

export function tableDelimiterForPath(path: string | undefined): TableDelimiter | null {
  const ext = fileExtension(path ?? '')

  return ext === '.csv' ? ',' : ext === '.tsv' ? '\t' : null
}

export class UnterminatedQuoteError extends Error {}

/** Whether the quote at `start` opens a properly quoted TSV field. A field still
 *  open where a truncated read stops counts as quoted: its end is not loaded. */
function opensQuotedTsvField(source: string, start: number, truncated: boolean): boolean {
  let end = source.indexOf('"', start + 1)

  while (end !== -1 && source[end + 1] === '"') {
    end = source.indexOf('"', end + 2)
  }

  return end === -1 ? truncated : end + 1 === source.length || '\t\r\n'.includes(source[end + 1])
}

/** RFC 4180 records: quoted delimiters/newlines, `""` escapes, BOM, CRLF. A
 *  quote opens a quoted field only at the field's start; elsewhere it is literal.
 *  Many tools write TSV without quoting, so a TSV cell can simply start with a
 *  quote: there it opens a field only if its closing quote also ends the field.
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

    if (char === '"' && fieldStart && (delimiter === ',' || opensQuotedTsvField(source, i, truncated))) {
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

/** First record is the header. With several columns a blank line only separates
 *  records and is dropped; in a single column it is a missing value and stays.
 *  Columns are typed from every record, not a sample, so one identifier like
 *  `007` keeps the whole column text. One pass reads each parsed cell once: a
 *  ragged file (one wide record among many short ones) costs its cell count,
 *  never width × height. */
export function buildTypedTable(parsed: TableCell[][]): TypedTable {
  let width = 0

  for (const row of parsed) {
    width = Math.max(width, row.length)
  }

  const [header = [], ...records] = width > 1 ? parsed.filter(row => row.length > 1 || row[0] !== null) : parsed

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

/** Exact value of a NUMBER cell as sign × 0.digits × 10^exponent, with `digits`
 *  free of leading and trailing zeros. Floats round 2^53 + 1, overflow `2e309`
 *  and underflow `1e-400`; this key never does, and it never expands the exponent. */
interface DecimalKey {
  digits: string
  exponent: bigint
  sign: -1 | 0 | 1
}

const DECIMAL_PARTS = /^([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/

function decimalKey(cell: string): DecimalKey {
  const [, sign = '', whole = '', fraction = '', exponent = '0'] = DECIMAL_PARTS.exec(cell.trim()) ?? []
  const mantissa = whole + fraction
  let start = 0
  let end = mantissa.length

  // Index loops, not /^0+|0+$/: those regexes backtrack quadratically on long zero runs.
  while (start < end && mantissa.charCodeAt(start) === 48) {
    start++
  }

  while (end > start && mantissa.charCodeAt(end - 1) === 48) {
    end--
  }

  if (start === end) {
    return { digits: '', exponent: 0n, sign: 0 }
  }

  return {
    digits: mantissa.slice(start, end),
    exponent: BigInt(exponent) + BigInt(whole.length - start),
    sign: sign === '-' ? -1 : 1
  }
}

function compareDecimal(left: DecimalKey, right: DecimalKey): number {
  if (left.sign !== right.sign || left.sign === 0) {
    return left.sign - right.sign
  }

  // Same sign, both nonzero: a larger exponent wins outright, then digits compare
  // as a 0.ddd fraction, where plain string order is numeric order.
  const magnitude =
    left.exponent !== right.exponent
      ? left.exponent > right.exponent
        ? 1
        : -1
      : left.digits === right.digits
        ? 0
        : left.digits > right.digits
          ? 1
          : -1

  return magnitude * left.sign
}

/** A sorted copy; the table and its row ids are untouched (view-only reorder). */
export function sortTableRows(table: TypedTable, sort: null | TableSort): TableRow[] {
  if (!sort) {
    return table.rows
  }

  const numeric = table.columns[sort.column]?.kind === 'number'
  const sign = sort.direction === 'asc' ? 1 : -1

  // Each cell is ranked and keyed once, so a comparison never re-parses its cells.
  const entries = table.rows.map(row => {
    const cell = row.cells[sort.column] ?? null
    const rank = blankRank(cell)

    return { cell, key: numeric && rank === 0 ? decimalKey(cell as string) : null, rank, row }
  })

  entries.sort((a, b) => {
    if (a.rank !== b.rank || a.rank > 0) {
      return a.rank - b.rank || a.row.id - b.row.id
    }

    const order = a.key && b.key ? compareDecimal(a.key, b.key) : collator.compare(a.cell as string, b.cell as string)

    return order * sign || a.row.id - b.row.id
  })

  return entries.map(entry => entry.row)
}
