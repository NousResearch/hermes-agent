/** The first `limit` rows of comma- or tab-separated text (RFC 4180: quoted fields may hold the
 *  separator, line breaks and doubled quotes). `more` says rows were left out. */
export function parseDelimited(text: string, separator: string, limit: number): { more: boolean; rows: string[][] } {
  const source = text.replace(/^\uFEFF/, '')
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  let at = 0

  const endField = () => {
    row.push(field)
    field = ''
  }

  const endRow = () => {
    endField()

    // A blank line is no row.
    if (row.length > 1 || row[0] !== '') {
      rows.push(row)
    }

    row = []
  }

  for (; at < source.length && rows.length < limit; at += 1) {
    const char = source[at]!

    if (quoted) {
      if (char !== '"') {
        field += char
      } else if (source[at + 1] === '"') {
        field += '"'
        at += 1
      } else {
        quoted = false
      }
    } else if (char === '"' && field === '') {
      quoted = true
    } else if (char === separator) {
      endField()
    } else if (char === '\n' || char === '\r') {
      endRow()
    } else {
      field += char
    }
  }

  if (rows.length < limit && (field !== '' || row.length > 0)) {
    endRow()
  }

  return { more: source.slice(at).trim() !== '', rows }
}
