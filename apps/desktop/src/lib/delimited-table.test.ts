import { describe, expect, it } from 'vitest'

import {
  buildTypedTable,
  parseDelimited,
  sortTableRows,
  tableDelimiterForPath,
  UnterminatedQuoteError
} from './delimited-table'

describe('delimited table', () => {
  it('maps .csv/.tsv paths to their delimiter and nothing else', () => {
    expect(tableDelimiterForPath('/a/b.CSV')).toBe(',')
    expect(tableDelimiterForPath('https://example.org/x.tsv?v=1')).toBe('\t')
    expect(tableDelimiterForPath('x.txt')).toBeNull()
    expect(tableDelimiterForPath('/data/q#2.csv')).toBe(',')
    expect(tableDelimiterForPath('/data/a.csv#v2.txt')).toBeNull()
    expect(tableDelimiterForPath('x.constructor')).toBeNull()
    expect(tableDelimiterForPath('x.__proto__')).toBeNull()
  })

  it('keeps an unquoted empty field missing and a quoted empty field as empty text', () => {
    expect(parseDelimited('a,b,c\n1,,""\n')).toEqual([
      ['a', 'b', 'c'],
      ['1', null, '']
    ])
  })

  it('keeps a literal leading quote in TSV as text and still reads quoted fields', () => {
    const tsv: [string, (null | string)[][]][] = [
      ['"5 inch\tx\n2\ty\n', [['"5 inch', 'x'], ['2', 'y']]],
      ['"x\t1\n"y\t2\n', [['"x', '1'], ['"y', '2']]],
      ['"Ada" Lovelace\t3\n', [['"Ada" Lovelace', '3']]],
      ['"a\tb"\t"say ""hi"""\r\n"two\nlines"\t""', [['a\tb', 'say "hi"'], ['two\nlines', '']]]
    ]

    for (const [body, rows] of tsv) {
      expect(parseDelimited(`a\tb\n${body}`, '\t')).toEqual([['a', 'b'], ...rows])
    }

    // A quoted field still open where a truncated read stops belongs to an incomplete record.
    expect(parseDelimited('1\t2\n"cut\there\n', '\t', true)).toEqual([['1', '2']])
    // CSV quoting is unchanged.
    expect(parseDelimited('"Ada" Lovelace,3\n')).toEqual([['Ada Lovelace', '3']])
    expect(() => parseDelimited('"5 inch,x\n')).toThrow(UnterminatedQuoteError)
  })

  it('skips blank separator lines unless the file has a single column', () => {
    const table = buildTypedTable(parseDelimited('\na,b\n10,x\n\n2,y\n,\n""\n\n'))

    expect(table.columns.map(column => [column.name, column.kind])).toEqual([
      ['a', 'number'],
      ['b', 'text']
    ])
    expect(table.rows).toEqual([
      { cells: ['10', 'x'], id: 1 },
      { cells: ['2', 'y'], id: 2 },
      { cells: [null, null], id: 3 },
      { cells: [''], id: 4 }
    ])
    expect(buildTypedTable(parseDelimited('a\n1\n\n2\n')).rows.map(row => row.cells[0])).toEqual(['1', null, '2'])
  })

  it('sorts numbers by value, keeps identifier zeros as text and puts missing cells last', () => {
    const table = buildTypedTable(parseDelimited('id,amount\n007,10\n010,2\n001,\n'))

    expect(table.columns.map(column => column.kind)).toEqual(['text', 'number'])

    const ascending = sortTableRows(table, { column: 1, direction: 'asc' })
    expect(ascending.map(row => row.cells[1])).toEqual(['2', '10', null])
    expect(ascending.map(row => row.cells[0])).toEqual(['010', '007', '001'])

    const descending = sortTableRows(table, { column: 1, direction: 'desc' })
    expect(descending.map(row => row.cells[1])).toEqual(['10', '2', null])

    // Stable row ids are the file's record numbers, not the sorted position.
    expect(ascending.map(row => row.id)).toEqual([2, 1, 3])
  })

  it('orders numbers by exact decimal value where floats round, overflow or underflow', () => {
    const cases = [
      ['9007199254740993', '9007199254740992'],
      ['2e309', '1e309'],
      ['1e-400', '0'],
      ['1.00000000000000001', '1'],
      ['-1e-400', '-2e-400'],
      ['-1e309', '-1e310']
    ]

    for (const [first, second] of cases) {
      const table = buildTypedTable(parseDelimited(`v\n${first}\n${second}\n`))
      expect(table.columns[0]?.kind).toBe('number')
      expect(sortTableRows(table, { column: 0, direction: 'asc' }).map(row => row.cells[0])).toEqual([second, first])
      expect(sortTableRows(table, { column: 0, direction: 'desc' }).map(row => row.cells[0])).toEqual([first, second])
    }

    // Equal values written differently keep file order both ways; huge exponents stay cheap.
    const huge = `1e${'9'.repeat(200_000)}`
    const table = buildTypedTable(parseDelimited(`v\n1.50\n${huge}\n-0\n15e-1\n0.0\n-.5e1\n`))
    const asc = sortTableRows(table, { column: 0, direction: 'asc' }).map(row => row.id)
    expect(asc).toEqual([6, 3, 5, 1, 4, 2])
    expect(sortTableRows(table, { column: 0, direction: 'desc' }).map(row => row.id)).toEqual([2, 1, 4, 3, 5, 6])
  })

  it('counts every record even when only a bounded slice is drawn', () => {
    const body = Array.from({ length: 1200 }, (_, index) => `${index},${index * 2}`).join('\n')
    const table = buildTypedTable(parseDelimited(`n,double\n${body}\n`))

    expect(table.rows).toHaveLength(1200)
    expect(table.columns[0]?.kind).toBe('number')
  })

  it('types a ragged file in time proportional to its cells, not width × height', () => {
    // 3,000 one-cell records plus one 3,000-cell record: 6,000 cells, 9M width × height slots.
    const wide = Array.from({ length: 3000 }, (_, index) => String(index))
    const records: (null | string)[][] = [['h'], wide, ...Array.from({ length: 3000 }, () => ['1'])]
    let reads = 0

    const counted = records.map(row =>
      new Proxy(row, {
        get(target, key, receiver) {
          if (typeof key === 'string' && /^\d+$/.test(key)) {
            reads++
          }

          return Reflect.get(target, key, receiver)
        }
      })
    )

    const table = buildTypedTable(counted)

    expect(table.columns).toHaveLength(3000)
    expect(table.columns[0]?.kind).toBe('number')
    expect(reads).toBeLessThan(4 * 6001)
  })
})
