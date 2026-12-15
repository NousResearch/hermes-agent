import { describe, expect, it } from 'vitest'

import { buildTypedTable, parseDelimited, sortTableRows, tableDelimiterForPath } from './delimited-table'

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
