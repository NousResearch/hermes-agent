import { describe, expect, it } from 'vitest'

import { buildTypedTable, parseDelimited, sortTableRows, tableDelimiterForPath } from './delimited-table'

describe('delimited table', () => {
  it('maps .csv/.tsv paths to their delimiter and nothing else', () => {
    expect(tableDelimiterForPath('/a/b.CSV')).toBe(',')
    expect(tableDelimiterForPath('x.tsv?v=1')).toBe('\t')
    expect(tableDelimiterForPath('x.txt')).toBeNull()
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

  it('counts every record even when only a bounded slice is drawn', () => {
    const body = Array.from({ length: 1200 }, (_, index) => `${index},${index * 2}`).join('\n')
    const table = buildTypedTable(parseDelimited(`n,double\n${body}\n`))

    expect(table.rows).toHaveLength(1200)
    expect(table.columns[0]?.kind).toBe('number')
  })
})
