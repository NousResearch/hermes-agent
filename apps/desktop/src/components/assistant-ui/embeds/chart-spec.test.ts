import { describe, expect, it } from 'vitest'

import { parseChartSpec } from './chart-spec'

describe('parseChartSpec', () => {
  it('reads a bar chart over categories', () => {
    expect(parseChartSpec('{"type":"bar","x":["Mon","Tue"],"series":[{"name":"Tasks","values":[4,7]}]}')).toEqual({
      kind: 'category',
      notes: {},
      provenance: {},
      series: [{ color: 0, name: 'Tasks', unit: '', values: [4, 7] }],
      title: '',
      type: 'bar',
      x: ['Mon', 'Tue']
    })
  })

  it.each(['line', 'area'])('keeps the %s type', type => {
    expect(parseChartSpec(`{"type":"${type}","x":["a"],"series":[{"values":[1]}]}`)?.type).toBe(type)
  })

  it.each(['pie', 'BAR', '', 3])('rejects the unsupported type %j', type => {
    expect(parseChartSpec(JSON.stringify({ series: [{ values: [1] }], type, x: ['a'] }))).toBeNull()
  })

  it('keeps null values as gaps and reads numeric categories as labels', () => {
    const spec = parseChartSpec('{"type":"line","x":[2024,2025,2026],"series":[{"name":"Rev","values":[1.5,null,-2]}]}')

    expect(spec).toMatchObject({
      series: [{ values: [1.5, null, -2] }],
      x: ['2024', '2025', '2026']
    })
  })

  it.each([
    ['a value that is a string', { series: [{ values: ['4'] }], x: ['a'] }],
    ['a value count that differs from x', { series: [{ values: [1, 2] }], x: ['a'] }],
    ['an object category', { series: [{ values: [1] }], x: [{}] }],
    ['no series', { series: [], x: ['a'] }],
    ['no categories', { series: [{ values: [] }], x: [] }],
    ['only gaps', { series: [{ values: [null] }], x: ['a'] }],
    ['a series name that is not text', { series: [{ name: 3, values: [1] }], x: ['a'] }],
    ['a value too large to scale', { series: [{ values: [1e308, -1e308] }], x: ['a', 'b'] }]
  ])('rejects %s', (_label, body) => {
    expect(parseChartSpec(JSON.stringify({ type: 'bar', ...body }))).toBeNull()
  })

  it('reads units and stated notes, and rejects them when they are not text', () => {
    const spec = parseChartSpec(
      JSON.stringify({
        notes: { aggregation: ' monthly sum ', extra: 'ignored', filters: '' },
        series: [{ name: 'Rev', unit: 'USD', values: [1] }],
        type: 'bar',
        x: ['a']
      })
    )

    expect(spec).toMatchObject({
      notes: { aggregation: 'monthly sum' },
      series: [{ unit: 'USD' }]
    })
    expect(Object.keys(spec?.notes ?? {})).toEqual(['aggregation'])
    expect(parseChartSpec('{"type":"bar","x":["a"],"series":[{"unit":5,"values":[1]}]}')).toBeNull()
    expect(parseChartSpec('{"type":"bar","x":["a"],"notes":{"source":1},"series":[{"values":[1]}]}')).toBeNull()
  })

  it('reads stated provenance, trimmed, with the hash in lower case and blank keys left out', () => {
    const hash = 'AB'.repeat(32)

    const spec = parseChartSpec(
      JSON.stringify({
        provenance: {
          extra: 'ignored',
          file: ' sales.xlsx ',
          range: 'A1:D40',
          run: '',
          sha256: hash,
          sheet: 'Q3'
        },
        series: [{ points: [[1, 2]] }],
        type: 'scatter'
      })
    )

    expect(spec?.provenance).toEqual({
      file: 'sales.xlsx',
      range: 'A1:D40',
      sha256: 'ab'.repeat(32),
      sheet: 'Q3'
    })
    expect(parseChartSpec('{"type":"bar","x":["a"],"series":[{"values":[1]}]}')?.provenance).toEqual({})
  })

  it.each([
    ['not an object', 'sales.xlsx'],
    ['a hash that is not 64 hex characters', { sha256: 'abc123' }],
    ['a hash with a prefix', { sha256: `sha256:${'a'.repeat(64)}` }],
    ['a run that is not text', { run: 7 }],
    ['a path that is too long', { file: 'x'.repeat(501) }]
  ])('rejects provenance that is %s', (_label, provenance) => {
    expect(
      parseChartSpec(
        JSON.stringify({
          provenance,
          series: [{ values: [1] }],
          type: 'bar',
          x: ['a']
        })
      )
    ).toBeNull()
  })

  it('rejects text that is not JSON, such as a half-streamed block', () => {
    expect(parseChartSpec('{"type":"bar","x":["Mon"')).toBeNull()
  })

  it('ignores keys it does not know', () => {
    expect(parseChartSpec('{"type":"bar","colors":["red"],"x":["a"],"series":[{"values":[1],"color":"red"}]}')).toEqual(
      {
        kind: 'category',
        notes: {},
        provenance: {},
        series: [{ color: 0, name: '', unit: '', values: [1] }],
        title: '',
        type: 'bar',
        x: ['a']
      }
    )
  })
  it('reads a scatter chart from x/y points, with no categories needed', () => {
    expect(parseChartSpec('{"type":"scatter","series":[{"name":"Runs","points":[[1,2.5],[3,-4]]}]}')).toEqual({
      kind: 'points',
      notes: {},
      provenance: {},
      series: [
        {
          color: 0,
          name: 'Runs',
          unit: '',
          points: [
            [1, 2.5],
            [3, -4]
          ]
        }
      ],
      title: '',
      type: 'scatter'
    })
  })

  it.each([
    ['a point with one number', [[1]]],
    ['a point with a text coordinate', [['1', 2]]],
    ['a null point', [null]],
    ['no points', []]
  ])('rejects a scatter series with %s', (_label, points) => {
    expect(parseChartSpec(JSON.stringify({ series: [{ points }], type: 'scatter' }))).toBeNull()
  })
  describe('limits', () => {
    const bar = (seriesCount: number, length: number) =>
      JSON.stringify({
        series: Array.from({ length: seriesCount }, (_, i) => ({
          name: `s${i}`,
          values: Array(length).fill(1)
        })),
        type: 'bar',
        x: Array.from({ length }, (_, i) => `x${i}`)
      })

    it('accepts 7 series of 500 values', () => {
      expect(parseChartSpec(bar(7, 500))).not.toBeNull()
    })

    it('rejects an 8th series, one per app chart color', () => {
      expect(parseChartSpec(bar(8, 1))).toBeNull()
    })

    it('rejects a 501st value', () => {
      expect(parseChartSpec(bar(1, 501))).toBeNull()
    })

    it('rejects a scatter series of 501 points', () => {
      const points = Array.from({ length: 501 }, (_, i) => [i, i])

      expect(parseChartSpec(JSON.stringify({ series: [{ points }], type: 'scatter' }))).toBeNull()
    })

    it('rejects source over 64 KB before parsing it', () => {
      const padded = `{"type":"bar","x":["a"],"series":[{"values":[1]}],"title":"${'t'.repeat(64 * 1024)}"}`

      expect(parseChartSpec(padded)).toBeNull()
    })
  })
})
