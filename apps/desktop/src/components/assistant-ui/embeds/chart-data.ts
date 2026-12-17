// One labeled series set feeds the chart, the data table and the CSV export,
// so hiding a series changes all three the same way. Everything here is read
// from the fence; nothing is estimated from the drawing.

import type { ChartSpec } from './chart-spec'

export type ChartCell = number | string | null

export interface ChartRows {
  head: readonly string[]
  rows: readonly (readonly ChartCell[])[]
}

/** The spec with hidden series removed. Series keep their `color` slot. */
export function visibleSpec(spec: ChartSpec, hidden: ReadonlySet<number>): ChartSpec {
  if (hidden.size === 0) {
    return spec
  }

  return spec.kind === 'points'
    ? { ...spec, series: spec.series.filter(entry => !hidden.has(entry.color)) }
    : { ...spec, series: spec.series.filter(entry => !hidden.has(entry.color)) }
}

const withUnit = (label: string, unit: string) => (unit ? `${label} (${unit})` : label)

/** Header and raw cells for the visible series; a gap stays null. */
export function chartRows(spec: ChartSpec): ChartRows {
  if (spec.kind === 'points') {
    // One unit for every series (a blank one counts) goes in the y header;
    // otherwise each row's series label carries its own.
    const units = new Set(spec.series.map(entry => entry.unit))
    const shared = units.size === 1 ? spec.series[0]!.unit : null

    return {
      head: ['', 'x', withUnit('y', shared ?? '')],
      rows: spec.series.flatMap(entry =>
        entry.points.map(([x, y]) => [shared === null ? withUnit(entry.name, entry.unit) : entry.name, x, y])
      )
    }
  }

  return {
    head: ['', ...spec.series.map(entry => withUnit(entry.name, entry.unit))],
    rows: spec.x.map((label, i) => [label, ...spec.series.map(entry => entry.values[i] ?? null)])
  }
}

// Spreadsheet apps run a cell starting with = + - @ as a formula; text from
// the model is quoted as text instead. Numbers are written as numbers.
function csvCell(cell: ChartCell): string {
  if (cell === null) {
    return ''
  }

  if (typeof cell === 'number') {
    return String(cell)
  }

  const text = /^[=+\-@\t\r]/.test(cell) ? `'${cell}` : cell

  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

export function chartCsv(spec: ChartSpec): string {
  const { head, rows } = chartRows(spec)
  const header = spec.kind === 'points' ? ['series', ...head.slice(1)] : [head[0] || 'x', ...head.slice(1)]

  return [header, ...rows].map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n'
}

export function chartFileName(spec: ChartSpec): string {
  const stem = spec.title
    .trim()
    .replace(/[^\p{L}\p{N}]+/gu, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60)

  return `${stem || 'chart'}.csv`
}

export interface MissingCount {
  missing: number
  name: string
  total: number
}

export interface ChartChecks {
  /** x labels are all dates but not in ascending order. */
  datesUnordered: boolean
  /** Per visible series with at least one gap. */
  missing: readonly MissingCount[]
}

const ISO_DATE = /^\d{4}-\d{2}(-\d{2})?([T ][\d:.]+Z?)?$/

function datesUnordered(labels: readonly string[]): boolean {
  if (labels.length < 2 || !labels.every(label => ISO_DATE.test(label))) {
    return false
  }

  // ISO dates of one shape sort as text.
  return labels.some((label, i) => i > 0 && label < labels[i - 1]!)
}

/** Facts counted from the fence itself, shown beside what it states. */
export function chartChecks(spec: ChartSpec): ChartChecks {
  if (spec.kind === 'points') {
    return { datesUnordered: false, missing: [] }
  }

  return {
    datesUnordered: datesUnordered(spec.x),
    missing: spec.series
      .map(entry => ({
        missing: entry.values.filter(value => value === null).length,
        name: entry.name,
        total: entry.values.length
      }))
      .filter(entry => entry.missing > 0)
  }
}
