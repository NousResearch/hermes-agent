import { type LinearScale, linearScale } from './chart-scale'
import type { CategoryChartSpec, PointChartSpec } from './chart-spec'

// The app's chart hues (styles.css, a light and a dark value each), one per
// series. Painting with var() keeps the chart in step with mode and skin
// changes without re-rendering.
export const SERIES_COLORS = [
  'var(--ui-blue)',
  'var(--ui-green)',
  'var(--ui-orange)',
  'var(--ui-purple)',
  'var(--ui-red)',
  'var(--ui-cyan)',
  'var(--ui-yellow)'
] as const

// A fixed viewBox scaled to the column width: no layout reads while drawing.
export const WIDTH = 600
export const HEIGHT = 240
export const PLOT = { bottom: HEIGHT - 28, left: 44, right: WIDTH - 12, top: 12 }

const tickFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2, notation: 'compact' })

const MAX_X_LABELS = 8
const MAX_LABEL_CHARS = 12

const clip = (label: string) => (label.length > MAX_LABEL_CHARS ? `${label.slice(0, MAX_LABEL_CHARS - 1)}…` : label)

export function YAxis({ scale }: { scale: LinearScale }) {
  return scale.ticks.map(tick => (
    <g key={tick}>
      <line
        stroke="currentColor"
        strokeOpacity={0.15}
        x1={PLOT.left}
        x2={PLOT.right}
        y1={scale.at(tick)}
        y2={scale.at(tick)}
      />
      <text dominantBaseline="middle" fill="currentColor" textAnchor="end" x={PLOT.left - 6} y={scale.at(tick)}>
        {tickFormat.format(tick)}
      </text>
    </g>
  ))
}

function XLabel({ children, x }: { children: string; x: number }) {
  return (
    <text dominantBaseline="hanging" fill="currentColor" textAnchor="middle" x={x} y={PLOT.bottom + 8}>
      {children}
    </text>
  )
}

export function ValueXAxis({ scale }: { scale: LinearScale }) {
  return scale.ticks.map(tick => (
    <XLabel key={tick} x={scale.at(tick)}>
      {tickFormat.format(tick)}
    </XLabel>
  ))
}

// Every k-th category, so long axes don't overprint; the tooltip and the data
// table carry every label in full.
export function CategoryXAxis({ geometry, labels }: { geometry: CategoryGeometry; labels: readonly string[] }) {
  const every = Math.ceil(labels.length / MAX_X_LABELS)

  return labels.map((label, i) =>
    i % every === 0 ? (
      <XLabel key={i} x={geometry.center(i)}>
        {clip(label)}
      </XLabel>
    ) : null
  )
}

export interface CategoryGeometry {
  band: number
  /** Center of category i. */
  center: (i: number) => number
  y: LinearScale
}

export function categoryGeometry(spec: CategoryChartSpec): CategoryGeometry {
  const values = spec.series.flatMap(entry => entry.values.filter(value => value !== null))
  // Bars and areas measure from zero; a line reads better fitted to its range.
  const [min, max] =
    spec.type === 'line' ? [Math.min(...values), Math.max(...values)] : [Math.min(0, ...values), Math.max(0, ...values)]
  const band = (PLOT.right - PLOT.left) / spec.x.length

  return { band, center: i => PLOT.left + band * (i + 0.5), y: linearScale(min, max, PLOT.bottom, PLOT.top) }
}

// Runs of consecutive non-null values; a null breaks the line.
function runs(values: readonly (number | null)[]): [index: number, value: number][][] {
  const out: [number, number][][] = []
  let current: [number, number][] = []

  values.forEach((value, i) => {
    if (value === null) {
      current = []
    } else {
      if (current.length === 0) {
        out.push(current)
      }

      current.push([i, value])
    }
  })

  return out
}

// A lone value (gaps on both sides) becomes a zero-length segment, which the
// round line cap draws as a dot.
function linePath(values: readonly (number | null)[], { center, y }: CategoryGeometry): string {
  return runs(values)
    .map(run => {
      const path = run.map(([i, value], k) => `${k === 0 ? 'M' : 'L'}${center(i)},${y.at(value)}`).join('')

      return run.length === 1 ? `${path}L${path.slice(1)}` : path
    })
    .join('')
}

function areaPath(values: readonly (number | null)[], geometry: CategoryGeometry): string {
  const { center, y } = geometry
  const base = y.at(0)

  return runs(values)
    .map(run => {
      const top = run.map(([i, value], k) => `${k === 0 ? 'M' : 'L'}${center(i)},${y.at(value)}`).join('')
      const first = run[0]![0]
      const last = run[run.length - 1]![0]

      return `${top}L${center(last)},${base}L${center(first)},${base}Z`
    })
    .join('')
}

export interface PointGeometry {
  x: LinearScale
  y: LinearScale
}

export function pointGeometry(spec: PointChartSpec): PointGeometry {
  const points = spec.series.flatMap(entry => entry.points)
  const xs = points.map(([x]) => x)
  const ys = points.map(([, y]) => y)

  return {
    x: linearScale(Math.min(...xs), Math.max(...xs), PLOT.left, PLOT.right),
    y: linearScale(Math.min(...ys), Math.max(...ys), PLOT.bottom, PLOT.top)
  }
}

export function ScatterMarks({ geometry: { x, y }, spec }: { geometry: PointGeometry; spec: PointChartSpec }) {
  return spec.series.map((entry, s) =>
    entry.points.map(([px, py], i) => (
      <circle
        cx={x.at(px)}
        cy={y.at(py)}
        data-slot="chart-mark"
        fill={SERIES_COLORS[s]}
        fillOpacity={0.8}
        key={`${s}:${i}`}
        r={4}
      />
    ))
  )
}

interface MarksProps {
  geometry: CategoryGeometry
  spec: CategoryChartSpec
}

function BarMarks({ geometry: { band, y }, spec }: MarksProps) {
  const width = (band * 0.7) / spec.series.length

  return spec.series.map((entry, s) =>
    entry.values.map((value, i) =>
      value === null ? null : (
        <rect
          data-slot="chart-mark"
          fill={SERIES_COLORS[s]}
          height={Math.abs(y.at(value) - y.at(0))}
          key={`${s}:${i}`}
          width={width}
          x={PLOT.left + band * i + band * 0.15 + width * s}
          y={Math.min(y.at(value), y.at(0))}
        />
      )
    )
  )
}

function LineMarks({ geometry, spec }: MarksProps) {
  return spec.series.map((entry, s) => (
    <path
      d={linePath(entry.values, geometry)}
      data-slot="chart-mark"
      fill="none"
      key={s}
      stroke={SERIES_COLORS[s]}
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={2}
    />
  ))
}

function AreaMarks({ geometry, spec }: MarksProps) {
  return spec.series.map((entry, s) => (
    <g key={s}>
      <path d={areaPath(entry.values, geometry)} data-slot="chart-mark" fill={SERIES_COLORS[s]} fillOpacity={0.2} />
      <path
        d={linePath(entry.values, geometry)}
        fill="none"
        stroke={SERIES_COLORS[s]}
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth={2}
      />
    </g>
  ))
}

export const CATEGORY_MARKS = { area: AreaMarks, bar: BarMarks, line: LineMarks } as const

/** Where the tooltip for a mark is pinned, in viewBox units. */
export interface ChartAnchor {
  x: number
  y: number
}

// Invisible full-height bands, drawn last so they take the pointer over the
// marks: hovering anywhere in a category's column shows all its values.
export function CategoryHits({
  geometry,
  length,
  onHover
}: {
  geometry: CategoryGeometry
  length: number
  onHover: (index: number) => void
}) {
  return Array.from({ length }, (_, i) => (
    <rect
      data-slot="chart-hit"
      fill="transparent"
      height={PLOT.bottom - PLOT.top}
      key={i}
      onPointerEnter={() => onHover(i)}
      width={geometry.band}
      x={PLOT.left + geometry.band * i}
      y={PLOT.top}
    />
  ))
}

export function CategoryGuide({ geometry, index }: { geometry: CategoryGeometry; index: number }) {
  return (
    <rect
      fill="currentColor"
      fillOpacity={0.08}
      height={PLOT.bottom - PLOT.top}
      width={geometry.band}
      x={PLOT.left + geometry.band * index}
      y={PLOT.top}
    />
  )
}

// A hit circle wider than the dot, so small points stay easy to hover.
export function PointHits({
  geometry: { x, y },
  onHover,
  spec
}: {
  geometry: PointGeometry
  onHover: (series: number, index: number) => void
  spec: PointChartSpec
}) {
  return spec.series.map((entry, s) =>
    entry.points.map(([px, py], i) => (
      <circle
        cx={x.at(px)}
        cy={y.at(py)}
        data-slot="chart-hit"
        fill="transparent"
        key={`${s}:${i}`}
        onPointerEnter={() => onHover(s, i)}
        r={10}
      />
    ))
  )
}

export function PointRing({ anchor, series }: { anchor: ChartAnchor; series: number }) {
  return <circle cx={anchor.x} cy={anchor.y} fill="none" r={7} stroke={SERIES_COLORS[series]} strokeWidth={2} />
}
