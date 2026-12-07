// Parses a ```chart fence into a validated spec. The fence is untrusted model
// output, so anything that does not fit the shape returns null and the block
// shows its source instead.

export type CategoryChartType = 'area' | 'bar' | 'line'

interface CategorySeries {
  name: string
  values: readonly (number | null)[]
}

export interface CategoryChartSpec {
  kind: 'category'
  series: readonly CategorySeries[]
  title: string
  type: CategoryChartType
  x: readonly string[]
}

export type ChartPoint = readonly [x: number, y: number]

interface PointSeries {
  name: string
  points: readonly ChartPoint[]
}

export interface PointChartSpec {
  kind: 'points'
  series: readonly PointSeries[]
  title: string
  type: 'scatter'
}

export type ChartSpec = CategoryChartSpec | PointChartSpec

type ChartType = ChartSpec['type']

type Json = Record<string, unknown>

// Limits keep one fence cheap to parse and draw on the transcript's hot path.
// Seven series is one per app chart hue (SERIES_COLORS in chart-plot.tsx); past
// any limit the block shows its source rather than a silently truncated chart.
const MAX_SERIES = 7
const MAX_POINTS = 500
const MAX_SOURCE_CHARS = 64 * 1024

const isObject = (value: unknown): value is Json => typeof value === 'object' && value !== null && !Array.isArray(value)

// Finite is not enough: near ±1e308 the axis span itself overflows to Infinity.
const MAX_MAGNITUDE = 1e15

const isFiniteNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= MAX_MAGNITUDE

const isValue = (value: unknown): value is number | null => value === null || isFiniteNumber(value)

const isLabel = (value: unknown): value is number | string => typeof value === 'string' || isFiniteNumber(value)

const isPoint = (value: unknown): value is ChartPoint =>
  Array.isArray(value) && value.length === 2 && isFiniteNumber(value[0]) && isFiniteNumber(value[1])

// A missing name is fine (one-series charts rarely need a legend); a name of
// the wrong type means the model built something else, so the spec fails.
function readName(raw: Json): string | null {
  if (raw.name === undefined) {
    return ''
  }

  return typeof raw.name === 'string' ? raw.name : null
}

// Every entry must read, or the whole chart fails: a chart that silently drops
// a series would show the user a different answer than the model gave.
function readAll<T>(entries: readonly unknown[], read: (entry: unknown) => T | null): T[] | null {
  if (entries.length > MAX_SERIES) {
    return null
  }

  const out: T[] = []

  for (const entry of entries) {
    const value = read(entry)

    if (value === null) {
      return null
    }

    out.push(value)
  }

  return out.length > 0 ? out : null
}

function readCategoryChart(raw: Json, type: CategoryChartType): CategoryChartSpec | null {
  const { series, x } = raw

  if (!Array.isArray(series) || !Array.isArray(x) || x.length === 0 || x.length > MAX_POINTS || !x.every(isLabel)) {
    return null
  }

  const parsed = readAll<CategorySeries>(series, entry => {
    const values = isObject(entry) ? entry.values : undefined

    if (!isObject(entry) || !Array.isArray(values) || values.length !== x.length || !values.every(isValue)) {
      return null
    }

    const name = readName(entry)

    return name === null ? null : { name, values }
  })

  if (!parsed?.some(entry => entry.values.some(value => value !== null))) {
    return null
  }

  return { kind: 'category', series: parsed, title: readTitle(raw), type, x: x.map(String) }
}

function readPointChart(raw: Json): PointChartSpec | null {
  if (!Array.isArray(raw.series)) {
    return null
  }

  const parsed = readAll<PointSeries>(raw.series, entry => {
    const points = isObject(entry) ? entry.points : undefined

    if (
      !isObject(entry) ||
      !Array.isArray(points) ||
      points.length === 0 ||
      points.length > MAX_POINTS ||
      !points.every(isPoint)
    ) {
      return null
    }

    const name = readName(entry)

    return name === null ? null : { name, points }
  })

  return parsed && { kind: 'points', series: parsed, title: readTitle(raw), type: 'scatter' }
}

const readTitle = (raw: Json) => (typeof raw.title === 'string' ? raw.title : '')

const READERS: Record<ChartType, (raw: Json) => ChartSpec | null> = {
  area: raw => readCategoryChart(raw, 'area'),
  bar: raw => readCategoryChart(raw, 'bar'),
  line: raw => readCategoryChart(raw, 'line'),
  scatter: readPointChart
}

function readJson(code: string): Json | null {
  try {
    const raw: unknown = JSON.parse(code)

    return isObject(raw) ? raw : null
  } catch {
    return null
  }
}

export function parseChartSpec(code: string): ChartSpec | null {
  const raw = code.length > MAX_SOURCE_CHARS ? null : readJson(code)
  const type = raw?.type

  if (!raw || typeof type !== 'string' || !Object.hasOwn(READERS, type)) {
    return null
  }

  return READERS[type as ChartType](raw)
}
