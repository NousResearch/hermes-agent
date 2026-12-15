// Parses a ```chart fence into a validated spec. The fence is untrusted model
// output, so anything that does not fit the shape returns null and the block
// shows its source instead.

export type CategoryChartType = 'area' | 'bar' | 'line'

// What the fence says about how its numbers were made. Shown as stated, never
// filled in: a key the model left out stays out.
export const NOTE_KEYS = ['source', 'aggregation', 'filters', 'missing', 'denominator'] as const

export type ChartNoteKey = (typeof NOTE_KEYS)[number]

export type ChartNotes = Partial<Record<ChartNoteKey, string>>

// Where the input came from, as the run stated it: a display name (never
// opened or fetched), the SHA-256 of the original bytes, sheet, range and a run
// identifier. Every key is optional and none is filled in.
export const PROVENANCE_KEYS = ['file', 'sha256', 'sheet', 'range', 'run'] as const

export type ChartProvenanceKey = (typeof PROVENANCE_KEYS)[number]

export type ChartProvenance = Partial<Record<ChartProvenanceKey, string>>

// `color` is the series' place in the fence, so a series keeps its hue when
// another one is hidden.
interface SeriesBase {
  color: number
  name: string
  unit: string
}

interface CategorySeries extends SeriesBase {
  values: readonly (number | null)[]
}

export interface CategoryChartSpec {
  kind: 'category'
  notes: ChartNotes
  provenance: ChartProvenance
  series: readonly CategorySeries[]
  title: string
  type: CategoryChartType
  x: readonly string[]
}

export type ChartPoint = readonly [x: number, y: number]

interface PointSeries extends SeriesBase {
  points: readonly ChartPoint[]
}

export interface PointChartSpec {
  kind: 'points'
  notes: ChartNotes
  provenance: ChartProvenance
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
const MAX_NOTE_CHARS = 500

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

// Optional text field: absent reads as '', any other type fails the spec.
function readText(raw: Json, key: string): string | null {
  const value = raw[key]

  if (value === undefined) {
    return ''
  }

  return typeof value === 'string' && value.length <= MAX_NOTE_CHARS ? value : null
}

function readNotes(raw: Json): ChartNotes | null {
  if (raw.notes === undefined) {
    return {}
  }

  if (!isObject(raw.notes)) {
    return null
  }

  const notes: ChartNotes = {}

  for (const key of NOTE_KEYS) {
    const value = readText(raw.notes, key)

    if (value === null) {
      return null
    }

    if (value.trim()) {
      notes[key] = value.trim()
    }
  }

  return notes
}

const SHA256 = /^[0-9a-f]{64}$/i

// Same rules as notes; a stated hash must be 64 hex characters (stored lower
// case) or the spec fails, so a malformed hash can never read as checkable.
function readProvenance(raw: Json): ChartProvenance | null {
  if (raw.provenance === undefined) {
    return {}
  }

  if (!isObject(raw.provenance)) {
    return null
  }

  const provenance: ChartProvenance = {}

  for (const key of PROVENANCE_KEYS) {
    const value = readText(raw.provenance, key)?.trim()

    if (value === undefined) {
      return null
    }

    if (!value) {
      continue
    }

    if (key === 'sha256') {
      if (!SHA256.test(value)) {
        return null
      }

      provenance.sha256 = value.toLowerCase()
    } else {
      provenance[key] = value
    }
  }

  return provenance
}

// Every entry must read, or the whole chart fails: a chart that silently drops
// a series would show the user a different answer than the model gave.
function readAll<T>(
  entries: readonly unknown[],
  read: (entry: Json) => Omit<T, keyof SeriesBase> | null
): (SeriesBase & Omit<T, keyof SeriesBase>)[] | null {
  if (entries.length > MAX_SERIES) {
    return null
  }

  const out: (SeriesBase & Omit<T, keyof SeriesBase>)[] = []

  for (const [color, entry] of entries.entries()) {
    const value = isObject(entry) ? read(entry) : null
    const name = isObject(entry) ? readName(entry) : null
    const unit = isObject(entry) ? readText(entry, 'unit') : null

    if (value === null || name === null || unit === null) {
      return null
    }

    out.push({ ...value, color, name, unit })
  }

  return out.length > 0 ? out : null
}

function readCategoryChart(raw: Json, type: CategoryChartType): CategoryChartSpec | null {
  const { series, x } = raw

  if (!Array.isArray(series) || !Array.isArray(x) || x.length === 0 || x.length > MAX_POINTS || !x.every(isLabel)) {
    return null
  }

  const parsed = readAll<CategorySeries>(series, ({ values }) =>
    Array.isArray(values) && values.length === x.length && values.every(isValue) ? { values } : null
  )

  const notes = readNotes(raw)
  const provenance = readProvenance(raw)

  if (!notes || !provenance || !parsed?.some(entry => entry.values.some(value => value !== null))) {
    return null
  }

  return {
    kind: 'category',
    notes,
    provenance,
    series: parsed,
    title: readTitle(raw),
    type,
    x: x.map(String)
  }
}

function readPointChart(raw: Json): PointChartSpec | null {
  if (!Array.isArray(raw.series)) {
    return null
  }

  const parsed = readAll<PointSeries>(raw.series, ({ points }) =>
    Array.isArray(points) && points.length > 0 && points.length <= MAX_POINTS && points.every(isPoint)
      ? { points }
      : null
  )

  const notes = readNotes(raw)
  const provenance = readProvenance(raw)

  return (
    parsed &&
    notes &&
    provenance && {
      kind: 'points',
      notes,
      provenance,
      series: parsed,
      title: readTitle(raw),
      type: 'scatter'
    }
  )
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
