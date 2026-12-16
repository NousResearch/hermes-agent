import type { RequestWindowBucket, RequestWindowKind, RequestWindowResponse, RequestWindowRow } from '@/types/hermes'

/** The longest window the backend reads (`/api/analytics/requests`). */
export const MAX_WINDOW_SECONDS = 366 * 86_400

export const WINDOW_KINDS: readonly RequestWindowKind[] = ['main', 'child', 'auxiliary']

const BUCKET_KEYS: readonly (keyof RequestWindowBucket)[] = [
  'requests',
  'input_tokens',
  'cache_read_tokens',
  'cache_write_tokens',
  'output_tokens',
  'reasoning_tokens',
  'observed_usd',
  'estimated_usd',
  'unpriced_requests'
]

const pad = (value: number) => String(value).padStart(2, '0')

/** `YYYY-MM-DDTHH:mm` in the machine's local time: the value a `datetime-local` input shows. */
export function localInputValue(date: Date): string {
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`
}

/** Epoch seconds of a `datetime-local` value read as local time, or null when it is not one. */
export function parseLocalInput(value: string): null | number {
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/.test(value)) {
    return null
  }

  const ms = new Date(value).getTime()

  return Number.isFinite(ms) ? ms / 1000 : null
}

/** `[start, end)` in epoch seconds when both inputs parse, end is after start and the span fits. */
export function windowBounds(from: string, to: string): { end: number; start: number } | null {
  const start = parseLocalInput(from)
  const end = parseLocalInput(to)

  if (start === null || end === null || end <= start || end - start > MAX_WINDOW_SECONDS) {
    return null
  }

  return { end, start }
}

export function emptyBucket(): RequestWindowBucket {
  return {
    cache_read_tokens: 0,
    cache_write_tokens: 0,
    estimated_usd: 0,
    input_tokens: 0,
    observed_usd: 0,
    output_tokens: 0,
    reasoning_tokens: 0,
    requests: 0,
    unpriced_requests: 0
  }
}

function addBucket(into: RequestWindowBucket, from: RequestWindowBucket | undefined) {
  for (const key of BUCKET_KEYS) {
    into[key] += from?.[key] ?? 0
  }
}

const sortedUnion = (lists: readonly (readonly string[])[]) => [...new Set(lists.flat())].sort()

/** Several agents' windows as one: each agent's requests are distinct, so every count adds. */
export function mergeRequestWindows(windows: readonly RequestWindowResponse[]): RequestWindowResponse {
  const [first] = windows
  const merged: RequestWindowResponse = {
    attribution: !windows.some(w => w.attribution === false),
    by_kind: { auxiliary: emptyBucket(), child: emptyBucket(), main: emptyBucket() },
    end: first?.end ?? 0,
    providers: sortedUnion(windows.map(w => w.providers)),
    rows: windows.flatMap(w => w.rows).sort((a, b) => a.recorded_at - b.recorded_at),
    sources: sortedUnion(windows.map(w => w.sources)),
    start: first?.start ?? 0,
    total: emptyBucket(),
    unrecorded: { replies: 0, sessions: 0 }
  }

  for (const window of windows) {
    addBucket(merged.total, window.total)

    for (const kind of WINDOW_KINDS) {
      addBucket(merged.by_kind[kind], window.by_kind?.[kind])
    }

    merged.unrecorded.replies += window.unrecorded?.replies ?? 0
    merged.unrecorded.sessions += window.unrecorded?.sessions ?? 0
  }

  return merged
}

export interface WindowFilters {
  provider: string
  source: string
}

const isoLocal = (epochSeconds: number) => {
  const date = new Date(epochSeconds * 1000)
  const offset = -date.getTimezoneOffset()
  const sign = offset >= 0 ? '+' : '-'

  return `${localInputValue(date)}:${pad(date.getSeconds())}${sign}${pad(Math.floor(Math.abs(offset) / 60))}:${pad(Math.abs(offset) % 60)}`
}

/** The exact question a window answers: bounds, filters and the agents asked. A settled answer is
 *  exportable only while the screen still asks the same question. */
export function windowQueryKey(
  bounds: { end: number; start: number },
  filters: WindowFilters,
  scopes: readonly { connectionId: null | string; profile: string }[]
): string {
  return JSON.stringify([
    bounds.start,
    bounds.end,
    filters.provider,
    filters.source,
    scopes.map(scope => [scope.connectionId, scope.profile])
  ])
}

/** A route label the user's own machine or account names: a URL or filesystem path, a weight file,
 *  a loopback/IPv4 host, `host:port`, or an AWS ARN (it carries the account id). Bedrock's `...-v1:0`
 *  stays readable (one-digit suffix). */
const LOCATION_LABEL =
  /arn:|:\/|^[~.]?[/\\]|^[a-z]:[/\\]|[/\\]\.{0,2}[/\\]|\.(?:gguf|bin|safetensors|pt|onnx)$|(?:localhost|\d{1,3}(?:\.\d{1,3}){3})(?:[:/]|$)|[^/:]+:\d{2,5}(?:\/|$)/i

/** A route label safe to write to a file someone may share: a short catalog-style id, else `local`. */
export function exportLabel(value: unknown): string {
  if (typeof value !== 'string' || !value) {
    return ''
  }

  const label = value.trim()

  return label.length > 128 || /\s/.test(label) || LOCATION_LABEL.test(label) ? 'local' : label
}

const numberOr = (value: unknown, fallback: null | number) =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

/** One exported request, written field by field: a field a backend adds later never rides along, and
 *  a model, provider, source or task that names a local path or host is replaced with `local`. */
function exportRow(row: RequestWindowRow) {
  return {
    recorded_at: isoLocal(row.recorded_at),
    kind: WINDOW_KINDS.includes(row.kind) ? row.kind : 'main',
    task: exportLabel(row.task),
    model: exportLabel(row.model),
    provider: exportLabel(row.provider),
    source: exportLabel(row.source),
    api_calls: numberOr(row.api_calls, 0),
    input_tokens: numberOr(row.input_tokens, 0),
    cache_read_tokens: numberOr(row.cache_read_tokens, 0),
    cache_write_tokens: numberOr(row.cache_write_tokens, 0),
    output_tokens: numberOr(row.output_tokens, 0),
    reasoning_tokens: numberOr(row.reasoning_tokens, 0),
    observed_usd: numberOr(row.observed_usd, null),
    estimated_usd: numberOr(row.estimated_usd, null)
  }
}

const exportBucket = (bucket: RequestWindowBucket | undefined) =>
  Object.fromEntries(BUCKET_KEYS.map(key => [key, numberOr(bucket?.[key], 0)])) as unknown as RequestWindowBucket

/** The export file: the window in local time, the filters, the itemized totals and one row per
 *  request: times, kinds, route labels and numbers only. */
export function windowExport(window: RequestWindowResponse, filters: WindowFilters) {
  return {
    window: { end: isoLocal(window.end), start: isoLocal(window.start) },
    filters: { provider: exportLabel(filters.provider) || null, source: exportLabel(filters.source) || null },
    total: exportBucket(window.total),
    by_kind: Object.fromEntries(WINDOW_KINDS.map(kind => [kind, exportBucket(window.by_kind?.[kind])])),
    unrecorded: {
      replies: numberOr(window.unrecorded?.replies, 0),
      sessions: numberOr(window.unrecorded?.sessions, 0)
    },
    rows: window.rows.map(exportRow)
  }
}

export function windowExportFilename(window: RequestWindowResponse) {
  return `hermes-usage-${localInputValue(new Date(window.start * 1000)).replace(/[:T]/g, '')}-${localInputValue(
    new Date(window.end * 1000)
  ).replace(/[:T]/g, '')}.json`
}
