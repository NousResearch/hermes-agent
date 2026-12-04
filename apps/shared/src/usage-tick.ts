import type { PlanGauge, SessionStats, SessionUsagePayload, Usage } from './gateway-contract.generated.js'

/** The owner's `session.usage` tick (`SessionUsagePayload`, canonical counters at the top level or the classic sidecar ticker's nested `usage`) or its `session.stats` reply (`SessionStats`). */
export type UsageTickPayload = SessionStats | SessionUsagePayload

/** What `usageFromTick` computes from top-level counters: the `Usage` fields both status bars read. */
export interface TickUsage {
  active_subagents?: number
  avg_latency_s?: number
  avg_tps?: number
  cache_hit_pct?: number
  cache_warm_until?: number
  calls: number
  completion: number
  compressions?: number
  context_estimated?: boolean
  context_max?: number
  context_percent?: number
  context_source?: string
  context_used?: number
  input: number
  model?: string
  output: number
  plan_gauge?: PlanGauge
  prompt: number
  reasoning: number
  total: number
}

type Count = 'calls' | 'completion' | 'input' | 'output' | 'prompt' | 'reasoning' | 'total'
type CountSource =
  | 'api_calls'
  | 'completion_tokens'
  | 'input_tokens'
  | 'output_tokens'
  | 'prompt_tokens'
  | 'reasoning_tokens'
  | 'total_tokens'

const num = (value: null | number | undefined): number | undefined =>
  value !== null && value !== undefined && Number.isFinite(value) ? value : undefined

const round1 = (value: number) => Math.round(value * 10) / 10
const pct = (part: number, whole: number) => Math.max(0, Math.min(100, Math.round((part / whole) * 100)))

// `TickUsage` key ← owner stats key(s), first non-zero wins (`gateway/session_usage.py::tui_usage`).
const COUNTERS: [Count, CountSource[]][] = [
  ['calls', ['api_calls']],
  ['input', ['input_tokens', 'prompt_tokens']],
  ['output', ['output_tokens', 'completion_tokens']],
  ['reasoning', ['reasoning_tokens']],
  ['prompt', ['prompt_tokens']],
  ['completion', ['completion_tokens']],
  ['total', ['total_tokens']]
]

function contextFields(p: UsageTickPayload): Partial<TickUsage> {
  const used = num(p.last_prompt_tokens) ?? 0
  const max = num(p.context_length) ?? 0
  const compressions = num(p.compression_count)
  // A compressor, sized or not, sets `context_source` (`tui_usage`'s keying; `_get_usage`'s `if comp`).
  const fields: Partial<TickUsage> = p.context_source == null || compressions === undefined ? {} : { compressions }

  if (!max) {
    // The owner's own tick always reports `context_length`; null or 0 means it cannot size the
    // window now, so the readout is cleared instead of keeping the previous model's. A sidecar
    // tick omits the field and changes nothing.
    return p.context_length === undefined ? fields : { ...fields, context_max: 0 }
  }

  // The window is a reading even before anything is counted in it: `update_model` adopts the new
  // model's window and zeroes the previous model's occupancy. Occupancy figures stay absent until
  // there is one -- `mergeUsage`/`mergeUsageStable` drop the carried ones (`dropStaleContext`), so
  // the bar shows the window with an unknown occupancy, never a measured `0`.
  if (!used) {
    return { ...fields, context_max: max }
  }

  const source = p.context_source || 'provider_usage'
  const clamped = Math.min(used, max)

  return {
    ...fields,
    context_estimated: source !== 'provider_usage',
    context_max: max,
    context_percent: pct(clamped, max),
    context_source: source,
    context_used: clamped
  }
}

function rateFields(p: UsageTickPayload): Partial<TickUsage> {
  const fields: Partial<TickUsage> = {}
  const promptTotal = num(p.prompt_tokens) ?? 0
  const cacheRead = num(p.cache_read_tokens) ?? 0
  const latency = num(p.avg_latency_s)
  const tps = num(p.tokens_per_s)
  const subagents = num(p.active_subagents)

  if (promptTotal > 0 && cacheRead > 0) {
    fields.cache_hit_pct = pct(cacheRead, promptTotal)
  }

  if (latency !== undefined) {
    fields.avg_latency_s = round1(latency)
  }

  if (tps !== undefined) {
    fields.avg_tps = round1(tps)
  }

  if (subagents !== undefined) {
    fields.active_subagents = subagents
  }

  return fields
}

/** A canonical local viewer's `session.usage` tick carries the owner's session-cumulative counters at the top level; the classic sidecar ticker's nested `usage` passes through unchanged. Each figure maps only when its source is present, so a partial tick never zeroes a counter it did not carry (`session_usage.tui_usage` is the Python twin used for `message.complete.usage`). */
export function usageFromTick<Nested = Usage>(
  payload: null | undefined | (UsageTickPayload & { usage?: Nested | null })
): Nested | Partial<TickUsage> | undefined {
  if (!payload) {
    return undefined
  }

  if ('usage' in payload && payload.usage) {
    return payload.usage
  }

  const usage: Partial<TickUsage> = {}

  for (const [key, sources] of COUNTERS) {
    const values = sources.map(source => num(payload[source]))
    const value = values.find(Boolean) ?? values.find(v => v !== undefined)

    if (value !== undefined) {
      usage[key] = value
    }
  }

  const derived: Partial<TickUsage> = { ...usage, ...contextFields(payload), ...rateFields(payload) }

  if (payload.plan_gauge) {
    derived.plan_gauge = payload.plan_gauge
  }

  const warmUntil = num(payload.prompt_cache_warm_until)

  if (warmUntil !== undefined) {
    derived.cache_warm_until = warmUntil
  }

  if (Object.keys(derived).length === 0) {
    return undefined
  }

  return payload.model ? { ...derived, model: payload.model } : derived
}

/** Context figures priced by a previous window. A payload that states a `context_max` without a
 *  measured `context_used` reports the window alone: a model switch adopts the new model's window
 *  and zeroes the old model's occupancy (`ContextCompressor.update_model`), so the old figures are
 *  not readings in the new window. A shallow merge would pair them, so they are dropped here and the
 *  bar renders the occupancy as unknown (`—`) instead of as a measured zero. Anything the payload
 *  itself carries always wins. */
const CONTEXT_READINGS = ['context_used', 'context_percent', 'context_estimated', 'context_source'] as const

type ContextPatch = {
  context_estimated?: boolean | null
  context_max?: null | number
  context_percent?: null | number
  context_source?: null | string
  context_used?: null | number
}

export function dropStaleContext<P extends object>(next: ContextPatch, merged: P): P {
  if (next.context_max === undefined || typeof next.context_used === 'number') {
    return merged
  }

  for (const key of CONTEXT_READINGS) {
    if (next[key] === undefined) {
      delete (merged as Partial<TickUsage>)[key]
    }
  }

  return merged
}

/** Merge a usage payload into the stored one: a partial tick keeps the fields it omits, but the plan gauge and the prompt cache's end follow the latest complete payload. Both builders (`gateway/session_usage.py::tui_usage`, `tui_gateway/server.py::_get_usage`) always send `calls` and send `plan_gauge` only on a window plan and `cache_warm_until` only while the cache window is known, so a complete payload without one means it no longer applies and the old value goes. */
export function mergeUsage<
  P extends object,
  N extends { cache_warm_until?: unknown; calls?: number; plan_gauge?: unknown }
>(previous: P, next: N | null | undefined): P & Partial<N> {
  const merged = { ...previous, ...next } as P & Partial<N>

  if (next?.calls !== undefined) {
    for (const key of ['plan_gauge', 'cache_warm_until'] as const) {
      if (next[key] == null) {
        delete (merged as Record<string, unknown>)[key]
      }
    }
  }

  return dropStaleContext((next ?? {}) as Partial<TickUsage>, merged)
}

/** Whether the prompt cache is live at `nowMs`: true before `cache_warm_until`, false at or after it
 * (0 included: the next message rewrites the prefix), undefined while the window is unknown. */
export function promptCacheLive(warmUntil: null | number | undefined, nowMs: number): boolean | undefined {
  return typeof warmUntil === 'number' && Number.isFinite(warmUntil) ? nowMs < warmUntil * 1000 : undefined
}

/** How long a live prompt cache has left, for the status bars: whole minutes (`4m`, `1h 5m`), `<1m` in the
 *  last minute, so a bar re-renders once a minute. Same rule as `agent/prompt_cache_clock.py::prompt_cache_time_left`. */
export function promptCacheTimeLeft(warmUntil: number, nowMs: number): string {
  const remaining = Math.floor(warmUntil - nowMs / 1000)

  if (remaining < 60) {
    return '<1m'
  }

  const minutes = Math.floor(remaining / 60) % 60
  const hours = Math.floor(remaining / 3600)

  return hours ? (minutes ? `${hours}h ${minutes}m` : `${hours}h`) : `${minutes}m`
}

/** When `promptCacheTimeLeft` next changes (ms epoch): as each whole minute left runs out, the last one at
 *  the deadline. A bar that does not tick schedules one re-render there. */
export function promptCacheNextChangeMs(warmUntil: number, nowMs: number): number {
  return (warmUntil - 60 * Math.floor(Math.max(0, warmUntil - nowMs / 1000) / 60)) * 1000
}

/** The widest label `promptCacheTimeLeft` can show from `nowMs` to the deadline: the countdown is not
 *  monotonic in width (`1m` → `<1m`, `2h` → `1h 59m`), so a bar that reserves space up front reserves this. */
export function promptCacheWidestTimeLeft(warmUntil: number, nowMs: number): string {
  const hours = Math.floor(Math.max(0, warmUntil - nowMs / 1000) / 3600)

  return hours ? `${hours}h 59m` : '<1m'
}
