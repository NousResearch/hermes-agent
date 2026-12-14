import type { CronForecast, CronJob, CronJobUsage, CronRunUsage } from '@/hermes'

import type { RoutineCostCopy } from './routine-cost-copy'

// What a routine's schedule will cost (TIME-013) and what its runs did cost (TIME-014, LOCAL-045).
// Checks come from the scheduler's own reading of the schedule (`/api/cron/forecast`); model calls and
// spend only ever come from the routine's recorded runs (`/api/cron/usage`). Nothing here prices a
// model or picks a currency: spend is the backend's USD figure, and a run it could not price stays
// unknown rather than becoming 0.

/** How a check reaches the model: every time, only when its script wakes the agent, or never. */
export type RoutineCheckKind = 'agent' | 'gated' | 'script'

export function routineCheckKind(job: CronJob | null): RoutineCheckKind {
  if (job?.no_agent) {
    return 'script'
  }

  return job?.script ? 'gated' : 'agent'
}

/** Above this many checks a day, an agent routine that calls the model on every check is "frequent". */
export const FREQUENT_CHECKS_PER_DAY = 24

export type ProjectedCost = 'included' | 'known' | 'no-history' | 'none' | 'unknown'

export interface Range {
  min: number
  max: number
}

export interface CheckProjection {
  checks: number
  limited: boolean
  remaining: null | number
  /** Agent runs over the day: every check, none to every check (script gate), or none. */
  agentRuns: Range
  /** Model calls over the day at the recent pace; null before any run called a model. */
  modelCalls: null | Range
  /** USD over the day at the recent pace; set only when `cost` is `known`. */
  dayCostUsd: null | Range
  cost: ProjectedCost
  frequent: boolean
}

function agentRuns(kind: RoutineCheckKind, checks: number): Range {
  return kind === 'agent' ? { max: checks, min: checks } : { max: kind === 'gated' ? checks : 0, min: 0 }
}

function scale(range: Range, by: number): Range {
  return { max: range.max * by, min: range.min * by }
}

function projectedCost(kind: RoutineCheckKind, usage: CronJobUsage | null | undefined): ProjectedCost {
  if (kind === 'script') {
    return 'none'
  }

  if (!usage || usage.model_runs === 0) {
    return 'no-history'
  }

  if (usage.unknown_cost_runs > 0 || usage.cost_per_run === null) {
    return 'unknown'
  }

  return usage.included_runs === usage.model_runs ? 'included' : 'known'
}

/** The next day of a routine: its checks (capped by the runs a limit leaves), the agent runs they can
 *  start, and, from its own recorded runs, the model calls and spend at that pace. */
export function projectChecks(
  forecast: CronForecast,
  kind: RoutineCheckKind,
  usage?: CronJobUsage | null
): CheckProjection {
  const runs = agentRuns(kind, forecast.checks)
  const cost = projectedCost(kind, usage)
  const history = usage && usage.model_runs > 0 && kind !== 'script' ? usage : null

  return {
    agentRuns: runs,
    checks: forecast.checks,
    cost,
    dayCostUsd: cost === 'known' && history ? scale(runs, history.cost_per_run ?? 0) : null,
    frequent: kind === 'agent' && forecast.checks > FREQUENT_CHECKS_PER_DAY,
    limited: forecast.limited,
    modelCalls: history ? scale(runs, history.calls_per_run ?? 0) : null,
    remaining: forecast.remaining
  }
}

/** The backend's USD figure; sub-dollar amounts keep a third digit so a cent-level run is not $0.00. */
export function formatUsd(value: number, locale: string): string {
  return new Intl.NumberFormat(locale, {
    currency: 'USD',
    maximumFractionDigits: value > 0 && value < 1 ? 3 : 2,
    minimumFractionDigits: 2,
    style: 'currency'
  }).format(value)
}

export function formatCount(value: number, locale: string): string {
  return new Intl.NumberFormat(locale, { maximumFractionDigits: value < 10 ? 1 : 0 }).format(value)
}

/** One run's spend as shown in its row: no model call, a plan route, unpriced, or a USD amount. */
export type RunSpend = { kind: 'included' | 'none' | 'unknown' } | { kind: 'usd'; usd: number }

export function runSpend(usage: CronRunUsage): RunSpend {
  if (usage.cost_kind === 'none' || usage.cost_kind === 'included' || usage.cost_kind === 'unknown') {
    return { kind: usage.cost_kind }
  }

  return usage.cost_usd === null ? { kind: 'unknown' } : { kind: 'usd', usd: usage.cost_usd }
}

/** The period's spend: the priced runs' sum, plus how many runs no route priced (never folded in as
 *  0), or only that when none was priced. */
export function periodSpend(usage: CronJobUsage, copy: RoutineCostCopy, locale: string): string {
  const unknown = usage.unknown_cost_runs > 0 ? copy.unknownRuns(usage.unknown_cost_runs) : ''

  if (usage.cost_usd === null) {
    return unknown || copy.unknownShort
  }

  const known = formatUsd(usage.cost_usd, locale)

  return unknown ? `${known} + ${unknown}` : known
}

/** A routine's share of its agent's tokens over the same period (0–100), or null when the agent
 *  recorded none. Tokens, not spend: both sides always have them, while a sum of mixed priced and
 *  unpriced sessions would compare unlike things. The routine side is `share_tokens`, counted over the
 *  same columns as the agent's totals (input, output, cache reads). */
export function shareOfAgentTokens(routineTokens: number, agentTokens: number): null | number {
  return agentTokens > 0 ? Math.min(100, (routineTokens / agentTokens) * 100) : null
}

export type RankBasis = 'cost' | 'tokens'

/** Every model run of the routine has a price (a partly priced routine's known spend is a floor). */
const fullyPriced = (row: CronJobUsage) => row.model_runs === 0 || (row.cost_usd !== null && row.unknown_cost_runs === 0)

/** The Usage page's ranking, highest first. By spend only when every run of every routine that called
 *  a model was priced; otherwise by tokens, so a routine whose spend is wholly or partly unknown is
 *  never ranked as if the unknown part cost nothing. Ties fall to checks, then a stable name/agent/id
 *  order: two same-named routines on different agents or models keep separate places. */
export function rankRoutines<T extends CronJobUsage>(rows: readonly T[]): { basis: RankBasis; rows: T[] } {
  const basis: RankBasis = rows.every(fullyPriced) ? 'cost' : 'tokens'
  const spend = (row: T) => (basis === 'cost' ? (row.cost_usd ?? 0) : row.tokens)

  const ranked = [...rows].sort(
    (left, right) =>
      spend(right) - spend(left) ||
      right.tokens - left.tokens ||
      right.checks - left.checks ||
      left.name.localeCompare(right.name) ||
      left.profile.localeCompare(right.profile) ||
      left.job_id.localeCompare(right.job_id)
  )

  return { basis, rows: ranked }
}
