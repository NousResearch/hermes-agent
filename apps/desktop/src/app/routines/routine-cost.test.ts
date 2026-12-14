import { describe, expect, it } from 'vitest'

import type { CronForecast, CronJob, CronJobUsage } from '@/hermes'

import { periodSpend, projectChecks, rankRoutines, routineCheckKind, runSpend } from './routine-cost'
import { routineCostCopy } from './routine-cost-copy'
import { previewLines } from './routine-cost-preview'

const en = routineCostCopy('en')

const forecast = (checks: number, extra: Partial<CronForecast> = {}): CronForecast => ({
  checks,
  first_at: null,
  horizon_hours: 24,
  kind: 'interval',
  last_at: null,
  limited: false,
  remaining: null,
  scheduled: checks,
  ...extra
})

const usage = (extra: Partial<CronJobUsage> = {}): CronJobUsage => ({
  api_calls: 8,
  calls_per_run: 4,
  checks: 2,
  cost_per_run: 0.02,
  cost_usd: 0.04,
  enabled: true,
  failed: 0,
  history_limited: false,
  included_runs: 0,
  job_id: 'job',
  last_attempt_at: null,
  last_run_at: null,
  model_runs: 2,
  models: ['m'],
  name: 'Inbox check',
  no_agent: false,
  profile: 'default',
  retries: 0,
  script: false,
  silent_checks: 0,
  tokens: 2000,
  tokens_per_run: 1000,
  unknown_cost_runs: 0,
  ...extra
})

const job = (extra: Partial<CronJob>): CronJob => ({ enabled: true, id: 'job', ...extra })

describe('a routine schedule cost preview', () => {
  it('shows a five-minute schedule as the next day of checks, capped by the runs left', () => {
    const open = projectChecks(forecast(288), 'agent', null)
    expect([open.checks, open.agentRuns, open.cost, open.frequent]).toEqual([288, { max: 288, min: 288 }, 'no-history', true])
    expect(previewLines(open, 'agent', en, 'en')[0]).toBe('288 checks in the next 24 hours.')

    const capped = projectChecks(forecast(6, { limited: true, remaining: 6, scheduled: 288 }), 'agent', null)
    expect(capped.agentRuns).toEqual({ max: 6, min: 6 })
    expect(previewLines(capped, 'agent', en, 'en').slice(0, 2)).toEqual([
      '6 checks in the next 24 hours.',
      'Capped by the 6 left in its run limit.'
    ])
  })

  it('prices the day only from recorded runs, and a gated monitor as a range', () => {
    const agent = projectChecks(forecast(288), 'agent', usage())
    expect(agent.modelCalls).toEqual({ max: 1152, min: 1152 })
    expect(agent.dayCostUsd?.max).toBeCloseTo(5.76)

    const gated = projectChecks(forecast(288), 'gated', usage())
    expect(gated.agentRuns).toEqual({ max: 288, min: 0 })
    expect(gated.dayCostUsd?.min).toBe(0)
    expect(gated.frequent).toBe(false)
    expect(previewLines(gated, 'gated', en, 'en')).toContain('Between $0.00 and $5.76 a day at this pace.')
  })

  it('keeps unknown provider pricing unknown and a script-only routine free of model calls', () => {
    const unknown = projectChecks(forecast(288), 'agent', usage({ cost_per_run: null, cost_usd: null, unknown_cost_runs: 2 }))
    expect([unknown.cost, unknown.dayCostUsd]).toEqual(['unknown', null])
    expect(previewLines(unknown, 'agent', en, 'en')).toContain(en.costUnknown)
    expect(previewLines(unknown, 'agent', en, 'en').join(' ')).not.toMatch(/\$/)

    const script = projectChecks(forecast(288), 'script', usage())
    expect([script.cost, script.agentRuns, script.modelCalls]).toEqual(['none', { max: 0, min: 0 }, null])
    expect(previewLines(script, 'script', en, 'en')).toContain(en.scriptOnly)
  })

  it('reads how a check reaches the model from the job itself', () => {
    expect(routineCheckKind(null)).toBe('agent')
    expect(routineCheckKind(job({ script: 'watch.py' }))).toBe('gated')
    expect(routineCheckKind(job({ no_agent: true, script: 'watch.py' }))).toBe('script')
  })
})

describe('ranking recurring work', () => {
  it('ranks same-named routines on separate agents independently, by spend when all are priced', () => {
    const cheap = usage({ cost_usd: 0.1, job_id: 'a', profile: 'default', tokens: 9000 })
    const costly = usage({ cost_usd: 0.9, job_id: 'a', profile: 'research', tokens: 1000 })
    const { basis, rows } = rankRoutines([cheap, costly])
    expect(basis).toBe('cost')
    expect(rows.map(row => row.profile)).toEqual(['research', 'default'])
  })

  it('falls back to tokens when any routine ran unpriced, so unknown never ranks as free', () => {
    const priced = usage({ cost_usd: 0.9, job_id: 'a', tokens: 1000 })
    const unpriced = usage({ cost_per_run: null, cost_usd: null, job_id: 'b', tokens: 50_000, unknown_cost_runs: 2 })
    const { basis, rows } = rankRoutines([priced, unpriced])
    expect(basis).toBe('tokens')
    expect(rows.map(row => row.job_id)).toEqual(['b', 'a'])
  })

  it('treats a partly priced routine as unknown: its known spend is a floor, not a rank', () => {
    const priced = usage({ cost_usd: 0.2, job_id: 'a', name: 'Inbox check', tokens: 500 })
    const partly = usage({ cost_usd: 0.1, job_id: 'b', model_runs: 2, name: 'Inbox check', tokens: 1000, unknown_cost_runs: 1 })
    const { basis, rows } = rankRoutines([priced, partly])
    expect(basis).toBe('tokens')
    expect(rows.map(row => row.job_id)).toEqual(['b', 'a'])
  })
})

describe('a routine period spend', () => {
  it('shows the priced sum with the unpriced runs beside it, never folded in as 0', () => {
    expect(periodSpend(usage({ cost_usd: 0.6, unknown_cost_runs: 1 }), en, 'en')).toBe('$0.60 + cost unknown for 1 run')
    expect(periodSpend(usage({ cost_usd: null, unknown_cost_runs: 2 }), en, 'en')).toBe('cost unknown for 2 runs')
    expect(periodSpend(usage({ cost_usd: 1.5, unknown_cost_runs: 0 }), en, 'en')).toBe('$1.50')
  })
})

describe('a run row spend', () => {
  it('never shows a model charge for a run that made no model call', () => {
    expect(runSpend({ api_calls: 0, cost_kind: 'none', cost_usd: 0, tokens: 0 })).toEqual({ kind: 'none' })
    expect(runSpend({ api_calls: 2, cost_kind: 'unknown', cost_usd: null, tokens: 10 })).toEqual({ kind: 'unknown' })
    expect(runSpend({ api_calls: 2, cost_kind: 'estimated', cost_usd: 0.25, tokens: 10 })).toEqual({ kind: 'usd', usd: 0.25 })
  })
})
