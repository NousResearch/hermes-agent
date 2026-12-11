import { expect, it } from 'vitest'

import type { AnalyticsResponse } from '@/types/hermes'

import { mergeUsageAnalytics } from './aggregate'

const response = (overrides: Partial<AnalyticsResponse> = {}): AnalyticsResponse => ({
  by_model: [],
  daily: [],
  period_days: 7,
  skills: {
    summary: { distinct_skills_used: 0, total_skill_actions: 0, total_skill_edits: 0, total_skill_loads: 0 },
    top_skills: []
  },
  totals: {
    total_actual_cost: 0,
    total_api_calls: 0,
    total_cache_read: 0,
    total_estimated_cost: 0,
    total_input: 0,
    total_output: 0,
    total_reasoning: 0,
    total_sessions: 0
  },
  ...overrides
})

const daily = (day: string, input: number, output: number) => ({
  actual_cost: 0,
  api_calls: 1,
  cache_read_tokens: 0,
  day,
  estimated_cost: 0,
  input_tokens: input,
  output_tokens: output,
  reasoning_tokens: 0,
  sessions: 1
})

it('sums totals and nullable counters', () => {
  const merged = mergeUsageAnalytics(
    [
      response({
        totals: {
          total_actual_cost: 1,
          total_api_calls: 2,
          total_cache_read: null,
          total_estimated_cost: 3,
          total_input: 10,
          total_output: 4,
          total_reasoning: null,
          total_sessions: 1
        }
      }),
      response({
        totals: {
          total_actual_cost: 2,
          total_api_calls: null,
          total_cache_read: 5,
          total_estimated_cost: 4,
          total_input: 6,
          total_output: null,
          total_reasoning: 2,
          total_sessions: 3
        }
      })
    ],
    30
  )

  expect(merged.period_days).toBe(30)
  expect(merged.totals).toEqual({
    total_actual_cost: 3,
    total_api_calls: 2,
    total_cache_read: 5,
    total_cache_write: 0,
    total_estimated_cost: 7,
    total_input: 16,
    total_output: 4,
    total_reasoning: 2,
    total_sessions: 4
  })
})

it('merges daily rows by date in ascending order', () => {
  const merged = mergeUsageAnalytics(
    [
      response({ daily: [daily('2026-01-02', 4, 2), daily('2026-01-01', 1, 1)] }),
      response({ daily: [daily('2026-01-02', 3, 5), daily('2026-01-03', 2, 0)] })
    ],
    7
  )

  expect(merged.daily.map(row => row.day)).toEqual(['2026-01-01', '2026-01-02', '2026-01-03'])
  expect(merged.daily[1]).toMatchObject({ input_tokens: 7, output_tokens: 7, sessions: 2 })
})

it('merges models and skills by name, descending by usage', () => {
  const merged = mergeUsageAnalytics(
    [
      response({
        by_model: [
          { api_calls: 1, estimated_cost: 1, input_tokens: 10, model: 'alpha', output_tokens: 5, sessions: 1 },
          { api_calls: 4, input_tokens: 40, model: 'beta', estimated_cost: 2, output_tokens: 10, sessions: 2 }
        ],
        skills: {
          summary: { distinct_skills_used: 1, total_skill_actions: 3, total_skill_edits: 0, total_skill_loads: 3 },
          top_skills: [
            { last_used_at: 100, manage_count: 0, percentage: 100, skill: 'alpha', total_count: 3, view_count: 3 }
          ]
        }
      }),
      response({
        by_model: [
          { api_calls: 2, estimated_cost: 1, input_tokens: 30, model: 'alpha', output_tokens: 15, sessions: 1 }
        ],
        skills: {
          summary: { distinct_skills_used: 1, total_skill_actions: 5, total_skill_edits: 1, total_skill_loads: 4 },
          top_skills: [
            { last_used_at: 200, manage_count: 1, percentage: 100, skill: 'beta', total_count: 5, view_count: 4 },
            { last_used_at: 90, manage_count: 1, percentage: 100, skill: 'alpha', total_count: 1, view_count: 1 }
          ]
        }
      })
    ],
    7
  )

  expect(merged.by_model.map(row => row.model)).toEqual(['alpha', 'beta'])
  expect(merged.by_model[0]).toMatchObject({ input_tokens: 40, output_tokens: 20, sessions: 2, api_calls: 3 })
  expect(merged.skills.top_skills.map(row => row.skill)).toEqual(['beta', 'alpha'])
  expect(merged.skills.top_skills[1]).toMatchObject({ total_count: 4, manage_count: 1, last_used_at: 100 })
  expect(merged.skills.summary).toEqual({
    distinct_skills_used: 2,
    total_skill_actions: 8,
    total_skill_edits: 1,
    total_skill_loads: 7
  })
})

it('returns a well-formed empty period for no responses', () => {
  expect(mergeUsageAnalytics([], 90)).toMatchObject({
    by_model: [],
    daily: [],
    period_days: 90,
    skills: { top_skills: [] },
    totals: { total_input: 0, total_sessions: 0 }
  })
})

it('preserves the cache split across agents and ranks models by their full token volume', () => {
  const merged = mergeUsageAnalytics(
    [
      response({
        daily: [{ ...daily('2026-12-12', 10, 5), cache_read_tokens: 900, cache_write_tokens: 20 }],
        by_model: [
          {
            api_calls: 1,
            estimated_cost: 0,
            input_tokens: 10,
            output_tokens: 5,
            cache_read_tokens: 900,
            cache_write_tokens: 20,
            model: 'cached',
            sessions: 1
          }
        ],
        totals: { ...response().totals, total_input: 10, total_output: 5, total_cache_read: 900, total_cache_write: 20 }
      }),
      response({
        daily: [{ ...daily('2026-12-12', 100, 5), cache_read_tokens: 10, cache_write_tokens: 30 }],
        by_model: [
          {
            api_calls: 1,
            estimated_cost: 0,
            input_tokens: 100,
            output_tokens: 5,
            cache_read_tokens: 10,
            cache_write_tokens: 30,
            model: 'uncached',
            sessions: 1
          }
        ],
        totals: { ...response().totals, total_input: 100, total_output: 5, total_cache_read: 10, total_cache_write: 30 }
      })
    ],
    7
  )
  expect(merged.daily[0]).toMatchObject({
    input_tokens: 110,
    output_tokens: 10,
    cache_read_tokens: 910,
    cache_write_tokens: 50
  })
  expect(merged.totals).toMatchObject({
    total_input: 110,
    total_output: 10,
    total_cache_read: 910,
    total_cache_write: 50
  })
  expect(merged.by_model.map(row => row.model)).toEqual(['cached', 'uncached'])
})
