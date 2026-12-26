import { beforeEach, expect, it, vi } from 'vitest'

import type { AnalyticsResponse } from '@/types/hermes'

import { loadUsageAnalytics } from './load'

const mocks = vi.hoisted(() => ({ getUsageAnalytics: vi.fn() }))

vi.mock('@/hermes', () => ({ getUsageAnalytics: mocks.getUsageAnalytics }))

const getUsageAnalytics = mocks.getUsageAnalytics

const analytics = (sessions: number): AnalyticsResponse => ({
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
    total_sessions: sessions
  }
})

const A = { connectionId: 'local', profile: 'default' }
const B = { connectionId: 'local', profile: 'research' }

beforeEach(() => getUsageAnalytics.mockReset())

it('asks one agent for its own profile', async () => {
  getUsageAnalytics.mockResolvedValue(analytics(2))

  const result = await loadUsageAnalytics(7, [A])

  expect(getUsageAnalytics).toHaveBeenCalledTimes(1)
  expect(getUsageAnalytics).toHaveBeenCalledWith(7, A)
  expect(result).toMatchObject({ error: '', usage: { totals: { total_sessions: 2 } } })
})

it('asks every agent in parallel and folds the answers together', async () => {
  getUsageAnalytics.mockResolvedValueOnce(analytics(2)).mockResolvedValueOnce(analytics(3))

  const result = await loadUsageAnalytics(30, [A, B])

  expect(getUsageAnalytics).toHaveBeenCalledTimes(2)
  expect(getUsageAnalytics).toHaveBeenNthCalledWith(1, 30, A)
  expect(getUsageAnalytics).toHaveBeenNthCalledWith(2, 30, B)
  expect(result).toMatchObject({ error: '', usage: { period_days: 30, totals: { total_sessions: 5 } } })
})

it('keeps the answers it got when one agent fails', async () => {
  getUsageAnalytics.mockResolvedValueOnce(analytics(2)).mockRejectedValueOnce(new Error('backend down'))

  const result = await loadUsageAnalytics(7, [A, B])

  expect(result.error).toBe('backend down')
  expect(result.usage.totals.total_sessions).toBe(2)
})

it('falls back to the active scope when the machine has no agent rows', async () => {
  getUsageAnalytics.mockResolvedValue(analytics(1))

  await loadUsageAnalytics(90, [])

  expect(getUsageAnalytics).toHaveBeenCalledWith(90)
})
