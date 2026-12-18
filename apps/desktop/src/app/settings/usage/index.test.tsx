import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { AnalyticsResponse } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { $shellChoice } from '@/store/shell-variant'

import type { AgentUsageScope } from './load'

import { UsageSettings } from './index'

const AGENTS = [
  {
    connectionId: 'local',
    gateway: 'Workstation',
    id: '["local","default"]',
    label: 'Alpha',
    profile: 'default'
  },
  {
    connectionId: 'local',
    gateway: 'Workstation',
    id: '["local","research"]',
    label: 'Research',
    profile: 'research'
  }
]

const mocks = vi.hoisted(() => ({
  loadUsageAnalytics: vi.fn<
    (period: number, scopes: AgentUsageScope[]) => Promise<{ error: string; usage: AnalyticsResponse }>
  >(async () => ({
    error: '',
    usage: {
      by_model: [],
      daily: [],
      period_days: 30,
      skills: {
        summary: { distinct_skills_used: 0, total_skill_actions: 0, total_skill_edits: 0, total_skill_loads: 0 },
        top_skills: []
      },
      totals: {
        total_actual_cost: 0,
        total_api_calls: 3,
        total_cache_read: 0,
        total_estimated_cost: 0,
        total_input: 100,
        total_output: 50,
        total_reasoning: 0,
        total_sessions: 4
      }
    }
  }))
}))

vi.mock('./load', () => ({ loadUsageAnalytics: mocks.loadUsageAnalytics }))

const routineMocks = vi.hoisted(() => ({ loadRoutineUsage: vi.fn(async () => ({ missingAgents: [] as string[], rows: [], unavailable: false })) }))

vi.mock('./routine-load', () => ({ loadRoutineUsage: routineMocks.loadRoutineUsage }))

vi.mock('../../chat/sidebar/use-simplified-agents', () => ({
  useSimplifiedAgents: () => ({ agents: AGENTS }),
  useSimplifiedOwner: () => 'local'
}))

vi.mock('../billing/use-billing-state', () => ({
  FALLBACK_PORTAL_BILLING_URL: 'https://portal.example/billing',
  useBillingState: () => ({ data: { data: { portal_url: 'https://portal.example/billing' }, ok: true } })
}))

beforeEach(() => $shellChoice.set(true))
afterEach(() => {
  cleanup()
  mocks.loadUsageAnalytics.mockClear()
  routineMocks.loadRoutineUsage.mockClear()
  queryClient.clear()
  $shellChoice.set(null)
})

it('fetches once with the deduplicated machine scopes and settles without a render loop', async () => {
  render(
    <MemoryRouter>
      <UsageSettings />
    </MemoryRouter>
  )

  expect(await screen.findByText('4')).toBeTruthy()
  await waitFor(() => expect(mocks.loadUsageAnalytics).toHaveBeenCalledTimes(1))
  const settle = Promise.withResolvers<void>()
  setTimeout(settle.resolve, 50)
  await settle.promise
  expect(mocks.loadUsageAnalytics).toHaveBeenCalledTimes(1)

  const scopes = mocks.loadUsageAnalytics.mock.calls[0]?.[1]

  expect(scopes).toEqual([
    { connectionId: 'local', profile: 'default' },
    { connectionId: 'local', profile: 'research' }
  ])
})

it('the page refresh re-reads the routines ranked below the chat totals, not only the totals', async () => {
  mocks.loadUsageAnalytics.mockResolvedValueOnce({
    error: '',
    usage: { by_model: [], daily: [], period_days: 30 } as never
  })
  render(
    <MemoryRouter>
      <UsageSettings />
    </MemoryRouter>
  )

  await waitFor(() => expect(routineMocks.loadRoutineUsage).toHaveBeenCalledTimes(1))

  fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))

  await waitFor(() => expect(mocks.loadUsageAnalytics).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(routineMocks.loadRoutineUsage).toHaveBeenCalledTimes(2))

  expect(await screen.findByText('4')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
  await waitFor(() => expect(mocks.loadUsageAnalytics).toHaveBeenCalledTimes(3))
  await waitFor(() => expect(routineMocks.loadRoutineUsage).toHaveBeenCalledTimes(3))
})

it('warns that the routine ranking leaves out an agent whose read failed', async () => {
  routineMocks.loadRoutineUsage.mockResolvedValueOnce({ missingAgents: ['Research'], rows: [], unavailable: false })
  render(
    <MemoryRouter>
      <UsageSettings />
    </MemoryRouter>
  )

  expect(await screen.findByText('Routines on Research could not be read, so they are missing from this list.')).toBeTruthy()
})
