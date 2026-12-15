import { beforeEach, expect, it, vi } from 'vitest'

import type { CronJobUsage } from '@/types/cron'

import { loadRoutineUsage } from './routine-load'

const mocks = vi.hoisted(() => ({ getCronUsage: vi.fn() }))

vi.mock('@/hermes', () => ({ getCronUsage: mocks.getCronUsage }))

const getCronUsage = mocks.getCronUsage

const row = (job_id: string, extra: Partial<CronJobUsage> = {}) => ({ checks: 3, job_id, name: 'Inbox check', ...extra })

const HOME = { connectionId: 'local', label: 'Hermes', profile: 'default' }
const WORK = { connectionId: 'local', label: 'Work', profile: 'work' }

beforeEach(() => getCronUsage.mockReset())

it('keeps two agents’ same-named routines as two rows, each with its own owner', async () => {
  getCronUsage.mockResolvedValueOnce([row('a1', { models: ['m-big'] })]).mockResolvedValueOnce([row('a1', { models: ['m-small'] })])

  const { rows, unavailable } = await loadRoutineUsage(30, [HOME, WORK])

  expect(getCronUsage).toHaveBeenNthCalledWith(1, 30, { connectionId: 'local', profile: 'default' })
  expect(getCronUsage).toHaveBeenNthCalledWith(2, 30, { connectionId: 'local', profile: 'work' })
  expect(unavailable).toBe(false)
  expect(rows.map(entry => [entry.agentLabel, entry.scope.profile, entry.models])).toEqual([
    ['Hermes', 'default', ['m-big']],
    ['Work', 'work', ['m-small']]
  ])
})

const refuse = async () => {
  throw new Error('404')
}

it('keeps the agents that answered when one fails, and names the one missing from the ranking', async () => {
  getCronUsage.mockResolvedValueOnce([row('a1')]).mockImplementationOnce(refuse)

  expect(await loadRoutineUsage(7, [HOME, WORK])).toMatchObject({
    missingAgents: ['Work'],
    rows: [{ job_id: 'a1' }],
    unavailable: false
  })
})

it('says routine usage is unavailable only when every agent refused the read', async () => {
  getCronUsage.mockImplementationOnce(refuse).mockImplementationOnce(refuse)

  expect(await loadRoutineUsage(7, [HOME, WORK])).toEqual({ missingAgents: ['Hermes', 'Work'], rows: [], unavailable: true })
})
