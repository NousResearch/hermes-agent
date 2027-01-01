// @vitest-environment jsdom
import { beforeEach, expect, it } from 'vitest'

import type { CronJob } from '@/hermes'
import { dropAgentSidebarPreferences, migrateAgentSidebarPreferences } from '@/store/agent-sidebar-preferences'
import { beginCronJobsRequest, commitCronJobsRequest } from '@/store/cron'
import { $dismissedRoutineRuns } from '@/store/dismissed-routine-runs'

import { $routineJobs, dismissRoutineFailure } from './routine-dismissal'
import { routineFailureDismissible, routineIssue } from './routine-model'

const NOW = Date.parse('2026-11-12T12:00:00Z')

const failing = {
  enabled: true,
  id: 'job',
  last_error: 'boom',
  last_run_at: '2026-11-12T09:00:00Z',
  last_status: 'error',
  latest_execution: { id: 'run-1', status: 'failed' },
  profile: 'research',
  state: 'scheduled'
} as CronJob

/** The issue the first listed routine shows once `connection`'s backend answers `job`. */
function issueOn(connection: string, job: CronJob) {
  commitCronJobsRequest(beginCronJobsRequest(`${connection}\u0000all`), [job])

  return routineIssue($routineJobs.get()[0], NOW)
}

beforeEach(() => $dismissedRoutineRuns.set({}))

it('belongs to one machine, agent, routine and run', () => {
  expect(issueOn('mini', failing)).toBe('failed')
  dismissRoutineFailure(failing)

  expect(issueOn('mini', failing)).toBeNull()
  expect(issueOn('mini', { ...failing, latest_execution: { id: 'run-2', status: 'failed' } })).toBe('failed')
  expect(issueOn('mini', { ...failing, last_run_at: '2026-11-12T10:00:00Z' })).toBe('failed')
  expect(issueOn('mini', { ...failing, id: 'other' })).toBe('failed')
  expect(issueOn('mini', { ...failing, profile: 'ops' })).toBe('failed')
  expect(issueOn('studio', failing)).toBe('failed')
})

it('covers a run whose result was not delivered', () => {
  const undelivered = {
    ...failing,
    last_error: null,
    last_status: 'delivery_failed',
    latest_execution: { delivery_outcome: 'failed', id: 'run-1', status: 'completed' }
  }

  expect(issueOn('mini', undelivered)).toBe('delivery')
  dismissRoutineFailure(undelivered)
  expect(issueOn('mini', undelivered)).toBeNull()

  // A slot missed while the computer slept adds a ledger row, not a run: the job still reports the old one.
  expect(issueOn('mini', { ...undelivered, latest_execution: { id: 'gap', status: 'missed' } })).toBeNull()
})

it('stays dismissed once the ledger drops that run, until the job runs again', () => {
  issueOn('mini', failing)
  dismissRoutineFailure(failing)

  expect(issueOn('mini', { ...failing, latest_execution: null })).toBeNull()
  expect(issueOn('mini', { ...failing, last_run_at: '2026-11-13T09:00:00Z', latest_execution: null })).toBe('failed')
})

it('is not offered when the routine can no longer be scheduled', () => {
  expect(routineFailureDismissible(failing, NOW)).toBe(true)
  expect(routineFailureDismissible({ ...failing, next_run_at: null, state: 'error' }, NOW)).toBe(false)
  expect(routineFailureDismissible({ ...failing, next_run_at: null, state: 'completed' }, NOW)).toBe(true)
})

it('does not hide an overdue slot behind a dismissed failure', () => {
  const overdue = { ...failing, next_run_at: '2026-11-12T10:00:00Z' }
  issueOn('mini', overdue)
  dismissRoutineFailure(overdue)

  expect(issueOn('mini', overdue)).toBe('overdue')
})

it('follows a renamed agent and is forgotten with a deleted one', () => {
  issueOn('mini', failing)
  dismissRoutineFailure(failing)
  migrateAgentSidebarPreferences({ connectionId: 'mini', profile: 'research' }, 'lab')

  expect(issueOn('mini', failing)).toBe('failed')
  expect(issueOn('mini', { ...failing, profile: 'lab' })).toBeNull()

  dropAgentSidebarPreferences({ connectionId: 'mini', profile: 'lab' })
  expect($dismissedRoutineRuns.get()).toEqual({})
})
