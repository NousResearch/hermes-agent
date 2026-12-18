import { beforeEach, describe, expect, it, vi } from 'vitest'

const getCronJobs = vi.fn()
const getApiRequestConnection = vi.fn<() => null | string>(() => null)
const triggerCronJob = vi.fn()

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => getApiRequestConnection(),
  getCronJobs: (...args: unknown[]) => getCronJobs(...args),
  triggerCronJob: (...args: unknown[]) => triggerCronJob(...args)
}))

import type { CronJob } from '@/hermes'
import { $cronJobs, $cronJobsAwaitingRefresh, beginCronJobsRequest, commitCronJobsRequest } from '@/store/cron'

import { deferred } from '../../test/deferred'

import {
  cronRequestScope,
  mutateAndRefreshCronJobs,
  pauseResumeAcknowledgement,
  refreshCronJobs,
  triggerAndRefreshCronJobs
} from './cron-actions'

describe('triggerAndRefreshCronJobs', () => {
  beforeEach(() => {
    getApiRequestConnection.mockReset()
    getApiRequestConnection.mockReturnValue(null)
    getCronJobs.mockReset()
    triggerCronJob.mockReset()
  })

  it('replaces the local cache with the authoritative list after a trigger', async () => {
    const authoritative = [{ id: 'recurring-job', state: 'scheduled' }]
    triggerCronJob.mockResolvedValue({ id: 'deleted-one-shot', state: 'completed' })
    getCronJobs.mockResolvedValue(authoritative)

    const result = await triggerAndRefreshCronJobs('deleted-one-shot', 'work')

    expect(triggerCronJob).toHaveBeenCalledWith('deleted-one-shot')
    expect(getCronJobs).toHaveBeenCalledWith('work')
    expect(result).toEqual({ jobs: authoritative, refreshError: null, stale: false })
  })

  it('reports refresh failure separately after a successful trigger', async () => {
    const refreshError = new Error('refresh failed')
    triggerCronJob.mockResolvedValue({ id: 'job-1', state: 'scheduled' })
    getCronJobs.mockRejectedValue(refreshError)

    const result = await triggerAndRefreshCronJobs('job-1', 'all')

    expect(result).toEqual({ jobs: null, refreshError, stale: false })
  })

  it('still rejects when the trigger itself fails', async () => {
    const triggerError = new Error('trigger failed')
    triggerCronJob.mockRejectedValue(triggerError)

    await expect(triggerAndRefreshCronJobs('job-1', 'all')).rejects.toBe(triggerError)
    expect(getCronJobs).not.toHaveBeenCalled()
  })

  it('discards a trigger failure after the profile scope changes', async () => {
    const trigger = deferred<never>()
    triggerCronJob.mockReturnValue(trigger.promise)

    const resultPromise = triggerAndRefreshCronJobs('job-1', 'work')
    beginCronJobsRequest('personal')
    trigger.resolve(Promise.reject(new Error('old profile failed')) as never)

    await expect(resultPromise).resolves.toEqual({ jobs: null, refreshError: null, stale: true })
    expect(getCronJobs).not.toHaveBeenCalled()
  })

  it('discards a trigger refresh after the profile scope changes', async () => {
    const refresh = deferred<Array<{ id: string }>>()
    triggerCronJob.mockResolvedValue({ id: 'job-1', state: 'scheduled' })
    getCronJobs.mockReturnValue(refresh.promise)

    const resultPromise = triggerAndRefreshCronJobs('job-1', 'work')
    await triggerCronJob.mock.results[0]?.value

    beginCronJobsRequest('personal')
    refresh.resolve([{ id: 'work-job' }])

    await expect(resultPromise).resolves.toEqual({ jobs: null, refreshError: null, stale: true })
  })

  it('discards an older ordinary refresh that completes after a trigger refresh', async () => {
    const older = deferred<Array<{ id: string }>>()
    const newer = deferred<Array<{ id: string }>>()
    triggerCronJob.mockResolvedValue({ id: 'job-1', state: 'scheduled' })
    getCronJobs.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)

    const olderPromise = refreshCronJobs('work')
    const newerPromise = triggerAndRefreshCronJobs('job-1', 'work')
    newer.resolve([{ id: 'newer' }])
    older.resolve([{ id: 'older' }])

    await expect(newerPromise).resolves.toEqual({
      jobs: [{ id: 'newer' }],
      refreshError: null,
      stale: false
    })
    await expect(olderPromise).resolves.toEqual({ jobs: null, refreshError: null, stale: true })
  })
})

describe('mutateAndRefreshCronJobs', () => {
  beforeEach(() => {
    getApiRequestConnection.mockReset()
    getApiRequestConnection.mockReturnValue(null)
    getCronJobs.mockReset()
  })

  it('does not refresh the old profile after a successful mutation switches scope', async () => {
    const mutation = deferred<{ id: string }>()
    const resultPromise = mutateAndRefreshCronJobs('work', () => mutation.promise)

    beginCronJobsRequest('personal')
    mutation.resolve({ id: 'work-job' })

    await expect(resultPromise).resolves.toEqual({
      jobs: null,
      refreshError: null,
      stale: true,
      value: null
    })
    expect(getCronJobs).not.toHaveBeenCalled()
  })

  it('suppresses a mutation error after the profile scope changes', async () => {
    const mutation = deferred<never>()
    const resultPromise = mutateAndRefreshCronJobs('work', () => mutation.promise)

    beginCronJobsRequest('personal')
    mutation.resolve(Promise.reject(new Error('old profile failed')) as never)

    await expect(resultPromise).resolves.toEqual({
      jobs: null,
      refreshError: null,
      stale: true,
      value: null
    })
  })

  it('allows overlapping same-profile mutations to authoritatively refresh', async () => {
    const first = deferred<string>()
    const second = deferred<string>()
    getCronJobs.mockResolvedValueOnce([{ id: 'after-second' }]).mockResolvedValueOnce([{ id: 'after-both' }])

    const firstResult = mutateAndRefreshCronJobs('work', () => first.promise)
    const secondResult = mutateAndRefreshCronJobs('work', () => second.promise)

    second.resolve('second')
    await expect(secondResult).resolves.toMatchObject({ stale: false, value: 'second' })

    first.resolve('first')
    await expect(firstResult).resolves.toMatchObject({ stale: false, value: 'first' })
    expect(getCronJobs).toHaveBeenCalledTimes(2)
  })

  it('preserves a successful mutation when a newer same-profile refresh supersedes its snapshot', async () => {
    const mutation = deferred<string>()
    const mutationRefresh = deferred<Array<{ id: string }>>()
    const newerRefresh = deferred<Array<{ id: string }>>()
    getCronJobs.mockReturnValueOnce(mutationRefresh.promise).mockReturnValueOnce(newerRefresh.promise)

    const mutationResult = mutateAndRefreshCronJobs('work', () => mutation.promise)
    mutation.resolve('created')
    await vi.waitFor(() => expect(getCronJobs).toHaveBeenCalledTimes(1))

    const newerResult = refreshCronJobs('work')
    newerRefresh.resolve([{ id: 'newer' }])
    await expect(newerResult).resolves.toEqual({
      jobs: [{ id: 'newer' }],
      refreshError: null,
      stale: false
    })

    mutationRefresh.resolve([{ id: 'older' }])
    await expect(mutationResult).resolves.toEqual({
      jobs: null,
      refreshError: null,
      stale: false,
      value: 'created'
    })
  })
})

describe('a confirmed pause whose re-read fails', () => {
  const brief = (profile: string): CronJob => ({
    enabled: true,
    id: 'brief',
    next_run_at: '2026-12-15T09:00:00Z',
    profile,
    state: 'scheduled'
  })

  const paused = { enabled: false, id: 'brief', next_run_at: null, state: 'paused' }

  function showList(connection: null | string, profile: string, jobs: CronJob[]) {
    getApiRequestConnection.mockReturnValue(connection)
    commitCronJobsRequest(beginCronJobsRequest(cronRequestScope(profile)), jobs)
  }

  beforeEach(() => {
    getApiRequestConnection.mockReset()
    getCronJobs.mockReset()
    getCronJobs.mockRejectedValue(new Error('offline'))
  })

  it('keeps the row paused and marks it as waiting for a refresh', async () => {
    const work = brief('work')
    const home = brief('home')
    showList(null, 'all', [work, home])

    const result = await mutateAndRefreshCronJobs('all', async () => paused, undefined, pauseResumeAcknowledgement(work))

    expect(result.refreshError).toBeInstanceOf(Error)
    expect($cronJobs.get()).toEqual([{ ...work, enabled: false, next_run_at: null, state: 'paused' }, home])
    expect([...$cronJobsAwaitingRefresh.get()]).toEqual(['work\u0000brief'])

    getCronJobs.mockResolvedValue([{ ...work, enabled: false, state: 'paused' }, home])
    await refreshCronJobs('all')
    expect($cronJobsAwaitingRefresh.get().size).toBe(0)
  })

  it('never changes the same-named row of the gateway switched to during the request', async () => {
    const onA = brief('work')
    showList('gateway-a', 'all', [onA])
    const pause = deferred<typeof paused>()

    const result = mutateAndRefreshCronJobs('all', () => pause.promise, undefined, pauseResumeAcknowledgement(onA))

    const onB = brief('work')
    showList('gateway-b', 'all', [onB])
    pause.resolve(paused)

    await expect(result).resolves.toMatchObject({ stale: true })
    expect($cronJobs.get()).toEqual([onB])
    expect($cronJobsAwaitingRefresh.get().size).toBe(0)
  })

  it('does not undo a newer list that already moved the row', async () => {
    const acted = brief('work')
    showList(null, 'all', [acted])
    const moved = { ...acted, last_run_at: '2026-12-14T10:00:00Z' }
    const pause = deferred<typeof paused>()

    const result = mutateAndRefreshCronJobs('all', () => pause.promise, undefined, pauseResumeAcknowledgement(acted))

    showList(null, 'all', [moved])
    pause.resolve(paused)
    await result

    expect($cronJobs.get()).toEqual([moved])
  })

  it('does not hide a newer resume whose list reads the same as the row acted on', async () => {
    // Pause in flight; meanwhile the routine is resumed elsewhere and a refresh lands that
    // reads exactly like the row the user paused. The pause's own re-read then fails.
    const acted = brief('work')
    showList(null, 'all', [acted])
    const pause = deferred<typeof paused>()

    const result = mutateAndRefreshCronJobs('all', () => pause.promise, undefined, pauseResumeAcknowledgement(acted))

    showList(null, 'all', [{ ...acted }])
    pause.resolve(paused)
    await result

    expect($cronJobs.get()).toEqual([acted])
    expect($cronJobsAwaitingRefresh.get().size).toBe(0)
  })

  it('keeps the confirmed pause when a newer read supersedes its re-read and both fail', async () => {
    const acted = brief('work')
    showList(null, 'all', [acted])
    const ownRead = deferred<CronJob[]>()
    const newerRead = deferred<CronJob[]>()
    getCronJobs.mockReturnValueOnce(ownRead.promise).mockReturnValueOnce(newerRead.promise)

    const result = mutateAndRefreshCronJobs('all', async () => paused, undefined, pauseResumeAcknowledgement(acted))
    await vi.waitFor(() => expect(getCronJobs).toHaveBeenCalledTimes(1))

    const poll = refreshCronJobs('all')
    ownRead.reject(new Error('offline'))
    await result
    newerRead.reject(new Error('offline'))
    await poll

    expect($cronJobs.get()).toEqual([{ ...acted, enabled: false, next_run_at: null, state: 'paused' }])
    expect([...$cronJobsAwaitingRefresh.get()]).toEqual(['work\u0000brief'])
  })
})
