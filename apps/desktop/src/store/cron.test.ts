import { GatewayReauthRequiredError } from '@hermes/shared'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $cronJobs,
  $cronJobsFailedScope,
  $cronJobsLoadFailure,
  $cronJobsSnapshotScope,
  beginCronJobsRequest,
  commitCronJobsRequest,
  failCronJobsRequest,
  isCronAuthError,
  setCronJobs,
  updateCronJobs
} from './cron'

const oldJob = { id: 'old' } as never
const newJob = { id: 'new' } as never

describe('cron jobs request fencing', () => {
  beforeEach(() => {
    setCronJobs([])
  })

  it('rejects an older refresh after a newer refresh commits', () => {
    const older = beginCronJobsRequest('all')
    const newer = beginCronJobsRequest('all')

    expect(commitCronJobsRequest(newer, [newJob])).toBe(true)
    expect(commitCronJobsRequest(older, [oldJob])).toBe(false)
    expect($cronJobs.get()).toEqual([newJob])
  })

  it('rejects a refresh from the previous profile scope', () => {
    const work = beginCronJobsRequest('work')

    beginCronJobsRequest('personal')

    expect(commitCronJobsRequest(work, [oldJob])).toBe(false)
    expect($cronJobs.get()).toEqual([])
  })

  it('rejects an in-flight poll after a local mutation', () => {
    const poll = beginCronJobsRequest('all')

    updateCronJobs(() => [newJob])

    expect(commitCronJobsRequest(poll, [oldJob])).toBe(false)
    expect($cronJobs.get()).toEqual([newJob])
  })
})

describe('cron jobs first-load outcome', () => {
  beforeEach(() => {
    setCronJobs([])
  })

  it('ignores a superseded failure and records the newest one', () => {
    const older = beginCronJobsRequest('work')
    const newer = beginCronJobsRequest('work')

    expect(failCronJobsRequest(older)).toBe(false)
    expect($cronJobsFailedScope.get()).toBe('')

    expect(failCronJobsRequest(newer)).toBe(true)
    expect($cronJobsFailedScope.get()).toBe('work')
  })

  it('clears a recorded failure when a new request starts or the cache is reset', () => {
    failCronJobsRequest(beginCronJobsRequest('work'))
    beginCronJobsRequest('work')

    expect($cronJobsFailedScope.get()).toBe('')

    failCronJobsRequest(beginCronJobsRequest('work'))
    setCronJobs([])

    expect($cronJobsFailedScope.get()).toBe('')
    expect($cronJobsLoadFailure.get()).toBeNull()
    expect($cronJobsSnapshotScope.get()).toBe('')
  })

  it("keeps a scope's known failure while a later request for it is in flight, until a list lands", () => {
    const unauthorized = new Error('401: Unauthorized')

    failCronJobsRequest(beginCronJobsRequest('work'), unauthorized)
    const poll = beginCronJobsRequest('work')

    expect($cronJobsLoadFailure.get()).toEqual({ error: unauthorized, scope: 'work' })

    commitCronJobsRequest(poll, [])
    expect($cronJobsLoadFailure.get()).toBeNull()

    failCronJobsRequest(beginCronJobsRequest('work'), unauthorized)
    beginCronJobsRequest('home')
    expect($cronJobsLoadFailure.get()).toBeNull()
  })

  it('tracks the failing error and classifies 401/403 auth rejections without matching ports or 5xx', () => {
    const unauthorized = new Error('401: {"detail":"Unauthorized"}')

    failCronJobsRequest(beginCronJobsRequest('\u0000all'), unauthorized)
    expect($cronJobsLoadFailure.get()).toEqual({ error: unauthorized, scope: '\u0000all' })

    commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [])
    expect($cronJobsLoadFailure.get()).toBeNull()

    expect(isCronAuthError(unauthorized)).toBe(true)
    expect(
      isCronAuthError(new Error('Error invoking remote method \'hermes:api\': Error: 401: {"detail":"Unauthorized"}'))
    ).toBe(true)
    expect(isCronAuthError(new Error('HTTP 401 {"reason":"no_cookie","login_url":"/login"}'))).toBe(true)
    expect(isCronAuthError(new GatewayReauthRequiredError('expired'))).toBe(true)
    expect(isCronAuthError({ statusCode: 403 })).toBe(true)
    expect(isCronAuthError(new Error('ECONNREFUSED 127.0.0.1:40115'))).toBe(false)
    expect(isCronAuthError(new Error('500: Internal Server Error'))).toBe(false)
  })
})

describe('cron jobs no-op polls', () => {
  const job = {
    enabled: true,
    id: 'daily-digest',
    name: 'Daily digest',
    next_run_at: '2026-12-22T09:00:00Z',
    schedule: { expr: '0 9 * * *', kind: 'cron' }
  }

  beforeEach(() => {
    setCronJobs([])
  })

  it('keeps the list identity and stays silent when a poll answers the same jobs', () => {
    commitCronJobsRequest(beginCronJobsRequest('all'), [job])
    const published = $cronJobs.get()
    const listener = vi.fn()
    const stop = $cronJobs.listen(listener)

    try {
      // A fresh object graph with the same fields, as a JSON poll answer.
      commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, schedule: { ...job.schedule } }])
    } finally {
      stop()
    }

    expect(listener).not.toHaveBeenCalled()
    expect($cronJobs.get()).toBe(published)
  })

  it('still publishes a job whose field changed', () => {
    commitCronJobsRequest(beginCronJobsRequest('all'), [job])
    const listener = vi.fn()
    const stop = $cronJobs.listen(listener)

    try {
      commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, enabled: false }])
    } finally {
      stop()
    }

    expect(listener).toHaveBeenCalledTimes(1)
    expect($cronJobs.get()[0]).toMatchObject({ enabled: false, id: 'daily-digest' })
  })

  it('publishes when an undefined key is replaced by a different key with the same key count', () => {
    commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, profile: undefined }])
    const listener = vi.fn()
    const stop = $cronJobs.listen(listener)

    try {
      commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, last_error: 'failed' }])
    } finally {
      stop()
    }

    expect(listener).toHaveBeenCalledTimes(1)
    expect($cronJobs.get()[0]).toMatchObject({ id: 'daily-digest', last_error: 'failed' })
  })

  it('publishes when a nested array field changes', () => {
    commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, skills: ['search'] }])
    const listener = vi.fn()
    const stop = $cronJobs.listen(listener)

    try {
      commitCronJobsRequest(beginCronJobsRequest('all'), [{ ...job, skills: ['search', 'fetch'] }])
    } finally {
      stop()
    }

    expect(listener).toHaveBeenCalledTimes(1)
    expect($cronJobs.get()[0]?.skills).toEqual(['search', 'fetch'])
  })
})
