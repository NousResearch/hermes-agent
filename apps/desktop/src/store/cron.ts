import { isGatewayReauthRequired } from '@hermes/shared'
import { atom } from 'nanostores'

import type { CronJob } from '@/types/cron'

// Cron *jobs* (not run sessions) power the sidebar "Cron jobs" section. Listing
// the job — schedule, state, live next-run countdown — makes the job the
// first-class entity; its runs (sessions) resolve under it in the cron detail.
export const $cronJobs = atom<CronJob[]>([])

export interface CronJobsRequest {
  generation: number
  scope: string
}

export interface CronJobsScopeToken {
  generation: number
  scope: string
}

let cronJobsRequestGeneration = 0
let cronJobsRequestScope = ''
let cronJobsScopeGeneration = 0
// The backend scope (connection + profile) the published list was fetched from; '' once a
// connection switch wiped it. A cleared cache is not evidence about any backend's jobs.
// An atom, so a view waiting on its first list settles whichever surface's request publishes it.
export const $cronJobsSnapshotScope = atom('')
// The scope whose newest list request failed. Kept beside the snapshot because any surface's
// request may be the one that fails for the scope a view waits on; a new request clears it.
export const $cronJobsFailedScope = atom('')
// The newest failed list answer for a scope, kept while a later request for that scope is still
// in flight (a background poll must not flash "no routines" over a known 401); only a published
// list, a cache reset or a different scope clears it.
export const $cronJobsLoadFailure = atom<null | { error: unknown; scope: string }>(null)

// Which agents a list answered for without their jobs, kept beside the array it came as.
const unreadByList = new WeakMap<readonly CronJob[], string[]>()

export function noteUnreadAgents(jobs: readonly CronJob[], agents: string[]): void {
  unreadByList.set(jobs, agents)
}

/** The agents whose jobs the backend could not read for this list. */
export const unreadAgentsOf = (jobs: readonly CronJob[]): string[] => unreadByList.get(jobs) ?? []

/** Agents the published list left out because their own read failed. */
export const $cronJobsUnread = atom<string[]>([])

const CRON_AUTH_ERROR_RE =
  /(?:^|\b(?:HTTP|status|Error:)\s*)(401|403)(?::|\s|$)|\bUnauthorized\b|\bsession_expired\b|\bno_cookie\b|\binvalid_or_expired_session\b/i

/** True when a `/api/cron/jobs` failure indicates an expired or rejected session (401/403). */
export function isCronAuthError(error: unknown): boolean {
  if (!error) {
    return false
  }

  if (isGatewayReauthRequired(error)) {
    return true
  }

  if (typeof error === 'object') {
    const record = error as {
      isReauthRequired?: unknown
      needsOauthLogin?: unknown
      status?: unknown
      statusCode?: unknown
    }

    if (
      record.needsOauthLogin === true ||
      record.isReauthRequired === true ||
      record.status === 401 ||
      record.status === 403 ||
      record.statusCode === 401 ||
      record.statusCode === 403
    ) {
      return true
    }
  }

  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return CRON_AUTH_ERROR_RE.test(message)
}

export function getCronJobsSnapshotScope(): string {
  return $cronJobsSnapshotScope.get()
}

function activateCronJobsScope(scope: string): void {
  if (scope === cronJobsRequestScope) {
    return
  }

  cronJobsRequestScope = scope
  cronJobsRequestGeneration += 1
  cronJobsScopeGeneration += 1
}

export function beginCronJobsRequest(scope: string): CronJobsRequest {
  activateCronJobsScope(scope)
  cronJobsRequestGeneration += 1
  $cronJobsFailedScope.set('')

  if ($cronJobsLoadFailure.get()?.scope !== scope) {
    $cronJobsLoadFailure.set(null)
  }

  return { generation: cronJobsRequestGeneration, scope }
}

export function beginCronJobsAction(scope: string): CronJobsScopeToken {
  activateCronJobsScope(scope)

  return { generation: cronJobsScopeGeneration, scope }
}

export function isCronJobsScopeCurrent(token: CronJobsScopeToken): boolean {
  return token.scope === cronJobsRequestScope && token.generation === cronJobsScopeGeneration
}

export function isCronJobsRequestCurrent(request: CronJobsRequest): boolean {
  return request.scope === cronJobsRequestScope && request.generation === cronJobsRequestGeneration
}

export function invalidateCronJobsRequests(): void {
  cronJobsRequestGeneration += 1
  cronJobsScopeGeneration += 1
}

function sameCronValue(prev: unknown, next: unknown): boolean {
  if (prev === next) {
    return true
  }

  if (typeof prev !== 'object' || typeof next !== 'object' || prev === null || next === null) {
    return false
  }

  if (Array.isArray(prev)) {
    if (!Array.isArray(next) || prev.length !== next.length) {
      return false
    }

    for (let i = 0; i < prev.length; i += 1) {
      if (!sameCronValue(prev[i], next[i])) {
        return false
      }
    }

    return true
  }

  if (Array.isArray(next)) {
    return false
  }

  const prevKeys = Object.keys(prev)
  const nextKeys = Object.keys(next)

  return (
    prevKeys.length === nextKeys.length &&
    prevKeys.every(
      key =>
        Object.hasOwn(next, key) &&
        sameCronValue((prev as Record<string, unknown>)[key], (next as Record<string, unknown>)[key])
    )
  )
}

export function commitCronJobsRequest(request: CronJobsRequest, jobs: CronJob[]): boolean {
  if (!isCronJobsRequestCurrent(request)) {
    return false
  }

  // Consume the token so neither a duplicate completion nor any older request
  // can publish after this authoritative snapshot.
  cronJobsRequestGeneration += 1
  $cronJobsFailedScope.set('')
  $cronJobsLoadFailure.set(null)
  $cronJobsSnapshotScope.set(request.scope)

  const unread = unreadAgentsOf(jobs)

  if (!sameCronValue($cronJobsUnread.get(), unread)) {
    $cronJobsUnread.set(unread)
  }

  // An idle poll that answers the same jobs must not notify $cronJobs: the
  // sidebar, splash triggers and routines view subscribe to it, and publishing a
  // fresh array for identical rows re-rendered all of them every poll.
  const previous = $cronJobs.get()
  const unchanged =
    previous === jobs || (previous.length === jobs.length && previous.every((job, i) => sameCronValue(job, jobs[i])))

  if (!unchanged) {
    $cronJobs.set(jobs)
  }

  return true
}

/** Records a failed list request; false when a newer request supersedes it. */
export function failCronJobsRequest(request: CronJobsRequest, error: unknown = null): boolean {
  if (!isCronJobsRequestCurrent(request)) {
    return false
  }

  $cronJobsFailedScope.set(request.scope)
  $cronJobsLoadFailure.set({ error, scope: request.scope })

  return true
}

export const setCronJobs = (jobs: CronJob[]) => {
  cronJobsRequestGeneration += 1
  $cronJobsFailedScope.set('')
  $cronJobsLoadFailure.set(null)
  $cronJobsSnapshotScope.set('')
  $cronJobsUnread.set([])
  $cronJobs.set(jobs)
}

// In-place edit so the cron overlay's mutations (create/edit/delete/pause/…)
// land in the same atom the sidebar renders — no stale list until the next poll.
export const updateCronJobs = (fn: (jobs: CronJob[]) => CronJob[]) => {
  cronJobsRequestGeneration += 1
  $cronJobs.set(fn($cronJobs.get()))
}

// One-shot focus target: clicking "Manage" on a job sets this, then opens the
// cron overlay, which reads it once to select + scroll to that job. Cleared
// after consumption so re-opening cron normally doesn't re-focus a stale job.
export const $cronFocusJobId = atom<null | string>(null)
export const setCronFocusJobId = (id: null | string) => $cronFocusJobId.set(id)

// Shell-owned one-shot intent for stores without router context. Do not set a
// focus id here: the cron overlay's first fetch may not have loaded that row.
export const $cronReviewRequest = atom(0)
export const requestCronReview = () => $cronReviewRequest.set($cronReviewRequest.get() + 1)
