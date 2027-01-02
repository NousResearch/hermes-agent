import { type CronJob, getApiRequestConnection, getCronJobs, triggerCronJob } from '@/hermes'
import { $desktopBoot } from '@/store/boot'
import {
  beginCronJobsAction,
  beginCronJobsRequest,
  commitCronJobsRequest,
  type CronJobsRequest,
  failCronJobsRequest,
  isCronJobsScopeCurrent
} from '@/store/cron'
import { activeGateway } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'

export interface CronTriggerRefreshResult {
  jobs: CronJob[] | null
  refreshError: unknown | null
  stale: boolean
}

export interface CronMutationRefreshResult<T> extends CronTriggerRefreshResult {
  value: T | null
}

export function cronRequestScope(profile: string): string {
  return `${getApiRequestConnection() ?? ''}\u0000${profile}`
}

async function refreshForGeneration(profile: string, request: CronJobsRequest): Promise<CronTriggerRefreshResult> {
  try {
    const jobs = await getCronJobs(profile)

    if (!commitCronJobsRequest(request, jobs)) {
      return { jobs: null, refreshError: null, stale: true }
    }

    return { jobs, refreshError: null, stale: false }
  } catch (refreshError) {
    if (!failCronJobsRequest(request, refreshError)) {
      return { jobs: null, refreshError: null, stale: true }
    }

    return { jobs: null, refreshError, stale: false }
  }
}

export function refreshCronJobs(profile: string): Promise<CronTriggerRefreshResult> {
  return refreshForGeneration(profile, beginCronJobsRequest(cronRequestScope(profile)))
}

/** Re-establish the active connection's credentials/session after a 401/403 cron failure.
 *  Returns true only once the active connection is ready to retry `/api/cron/jobs`. */
export async function recoverCronAuth(): Promise<boolean> {
  await reconnectGateway({ forceRevalidate: true })

  const gateway = activeGateway()

  if (gateway && gateway.connectionState !== 'open') {
    return false
  }

  return !$desktopBoot.get().error
}

export async function mutateAndRefreshCronJobs<T>(
  profile: string,
  mutate: (isCurrent: () => boolean) => Promise<T>,
  ownsAction: () => boolean = () => true
): Promise<CronMutationRefreshResult<T>> {
  const scopeToken = beginCronJobsAction(cronRequestScope(profile))
  // Multi-step writes must check the same generation before dispatch, not just after completion.
  const isCurrent = () => isCronJobsScopeCurrent(scopeToken) && ownsAction()
  let value: T

  try {
    value = await mutate(isCurrent)
  } catch (mutationError) {
    if (!isCurrent()) {
      return { jobs: null, refreshError: null, stale: true, value: null }
    }

    throw mutationError
  }

  if (!isCurrent()) {
    return { jobs: null, refreshError: null, stale: true, value: null }
  }

  const refreshed = await refreshCronJobs(profile)

  if (!isCurrent()) {
    return { jobs: null, refreshError: null, stale: true, value: null }
  }

  // A newer request in the same scope may supersede this refresh after the
  // mutation itself has already succeeded. Preserve the mutation result so
  // callers can settle dialogs/toasts without publishing the older snapshot.
  if (refreshed.stale) {
    return { jobs: null, refreshError: null, stale: false, value }
  }

  return { ...refreshed, value }
}

/**
 * Trigger a job synchronously, then replace the local view from the backend.
 * A completed one-shot may have been deleted, so the trigger response alone is
 * not an authoritative list update. Refresh failure is reported separately:
 * the trigger already succeeded and must not be shown as failed.
 *
 * `ownerProfile` is the job's owning profile: the gateway requires it as
 * `?profile=` on `/api/cron/jobs/...` calls and refuses to guess, so a trigger
 * in the cross-profile ('all') view must still name the owner. When unset, the
 * view's profile names it, unless that is the 'all' aggregate.
 */
export async function triggerAndRefreshCronJobs(
  jobId: string,
  profile: 'all' | string,
  ownerProfile?: string
): Promise<CronTriggerRefreshResult> {
  const owner = ownerProfile?.trim()
  const scope = owner ? { listed: true as const, profile: owner } : profile !== 'all' ? { profile } : undefined
  const { value: _value, ...result } = await mutateAndRefreshCronJobs(profile, () => triggerCronJob(jobId, scope))

  return result
}
