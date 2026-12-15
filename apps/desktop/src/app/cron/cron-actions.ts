import { type CronJob, getApiRequestConnection, getCronJobs, triggerCronJob } from '@/hermes'
import { $desktopBoot } from '@/store/boot'
import {
  type AcknowledgedCronFields,
  applyAcknowledgedCronJob,
  beginCronJobsAction,
  beginCronJobsRequest,
  commitCronJobsRequest,
  type CronJobsRequest,
  failCronJobsRequest,
  getCronJobsListRevision,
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

/** A pause/resume answer: the row's own new enabled state, from the backend. */
export function pauseResumeAcknowledgement(job: CronJob): CronAcknowledgement<CronJob> {
  return {
    fields: answer => ({
      enabled: answer.enabled,
      next_run_at: answer.next_run_at ?? null,
      state: answer.state ?? null
    }),
    job
  }
}

/** The row a change was made to, as the list showed it, and what the backend's answer confirms. */
export interface CronAcknowledgement<T> {
  job: CronJob
  fields: (value: T) => Partial<AcknowledgedCronFields>
}

export async function mutateAndRefreshCronJobs<T>(
  profile: string,
  mutate: (isCurrent: () => boolean) => Promise<T>,
  ownsAction: () => boolean = () => true,
  acknowledgement?: CronAcknowledgement<T>
): Promise<CronMutationRefreshResult<T>> {
  const scopeToken = beginCronJobsAction(cronRequestScope(profile))
  // Newer list data landing after this point outranks this action's answer (a resume made elsewhere).
  const revision = getCronJobsListRevision()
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

  // The change happened even when the list could not be re-read: show what the backend confirmed
  // on that row (only if this list and row are still the ones acted on and nothing newer landed).
  // A newer read that superseded ours counts the same way: if it fails too, nothing else would
  // ever show the confirmed change; if it lands, it advances the revision (or replaces the row).
  if (acknowledgement && (refreshed.stale || refreshed.refreshError)) {
    applyAcknowledgedCronJob(scopeToken, acknowledgement.job, acknowledgement.fields(value), revision)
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
 */
export async function triggerAndRefreshCronJobs(
  jobId: string,
  profile: 'all' | string
): Promise<CronTriggerRefreshResult> {
  const { value: _value, ...result } = await mutateAndRefreshCronJobs(profile, () => triggerCronJob(jobId))

  return result
}
