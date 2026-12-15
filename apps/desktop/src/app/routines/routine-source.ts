import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { CronJob, CronOwnerScope } from '@/hermes'
import { useI18n } from '@/i18n'
import {
  $cronJobs,
  $cronJobsLoadFailure,
  $cronJobsSnapshotScope,
  invalidateCronJobsRequests
} from '@/store/cron'
import { activeGatewayConnectionId } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { $sessionListProfileScope, sidebarProfileForScope } from '@/store/profile'

import { type CronAcknowledgement, mutateAndRefreshCronJobs, refreshCronJobs } from '../cron/cron-actions'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'

import { $heldRoutine } from './routine-held-delete'

/**
 * Where the Routines page reads its routines and sends its changes: every agent's routines on this
 * window's machine, from the shared `$cronJobs` snapshot (the sidebar sync already keeps it at every
 * profile in the redesign). A routine whose delete is being held (routine-held-delete.ts) is not listed.
 */
export interface RoutineSource {
  jobs: readonly CronJob[]
  /** Nothing to show yet: the first read has not answered. */
  loading: boolean
  error: unknown
  /** The machine the routines live on (null = the window's own). */
  connectionId: null | string
  /** Owner scope for a call about `job` (its agent, on this source's machine). */
  scopeFor: (job: CronJob) => CronOwnerScope
  /** Owner scope for creating a routine in `profile`. */
  createScope: (profile: string) => CronOwnerScope
  refresh: () => Promise<void>
  /** Run a change, then re-read. Check isCurrent after an await before dispatching a write.
   * A stale scope or replaced owner suppresses the result, errors and follow-up refresh.
   * With an acknowledgement, a failed re-read still shows the confirmed change on its row. */
  mutate: <T>(
    change: (isCurrent: () => boolean) => Promise<T>,
    ownsAction?: () => boolean,
    acknowledgement?: CronAcknowledgement<T>
  ) => Promise<null | T>
}

/** The machine a routine lives on: `null`/empty means this window's own, which the ambient route names
 *  (the primary when it is in front, a foregrounded secondary otherwise). The hold and the list resolve
 *  it the same way, so a routine held on this machine is hidden here, never on another one. */
export function normalizeRoutineConnectionId(connectionId: null | string | undefined): null | string {
  return connectionId?.trim() || activeGatewayConnectionId()
}

/** A source without the routine whose delete is being held there. */
export function useHeldOut(source: RoutineSource): RoutineSource {
  const held = useStore($heldRoutine)
  const { connectionId, jobs: all } = source

  const jobs = useMemo(
    () =>
      held && normalizeRoutineConnectionId(held.scope.connectionId) === normalizeRoutineConnectionId(connectionId)
        ? all.filter(job => !(job.id === held.id && (job.profile ?? '') === held.scope.profile))
        : all,
    [all, connectionId, held]
  )

  return jobs === all ? source : { ...source, jobs }
}

/** The Routines page's routines: every agent's on this window's machine. */
export function useRailRoutineSource(): RoutineSource {
  return useHeldOut(useWindowRoutineSource())
}

/** Every agent's routines on this window's machine. */
function useWindowRoutineSource(): RoutineSource {
  const { t } = useI18n()
  const jobs = useStore($cronJobs)
  const snapshotScope = useStore($cronJobsSnapshotScope)
  const failure = useStore($cronJobsLoadFailure)
  const apiScope = useStore($apiRequestScope)
  const listProfile = sidebarProfileForScope(useStore($sessionListProfileScope))
  const requestScope = `${apiScope.connectionId ?? ''}\u0000${listProfile}`
  const hasSnapshot = snapshotScope === requestScope
  const storeFailed = failure?.scope === requestScope

  const refresh = useCallback(async () => {
    const { refreshError, stale } = await refreshCronJobs(listProfile)

    if (stale) {
      return
    }

    if (refreshError) {
      notifyError(refreshError, t.cron.failedLoad)
    }
  }, [listProfile, t])

  useRefreshHotkey(refresh)

  useEffect(() => {
    void refresh()

    // Fence the previous scope's request, and every pending completion on unmount (as CronView does).
    return () => invalidateCronJobsRequests()
  }, [refresh])

  const mutate = useCallback(
    async <T,>(
      change: (isCurrent: () => boolean) => Promise<T>,
      ownsAction?: () => boolean,
      acknowledgement?: CronAcknowledgement<T>
    ): Promise<null | T> => {
      const { refreshError, stale, value } = await mutateAndRefreshCronJobs(listProfile, change, ownsAction, acknowledgement)

      if (refreshError) {
        notifyError(refreshError, t.cron.failedLoad)
      }

      return stale ? null : value
    },
    [listProfile, t]
  )

  return {
    connectionId: null,
    createScope: profile => ({ profile }),
    error: storeFailed ? (failure.error ?? new Error(t.cron.failedLoad)) : null,
    jobs,
    loading: !hasSnapshot && !storeFailed && jobs.length === 0,
    mutate,
    refresh,
    scopeFor: job => ({ profile: job.profile ?? null })
  }
}
