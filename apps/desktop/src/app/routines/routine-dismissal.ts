import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import type { CronJob } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $cronJobs, $cronJobsSnapshotScope } from '@/store/cron'
import { $dismissedRoutineRuns, type DismissedRoutineRun, dismissedRunKey } from '@/store/dismissed-routine-runs'
import { machineOrderKey } from '@/store/portal-agent-order'

// Dismissing a routine's failure hides that one run's alert in this app. Nothing is sent to the
// backend: the routine, its schedule and its run history stay as they are, and the next failed run is
// a different run, so it shows again.

interface RoutineOwner {
  connectionId: null | string
  /** The agent the list was read for; null when it spans agents and each job names its own. */
  profile: null | string
}

const keyFor = (job: CronJob, owner: RoutineOwner) =>
  dismissedRunKey(
    agentSidebarKey({ connectionId: owner.connectionId, profile: owner.profile ?? job.profile ?? '' }),
    job.id
  )

function isDismissed(job: CronJob, run: DismissedRoutineRun | undefined): boolean {
  // Every finished run stamps `last_run_at`, so a moved stamp is a newer run.
  if (!run || run.at !== (job.last_run_at ?? '')) {
    return false
  }

  const execution = job.latest_execution

  if (execution?.id === run.id) {
    return true
  }

  // No ledger row, or a newer one that did not run (a missed slot): the job still reports the dismissed
  // run. A newer failed row (a refused start) is its own failure.
  return Boolean(run.at) && execution?.status !== 'failed' && execution?.delivery_outcome !== 'failed'
}

/** `jobs` with `failure_dismissed` set on each whose newest run was dismissed. */
export function markDismissedFailures(
  jobs: CronJob[],
  dismissed: Record<string, DismissedRoutineRun>,
  owner: RoutineOwner
): CronJob[] {
  const marked = jobs.map(job =>
    isDismissed(job, dismissed[keyFor(job, owner)]) ? { ...job, failure_dismissed: true } : job
  )

  return marked.some((job, index) => job !== jobs[index]) ? marked : jobs
}

/** The machine and agents the shared snapshot was read for (`<connection>\0<profile|all>`). */
function snapshotOwner(snapshotScope: string, ambientConnection: null | string): RoutineOwner {
  const [connectionId, listed] = snapshotScope.split('\u0000')

  return { connectionId: connectionId || ambientConnection, profile: listed && listed !== 'all' ? listed : null }
}

/** The shared routines snapshot with dismissed failures marked: what every attention surface reads. */
export const $routineJobs = computed(
  [$cronJobs, $cronJobsSnapshotScope, $apiRequestScope, $dismissedRoutineRuns],
  (jobs, snapshotScope, ambient, dismissed) =>
    markDismissedFailures(jobs, dismissed, snapshotOwner(snapshotScope, ambient.connectionId))
)

/** One agent's own list (read outside the snapshot) with its dismissed failures marked. */
export function useMarkedRoutines(
  jobs: CronJob[] | undefined,
  owner: { connectionId?: null | string; profile: string }
): CronJob[] | undefined {
  const dismissed = useStore($dismissedRoutineRuns)
  const ambient = useStore($apiRequestScope)

  return (
    jobs &&
    markDismissedFailures(jobs, dismissed, {
      connectionId: owner.connectionId || ambient.connectionId,
      profile: owner.profile
    })
  )
}

/** Dismiss the newest run's failure of a routine, on whichever machine it lives. */
export function dismissRoutineFailure(job: CronJob): void {
  const own = snapshotOwner($cronJobsSnapshotScope.get(), $apiRequestScope.get().connectionId)
  // Another machine's list always spans its agents.
  const elsewhere = job.connection_id && machineOrderKey(job.connection_id) !== machineOrderKey(own.connectionId)
  const owner = elsewhere ? { connectionId: job.connection_id!, profile: null } : own

  $dismissedRoutineRuns.set({
    ...$dismissedRoutineRuns.get(),
    [keyFor(job, owner)]: { at: job.last_run_at ?? '', id: job.latest_execution?.id ?? '' }
  })
}
