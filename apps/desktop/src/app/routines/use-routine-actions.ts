import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { cancelCronJobRun, type CronJob, pauseCronJob, resumeCronJob, triggerCronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { $cronJobs } from '@/store/cron'
import { notify, notifyError } from '@/store/notifications'

import { truncateText } from '../cron/job-state'
import {
  $manualRuns,
  answerManualRun,
  beginManualRun,
  manualRunKey,
  settleManualRun,
  settleManualRunIfSeen
} from '../cron/manual-run'
import { jobRunInFlight } from '../cron/run-control'
import { useCronTriggerController } from '../cron/use-cron-trigger-controller'

import { routinePaused, routineTitle } from './routine-model'
import { normalizeRoutineConnectionId, type RoutineSource } from './routine-source'
import { routineKey } from './routines-store'

// A cancel lands at the run's next cancel check; poll this fast while a run is live so its row and
// buttons settle without a manual refresh (the classic page's cadence).
const LIVE_RUN_POLL_MS = 1500

export interface RoutineActions {
  /** Run now, and Retry on a failed routine: one action, the backend's synchronous trigger. */
  runNow: (job: CronJob) => Promise<void>
  pauseResume: (job: CronJob) => Promise<void>
  stop: (job: CronJob) => Promise<void>
  /** A run is in flight (ledger) or this window's Run now is still waiting on it. */
  isLive: (job: CronJob) => boolean
  isBusy: (job: CronJob) => boolean
  isStopping: (job: CronJob) => boolean
}

/** Keys of the routines an action is in flight for, as one immutable set per change. */
function useKeySet() {
  const [keys, setKeys] = useState<ReadonlySet<string>>(() => new Set())

  const toggle = (key: string, on: boolean) =>
    setKeys(current => {
      if (current.has(key) === on) {
        return current
      }

      const next = new Set(current)

      if (on) {
        next.add(key)
      } else {
        next.delete(key)
      }

      return next
    })

  return [keys, toggle] as const
}

const title = (job: CronJob) => truncateText(routineTitle(job), 60)

/** The key of a Run-now click on `job` from `source`: its machine, agent and routine. */
export function routineManualRunKey(source: Pick<RoutineSource, 'scopeFor'>, job: CronJob): string {
  const scope = source.scopeFor(job)

  return manualRunKey(
    { connectionId: normalizeRoutineConnectionId(scope.connectionId), profile: scope.profile ?? job.profile },
    job.id
  )
}

export function useRoutineActions(source: RoutineSource): RoutineActions {
  const { t } = useI18n()
  const c = t.cron
  // One guard per mounted surface: a second click on a routine already starting is ignored.
  const { triggerControllerRef, triggeringJobKeys: triggering } = useCronTriggerController()
  const [busy, setBusy] = useKeySet()
  const [stopping, setStopping] = useKeySet()
  const { mutate, refresh, scopeFor } = source
  const manualRuns = useStore($manualRuns)
  const manualKey = (job: CronJob) => routineManualRunKey(source, job)

  async function runNow(job: CronJob) {
    const controller = triggerControllerRef.current

    if (!controller) {
      return
    }

    const key = manualKey(job)
    const requestedAt = Date.now()

    try {
      const run = await controller.run(
        routineKey(job),
        () => {
          beginManualRun(key, requestedAt)

          // The answer is recorded even when this surface has closed or its scope moved on: the click
          // stays pending (per machine + agent) until its own run shows up in the history.
          return mutate(async () => {
            const response = await triggerCronJob(job.id, scopeFor(job))
            answerManualRun(key, requestedAt, response)

            return response
          })
        },
        () => notify({ kind: 'info', title: c.triggerNow, message: title(job) })
      )

      // A finished one-shot can remove itself: with no routine left there is no history to wait on.
      if (!$cronJobs.get().some(candidate => routineManualRunKey(source, candidate) === key)) {
        settleManualRun(key, requestedAt)
      }

      // A surface that closed meanwhile says nothing more about it.
      if (triggerControllerRef.current === controller && run.started && run.value) {
        notify({ kind: 'success', title: c.triggered, message: title(job) })
      }
    } catch (err) {
      settleManualRun(key, requestedAt)

      if (triggerControllerRef.current === controller) {
        notifyError(err, c.failedTrigger)
      }
    }
  }

  async function pauseResume(job: CronJob) {
    const paused = routinePaused(job)
    const key = routineKey(job)

    setBusy(key, true)

    try {
      const scope = scopeFor(job)
      const done = await mutate(() => (paused ? resumeCronJob(job.id, scope) : pauseCronJob(job.id, scope)))

      if (done) {
        notify({ kind: 'success', title: paused ? c.resumed : c.paused, message: title(job) })
      }
    } catch (err) {
      notifyError(err, c.failedUpdate)
    } finally {
      setBusy(key, false)
    }
  }

  async function stop(job: CronJob) {
    const key = routineKey(job)

    setStopping(key, true)

    try {
      const result = await mutate(() => cancelCronJobRun(job.id, scopeFor(job)))

      if (result) {
        notify(
          result.cancelled
            ? { kind: 'success', title: c.control.stopped, message: title(job) }
            : { kind: 'info', title: c.control.nothingToStop, message: title(job) }
        )
      }
    } catch (err) {
      notifyError(err, c.control.failedStop)
    } finally {
      setStopping(key, false)
    }
  }

  // A click is pending until the run its trigger named is in the job's ledger or history; a run the
  // scheduler fired (moments before or after the click) never settles it.
  const manualPending = (job: CronJob) => manualRuns.has(manualKey(job))
  const isLive = (job: CronJob) => jobRunInFlight(job) || triggering.has(routineKey(job)) || manualPending(job)
  const anyLive = source.jobs.some(isLive) || stopping.size > 0

  useEffect(() => {
    for (const job of source.jobs) {
      settleManualRunIfSeen(routineManualRunKey(source, job), [job.latest_execution?.id, job.live_execution?.id])
    }
  }, [manualRuns, source])

  // While anything runs here, re-read until it settles; the backend's own events refresh the rest.
  useEffect(() => {
    if (!anyLive) {
      return
    }

    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refresh()
      }
    }, LIVE_RUN_POLL_MS)

    return () => window.clearInterval(timer)
  }, [anyLive, refresh])

  return {
    isBusy: job => busy.has(routineKey(job)) || triggering.has(routineKey(job)) || manualPending(job),
    isLive,
    isStopping: job => stopping.has(routineKey(job)),
    pauseResume,
    runNow,
    stop
  }
}
