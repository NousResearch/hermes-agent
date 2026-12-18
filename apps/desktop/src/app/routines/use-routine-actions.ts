import { useEffect, useState } from 'react'

import {
  cancelCronJobRun,
  type CronJob,
  type CronRunPreview,
  getCronRunPreview,
  pauseCronJob,
  resumeCronJob,
  runCronJobTestCopy,
  triggerCronJob
} from '@/hermes'
import { useI18n } from '@/i18n'
import { notify, notifyError } from '@/store/notifications'

import { truncateText } from '../cron/job-state'
import { jobRunInFlight } from '../cron/run-control'
import { useCronTriggerController } from '../cron/use-cron-trigger-controller'

import { routinePaused, routineTitle } from './routine-model'
import type { RoutineSource } from './routine-source'
import { routineKey } from './routines-store'
import { needsRunReview, rememberReviewed, reviewedDigest, reviewKey } from './run-review'

// A cancel lands at the run's next cancel check; poll this fast while a run is live so its row and
// buttons settle without a manual refresh (the classic page's cadence).
const LIVE_RUN_POLL_MS = 1500

/** A Run now waiting on the person: what the run will do, shown before anything starts. */
export interface RunReview {
  job: CronJob
  preview: CronRunPreview
}

export interface RoutineActions {
  /** Run now, and Retry on a failed routine: one action, the backend's synchronous trigger. When the
   *  run's setup has not been seen yet (or the routine is paused) it first opens `review` instead. */
  runNow: (job: CronJob) => Promise<void>
  review: null | RunReview
  /** Start the reviewed run (a paused routine runs once and stays paused). */
  confirmReview: () => void
  /** Close the review; nothing runs. */
  cancelReview: () => void
  /** Instead of the reviewed run: a paused copy whose results stay in Runs runs once. The routine
   *  itself is untouched. Not a sandbox: the copy's tools act as the routine's would. */
  runTestCopy: () => void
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

export function useRoutineActions(source: RoutineSource): RoutineActions {
  const { t } = useI18n()
  const c = t.cron
  // One guard per mounted surface: a second click on a routine already starting is ignored.
  const { triggerControllerRef, triggeringJobKeys: triggering } = useCronTriggerController()
  const [busy, setBusy] = useKeySet()
  const [stopping, setStopping] = useKeySet()
  const [review, setReview] = useState<null | RunReview>(null)
  const { connectionId, mutate, refresh, scopeFor } = source

  async function runNow(job: CronJob) {
    let preview: CronRunPreview

    try {
      preview = await getCronRunPreview(job.id, scopeFor(job))
    } catch {
      // An older backend has no preview to show: Run now behaves as it always did there.
      return fire(job, false)
    }

    const key = reviewKey(connectionId, job)

    if (needsRunReview(preview, reviewedDigest(key))) {
      setReview({ job, preview })

      return
    }

    return fire(job, preview.paused)
  }

  function confirmReview() {
    if (!review) {
      return
    }

    setReview(null)

    if (review.preview.manifest) {
      rememberReviewed(reviewKey(connectionId, review.job), review.preview.manifest.digest)
    }

    void fire(review.job, review.preview.paused)
  }

  function runTestCopy() {
    if (!review) {
      return
    }

    const { job } = review

    setReview(null)
    void fireWith(job, () => runCronJobTestCopy(job.id, scopeFor(job)))
  }

  function fire(job: CronJob, keepPaused: boolean) {
    return fireWith(job, () =>
      keepPaused ? triggerCronJob(job.id, scopeFor(job), { keepPaused }) : triggerCronJob(job.id, scopeFor(job))
    )
  }

  async function fireWith(job: CronJob, start: () => Promise<CronJob>) {
    const controller = triggerControllerRef.current

    if (!controller) {
      return
    }

    try {
      const run = await controller.run(
        routineKey(job),
        () => mutate(start),
        () => notify({ kind: 'info', title: c.triggerNow, message: title(job) })
      )

      // A surface that closed meanwhile says nothing more about it.
      if (triggerControllerRef.current === controller && run.started && run.value) {
        notify({ kind: 'success', title: c.triggered, message: title(job) })
      }
    } catch (err) {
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

  const isLive = (job: CronJob) => jobRunInFlight(job) || triggering.has(routineKey(job))
  const anyLive = source.jobs.some(isLive) || stopping.size > 0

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
    cancelReview: () => setReview(null),
    confirmReview,
    isBusy: job => busy.has(routineKey(job)) || triggering.has(routineKey(job)),
    isLive,
    isStopping: job => stopping.has(routineKey(job)),
    pauseResume,
    review,
    runNow,
    runTestCopy,
    stop
  }
}
