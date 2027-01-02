import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef } from 'react'

import { $apiRequestScope, getApiRequestProfile } from '@/api/client'
import type { CronJob, CronOwnerScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { isAuthRejection } from '@/lib/auth-rejection'
import {
  $cronJobsLoadFailure,
  $cronJobsSnapshotScope,
  $cronJobsUnread,
  invalidateCronJobsRequests
} from '@/store/cron'
import { notifyError } from '@/store/notifications'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $sessionListProfileScope, sidebarProfileForScope } from '@/store/profile'

import { mutateAndRefreshCronJobs, refreshCronJobs } from '../cron/cron-actions'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'

import { $routineJobs } from './routine-dismissal'
import { $heldRoutine } from './routine-held-delete'
import {
  machineEndpoint,
  type MachineReadFailure,
  pollRunningMachine,
  readOtherMachines,
  reconnectMachineRoutines,
  useOtherMachineRoutines
} from './routine-machines'
import { normalizeRoutineConnectionId } from './routines-store'

/** Routines the page cannot show, and whose they are. */
export interface MissingRoutines {
  /** null: the window's own machine. */
  connectionId: null | string
  /** The one agent that is missing; null when the whole machine is. */
  agent: null | string
  reason: 'agent' | 'loading' | MachineReadFailure
  /** The machine's last list is still on the page. */
  outdated: boolean
}

/**
 * Where the Routines page reads its routines and sends its changes: every agent's routines on every
 * saved machine. This window's own come from the shared `$cronJobs` snapshot (the sidebar sync already
 * keeps it at every profile in the redesign), the others from routine-machines.ts. Each routine carries
 * its machine (`connection_id`), and `scopeFor` and `mutate` are the only way a request about it leaves
 * the page: it goes to that machine and that agent, wherever the window is. A routine whose delete is
 * being held (routine-held-delete.ts) is not listed.
 */
export interface RoutineSource {
  jobs: readonly CronJob[]
  /** Nothing to show yet: the first read has not answered. */
  loading: boolean
  /** Why this window's own machine did not list its routines. */
  error: unknown
  missing: readonly MissingRoutines[]
  /** The machine new routines are made on (null = the window's own). */
  connectionId: null | string
  /** Owner scope for a call about `job` (its agent, on its machine). */
  scopeFor: (job: CronJob) => CronOwnerScope
  /** Owner scope for creating a routine in `profile`. */
  createScope: (profile: string) => CronOwnerScope
  refresh: () => Promise<void>
  /** One tick of the fast poll while these routines run: their machines only, joining a read still out. */
  pollFor: (jobs: readonly CronJob[]) => Promise<void>
  /** Ask a missing machine again; connects it when it is not connected. */
  retryMachine: (connectionId: null | string) => Promise<void>
  /** Run a change to a routine on `connectionId`, then re-read that machine. Check isCurrent after an
   * await before dispatching a write. A stale scope or replaced owner suppresses the result, errors
   * and follow-up refresh. */
  mutate: <T>(
    connectionId: null | string | undefined,
    change: (isCurrent: () => boolean) => Promise<T>,
    ownsAction?: () => boolean
  ) => Promise<null | T>
}

/** Owner scope for a listed routine: the machine it was read from (the window's route, where no saved
 *  connection names it), and the agent that machine named. */
export function scopeFor(job: CronJob): CronOwnerScope {
  const connectionId = normalizeRoutineConnectionId(job.connection_id)

  return {
    ...(connectionId ? { connectionId } : { routeProfile: getApiRequestProfile() }),
    listed: true,
    profile: job.profile ?? null
  }
}

const onWindowMachine = (connectionId: null | string | undefined) =>
  machineOrderKey(normalizeRoutineConnectionId(connectionId)) === machineOrderKey(normalizeRoutineConnectionId(null))

/** The Routines page's routines: every agent's on every saved machine. */
export function useRailRoutineSource(): RoutineSource {
  return useHeldOut(useAllRoutineSource())
}

/** A source without the routine whose delete is being held. */
export function useHeldOut(source: RoutineSource): RoutineSource {
  const held = useStore($heldRoutine)
  const { jobs: all } = source

  const jobs = useMemo(
    () =>
      held
        ? all.filter(
            job =>
              !(
                job.id === held.id &&
                (job.profile ?? '') === held.scope.profile &&
                machineOrderKey(normalizeRoutineConnectionId(job.connection_id)) ===
                  machineOrderKey(normalizeRoutineConnectionId(held.scope.connectionId))
              )
          )
        : all,
    [all, held]
  )

  return jobs === all ? source : { ...source, jobs }
}

/** The fast poll asks this window's own machine no sooner than this after a read of it failed. */
const FAILED_POLL_MS = 30_000

/** This window's machine: the shared snapshot, stamped with the machine it was read from. */
function useWindowRoutines() {
  const { t } = useI18n()
  const jobs = useStore($routineJobs)
  const snapshotScope = useStore($cronJobsSnapshotScope)
  const failure = useStore($cronJobsLoadFailure)
  const unread = useStore($cronJobsUnread)
  const apiScope = useStore($apiRequestScope)
  const listProfile = sidebarProfileForScope(useStore($sessionListProfileScope))
  const requestScope = `${apiScope.connectionId ?? ''}\u0000${listProfile}`
  const storeFailed = failure?.scope === requestScope
  const hasSnapshot = snapshotScope === requestScope
  // A list read from the machine the window just left is not this machine's.
  const ownList = hasSnapshot || !snapshotScope

  const out = useRef<null | Promise<void>>(null)
  const askedAt = useRef(0)

  const refresh = useCallback(() => {
    const read = refreshCronJobs(listProfile).then(({ refreshError, stale }) => {
      if (out.current === read) {
        out.current = null
      }

      if (!stale && refreshError) {
        notifyError(refreshError, t.cron.failedLoad)
      }
    })

    out.current = read
    askedAt.current = Date.now()

    return read
  }, [listProfile, t])

  /** A timer's read joins one still out: a list slower than the timer would otherwise never arrive. */
  const poll = useCallback(async () => {
    if (!storeFailed || Date.now() - askedAt.current >= FAILED_POLL_MS) {
      await (out.current ?? refresh())
    }
  }, [refresh, storeFailed])

  useEffect(() => {
    void refresh()

    // Fence the previous scope's request, and every pending completion on unmount (as CronView does).
    return () => invalidateCronJobsRequests()
  }, [refresh])

  const stamped = useMemo(() => {
    const connection_id = normalizeRoutineConnectionId(apiScope.connectionId)

    return ownList ? jobs.map(job => ({ ...job, connection_id })) : []
  }, [apiScope.connectionId, jobs, ownList])

  return {
    error: storeFailed ? (failure.error ?? new Error(t.cron.failedLoad)) : null,
    jobs: stamped,
    listProfile,
    loading: !hasSnapshot && !storeFailed && stamped.length === 0,
    poll,
    refresh,
    unread: hasSnapshot ? unread : []
  }
}

/** Every agent's routines on every saved machine. */
function useAllRoutineSource(): RoutineSource {
  const { t } = useI18n()
  const own = useWindowRoutines()
  const { machines, refresh: refreshMachine } = useOtherMachineRoutines()
  const { listProfile, poll: pollOwn, refresh: refreshOwn } = own
  // Moves on when the page goes away, so a change that ends after that reports nothing.
  const visit = useRef(0)

  useEffect(
    () => () => {
      visit.current += 1
    },
    []
  )

  const refresh = useCallback(async () => {
    await Promise.all([refreshOwn(), readOtherMachines({ fresh: true })])
  }, [refreshOwn])

  useRefreshHotkey(refresh)

  const pollFor = useCallback(
    async (jobs: readonly CronJob[]) => {
      const others = new Set(jobs.map(job => job.connection_id).filter(id => id && !onWindowMachine(id)))

      await Promise.all([
        jobs.some(job => onWindowMachine(job.connection_id)) ? pollOwn() : undefined,
        ...[...others].map(id => pollRunningMachine(id!))
      ])
    },
    [pollOwn]
  )

  const retryMachine = useCallback(
    (connectionId: null | string) =>
      onWindowMachine(connectionId) ? refreshOwn() : reconnectMachineRoutines(connectionId!),
    [refreshOwn]
  )

  const mutate = useCallback<RoutineSource['mutate']>(
    async (connectionId, change, ownsAction = () => true) => {
      if (connectionId && !onWindowMachine(connectionId)) {
        const endpoint = machineEndpoint(connectionId)
        const started = visit.current
        const isCurrent = () => visit.current === started && ownsAction() && machineEndpoint(connectionId) === endpoint
        const value = await settled(change(isCurrent), isCurrent)

        if (isCurrent()) {
          await refreshMachine(connectionId)
        }

        return isCurrent() ? value : null
      }

      const { refreshError, stale, value } = await mutateAndRefreshCronJobs(listProfile, change, ownsAction)

      if (refreshError) {
        notifyError(refreshError, t.cron.failedLoad)
      }

      return stale ? null : value
    },
    [listProfile, refreshMachine, t]
  )

  const others = machines.flatMap(machine => machine.jobs)
  const jobs = useStableList([...own.jobs, ...others])

  const missing: MissingRoutines[] = [
    // With nothing listed the page's failure state speaks for this machine.
    ...(own.error && jobs.length > 0
      ? [
          {
            agent: null,
            connectionId: null,
            outdated: own.jobs.length > 0,
            reason: isAuthRejection(own.error) ? ('signed-out' as const) : ('failed' as const)
          }
        ]
      : []),
    ...own.unread.map(agent => ({ agent, connectionId: null, outdated: false, reason: 'agent' as const })),
    ...machines.flatMap<MissingRoutines>(machine =>
      machine.failure
        ? [{ agent: null, connectionId: machine.id, outdated: machine.jobs.length > 0, reason: machine.failure }]
        : machine.loading
          ? [{ agent: null, connectionId: machine.id, outdated: false, reason: 'loading' }]
          : machine.unread.map(agent => ({
              agent,
              connectionId: machine.id,
              outdated: false,
              reason: 'agent' as const
            }))
    )
  ]

  return {
    connectionId: null,
    createScope: profile => ({ profile }),
    error: own.error,
    jobs,
    loading: jobs.length === 0 && !own.error && (own.loading || machines.some(machine => machine.loading)),
    missing,
    mutate,
    pollFor,
    refresh,
    retryMachine,
    scopeFor
  }
}

/** A change whose page or machine is gone reports nothing, its failure included. */
async function settled<T>(change: Promise<T>, isCurrent: () => boolean): Promise<null | T> {
  try {
    return await change
  } catch (error) {
    if (isCurrent()) {
      throw error
    }

    return null
  }
}

/** The previous array while its rows are the same objects. */
function useStableList(next: CronJob[]): CronJob[] {
  const last = useRef(next)

  if (next.length !== last.current.length || next.some((job, index) => job !== last.current[index])) {
    last.current = next
  }

  return last.current
}
