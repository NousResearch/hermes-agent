import { errorMessageOf } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom, computed } from 'nanostores'
import { useCallback, useEffect } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { DesktopRegistryConnection } from '@/global'
import { type CronJob, type CronOwnerScope, getMachineCronJobs, getOwnerCronJobs } from '@/hermes'
import { isAuthRejection } from '@/lib/auth-rejection'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId, refreshConnectionsRegistry } from '@/store/connections'
import { unreadAgentsOf } from '@/store/cron'
import { $dismissedRoutineRuns } from '@/store/dismissed-routine-runs'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { signInToGateway } from '@/store/machine-sign-in'
import { machineOrderKey } from '@/store/portal-agent-order'

import { markDismissedFailures } from './routine-dismissal'

// The routines of the machines this window is NOT on. The window's own machine keeps its shared
// `$cronJobs` snapshot (the sidebar sync feeds it); every other saved machine is read here, on its own,
// so one that is off or refuses never holds back the rest. A read never connects a machine by itself:
// only the person's own Connect or Retry does.

/** Why a machine's routines are missing. */
export type MachineReadFailure = 'failed' | 'not-connected' | 'signed-out'

export interface MachineRoutines {
  /** The last list that machine answered; kept (and shown) while a later read fails. */
  jobs: CronJob[]
  failure: MachineReadFailure | null
  /** Agents the machine answered for without their routines. */
  unread: string[]
  /** The address the list came from: a saved connection re-pointed elsewhere starts over. */
  endpoint: string
}

export const $machineRoutines = atom<Readonly<Record<string, MachineRoutines>>>({})

/** How often the open page asks the other machines again; their change events do not reach this window. */
const OTHER_MACHINES_POLL_MS = 30_000

const endpointOf = (row: DesktopRegistryConnection) =>
  JSON.stringify([row.kind, row.url, row.host, row.port, row.user, row.remoteProfile])

const savedRow = (id: string) => $connectionsRegistry.get()?.connections.find(row => row.id === id)

/** What a saved connection points at now; null once it is gone. */
export function machineEndpoint(id: string): null | string {
  const row = savedRow(id)

  return row ? endpointOf(row) : null
}

/** The machine this window is on, by its saved row. */
export const $windowMachine = computed(
  [$apiRequestScope, $activeConnectionId, $connectionsRegistry],
  (ambient, active, registry) => ambient.connectionId || active || registry?.primary || null
)

export function onOtherMachine(connectionId: string): boolean {
  const own = $windowMachine.get()

  return own !== null && machineOrderKey(connectionId) !== machineOrderKey(own)
}

/** Every saved machine but the window's, one row per real machine (two addresses of one install are one). */
export const $otherMachines = computed(
  [$connectionsRegistry, $fleetRoster, $windowMachine],
  (registry, roster, own) => {
    const installOf = (id: string) =>
      roster?.sources.find(source => source.connectionId === id)?.installId ??
      registry?.connections.find(row => row.id === id)?.installId

    const ownKey = machineOrderKey(own)
    const seen = new Set([installOf(ownKey)])

    return (registry?.connections ?? []).filter(row => {
      const install = installOf(row.id)

      if (row.agentToolsOnly || machineOrderKey(row.id) === ownKey || (install && seen.has(install))) {
        return false
      }

      seen.add(install)

      return true
    })
  }
)

const latestRead = new Map<string, number>()

function publish(id: string, next: MachineRoutines) {
  $machineRoutines.set({ ...$machineRoutines.get(), [id]: next })
}

/** Asking a plain saved address costs nothing. An SSH tunnel, this device behind a remote primary and a
 *  Hermes Cloud machine could be started by it, whatever the roster last said about them, so a read
 *  nobody asked for goes to those as passive: an open connection answers it, nothing is dialed. */
const startsWhenAsked = (row: DesktopRegistryConnection | undefined) =>
  row?.kind !== 'remote' || Boolean(row.cloudMachineId)

/** `scope` for a read nobody asked for. */
export function automaticScope(scope: CronOwnerScope): CronOwnerScope {
  const { connectionId } = scope

  return connectionId && onOtherMachine(connectionId) && startsWhenAsked(savedRow(connectionId))
    ? { ...scope, passive: true }
    : scope
}

/** Whether that agent still has the routine, for a delete that may already have landed. */
export async function isRoutineListed(id: string, scope: CronOwnerScope): Promise<boolean> {
  if (!$connectionsRegistry.get()) {
    await refreshConnectionsRegistry()
  }

  return (await getOwnerCronJobs(automaticScope(scope))).some(job => job.id === id)
}

function failureOf(id: string, error: unknown, passive: boolean): MachineReadFailure {
  const source = $fleetRoster.get()?.sources.find(row => row.connectionId === id)

  if (source?.needsSignIn || isAuthRejection(error)) {
    return 'signed-out'
  }

  if (source?.error === 'connect-on-demand') {
    return 'not-connected'
  }

  return passive && (!source || source.reachable) ? 'not-connected' : 'failed'
}

/** A machine that went away can hold its read for minutes (Electron waits for it to come back), so the
 *  page says it is out of date after this. The read stays out: a late answer still lands. */
const ANSWER_MS = 15_000

/** The newest read still out for each machine. */
const readsOut = new Map<string, { done: Promise<void>; endpoint: string }>()

/** Read one other machine's routines now, in place of a read still out (it may predate a change the
 *  person just made). `connect`: the person asked, so a machine that is not connected is dialed. */
export function readMachineRoutines(id: string, { connect = false } = {}): Promise<void> {
  const row = savedRow(id)

  if (!row) {
    return Promise.resolve()
  }

  const out = { done: Promise.resolve(), endpoint: endpointOf(row) }
  readsOut.set(id, out)
  out.done = requestRoutines(row, connect).finally(() => {
    if (readsOut.get(id) === out) {
      readsOut.delete(id)
    }
  })

  return out.done
}

async function requestRoutines(row: DesktopRegistryConnection, connect: boolean): Promise<void> {
  const { id } = row
  const endpoint = endpointOf(row)
  const read = (latestRead.get(id) ?? 0) + 1
  latestRead.set(id, read)

  const isLatest = () => latestRead.get(id) === read && machineEndpoint(id) === endpoint
  const before = $machineRoutines.get()[id]
  const kept = before?.endpoint === endpoint ? before.jobs : []
  const passive = !connect && startsWhenAsked(row)

  const overdue = window.setTimeout(() => {
    if (isLatest()) {
      publish(id, { endpoint, failure: 'failed', jobs: kept, unread: [] })
    }
  }, ANSWER_MS)

  try {
    const jobs = await getMachineCronJobs(id, { passive })

    if (isLatest()) {
      publish(id, {
        endpoint,
        failure: null,
        jobs: jobs.map(job => ({ ...job, connection_id: id })),
        unread: unreadAgentsOf(jobs)
      })
    }
  } catch (error) {
    if (isLatest()) {
      console.warn(`[routines] ${id} did not list its routines: ${errorMessageOf(error)}`)
      publish(id, { endpoint, failure: failureOf(id, error, passive), jobs: kept, unread: [] })
    }
  } finally {
    window.clearTimeout(overdue)
  }
}

/** The person asked for a missing machine: sign in where it signed this app out, then read it, connecting it. */
export async function reconnectMachineRoutines(id: string): Promise<void> {
  const row = savedRow(id)

  if ($machineRoutines.get()[id]?.failure === 'signed-out' && row?.url && row.authMode === 'oauth') {
    if (!(await signInToGateway({ connectionId: id, url: row.url }))) {
      return
    }

    await refreshFleetRoster({ force: true })
  }

  await readMachineRoutines(id, { connect: true })
}

/** A background read joins the one still out: a machine slower than the poll would otherwise never get
 *  to answer. */
export function pollMachineRoutines(id: string): Promise<void> {
  const out = readsOut.get(id)

  return out && out.endpoint === machineEndpoint(id) ? out.done : readMachineRoutines(id)
}

/** The fast poll while a routine runs there. A machine whose last read failed is left to the slow one. */
export async function pollRunningMachine(id: string): Promise<void> {
  if (!$machineRoutines.get()[id]?.failure) {
    await pollMachineRoutines(id)
  }
}

/** Re-read the other machines, each on its own, so none waits for another. `fresh`: after a change, or
 *  asked for by the person, so never the answer of a read already out. */
export async function readOtherMachines({ fresh = false } = {}): Promise<void> {
  void refreshFleetRoster()
  await Promise.all($otherMachines.get().map(row => (fresh ? readMachineRoutines : pollMachineRoutines)(row.id)))
}

/** The other machines' routines while a surface showing them is mounted. */
export function useOtherMachineRoutines() {
  const machines = useStore($otherMachines)
  const lists = useStore($machineRoutines)
  const dismissed = useStore($dismissedRoutineRuns)
  const roster = useStore($fleetRoster)
  const key = machines.map(row => `${row.id}\u0000${endpointOf(row)}`).join('\u0001')
  const reachable = roster?.sources.filter(entry => entry.reachable).map(entry => entry.connectionId)
  const up = machines.flatMap(row => (reachable?.includes(row.id) ? row.id : [])).join('\u0000')

  useEffect(() => {
    void readOtherMachines()

    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void readOtherMachines()
      }
    }, OTHER_MACHINES_POLL_MS)

    return () => window.clearInterval(timer)
  }, [key])

  // A machine that comes up is read again at once; one that goes away waits for its next turn.
  useEffect(() => {
    for (const id of up ? up.split('\u0000') : []) {
      if ($machineRoutines.get()[id]?.failure) {
        void pollMachineRoutines(id)
      }
    }
  }, [up])

  const refresh = useCallback((id: string) => readMachineRoutines(id), [])

  return {
    machines: machines.map(row => {
      const list = lists[row.id]
      const known = list?.endpoint === endpointOf(row) ? list : undefined

      // A machine that is off can hold its first read for minutes; the roster knows sooner.
      const down = !known && roster?.sources.some(entry => entry.connectionId === row.id && !entry.reachable)
      const failure = known ? known.failure : down ? failureOf(row.id, null, false) : null

      return {
        failure,
        id: row.id,
        jobs: known ? markDismissedFailures(known.jobs, dismissed, { connectionId: row.id, profile: null }) : [],
        label: row.label,
        loading: !known && !failure,
        unread: known?.unread ?? []
      }
    }),
    refresh
  }
}

/** @internal */
export function _resetMachineRoutinesForTests(): void {
  $machineRoutines.set({})
  latestRead.clear()
  readsOut.clear()
}
