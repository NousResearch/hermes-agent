import { errorMessageOf } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom, computed } from 'nanostores'
import { useCallback, useEffect } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { DesktopRegistryConnection } from '@/global'
import { type CronJob, getMachineCronJobs } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $openConnectionSockets } from '@/store/connection-sockets'
import { $activeConnectionId } from '@/store/connections'
import { isCronAuthError, unreadAgentsOf } from '@/store/cron'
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
 *  Hermes Cloud machine would be started by it, so those are only asked while they are up. */
function mayAsk(row: DesktopRegistryConnection): boolean {
  const source = $fleetRoster.get()?.sources.find(entry => entry.connectionId === row.id)

  return (
    (row.kind === 'remote' && !row.cloudMachineId) ||
    $openConnectionSockets.get().has(row.id) ||
    Boolean(source?.reachable && source.error !== 'connect-on-demand')
  )
}

function failureOf(id: string, error: unknown, passive: boolean): MachineReadFailure {
  const source = $fleetRoster.get()?.sources.find(row => row.connectionId === id)

  if (source?.needsSignIn || isCronAuthError(error)) {
    return 'signed-out'
  }

  if (source?.error === 'connect-on-demand') {
    return 'not-connected'
  }

  return passive && (!source || source.reachable) ? 'not-connected' : 'failed'
}

/** Read one other machine's routines. `connect`: the person asked, so a machine that is not connected is dialed. */
export async function readMachineRoutines(id: string, { connect = false } = {}): Promise<void> {
  const row = savedRow(id)

  if (!row) {
    return
  }

  const endpoint = endpointOf(row)
  const read = (latestRead.get(id) ?? 0) + 1
  latestRead.set(id, read)

  const isLatest = () => latestRead.get(id) === read && machineEndpoint(id) === endpoint
  const before = $machineRoutines.get()[id]
  const kept = before?.endpoint === endpoint ? before.jobs : []
  const passive = !connect && !mayAsk(row)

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

const polling = new Map<string, Promise<void>>()

/** A background read joins the one still out: a machine that is off takes longer to fail than the poll. */
function pollMachine(id: string): Promise<void> {
  const out = polling.get(id)

  if (out) {
    return out
  }

  const read = readMachineRoutines(id).finally(() => polling.delete(id))
  polling.set(id, read)

  return read
}

/** Re-read the other machines, each on its own, so none waits for another. */
export async function readOtherMachines(): Promise<void> {
  void refreshFleetRoster()
  await Promise.all($otherMachines.get().map(row => pollMachine(row.id)))
}

/** The other machines' routines while a surface showing them is mounted. */
export function useOtherMachineRoutines() {
  const machines = useStore($otherMachines)
  const lists = useStore($machineRoutines)
  const dismissed = useStore($dismissedRoutineRuns)
  const roster = useStore($fleetRoster)
  // A machine that comes up, goes away or is re-pointed is read again at once.
  const key = machines
    .map(
      row =>
        `${row.id}\u0000${endpointOf(row)}\u0000${roster?.sources.find(entry => entry.connectionId === row.id)?.reachable}`
    )
    .join('\u0001')

  useEffect(() => {
    void readOtherMachines()

    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void readOtherMachines()
      }
    }, OTHER_MACHINES_POLL_MS)

    return () => window.clearInterval(timer)
  }, [key])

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
  polling.clear()
}
