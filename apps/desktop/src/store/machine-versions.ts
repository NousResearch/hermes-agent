/**
 * Each saved machine's Hermes version, as that machine's own backend reports it.
 *
 * The backend is the authority for its version and whether it is behind (`/api/hermes/update/check`,
 * the same check the window's own backend update reads); this store only caches each machine's
 * answer, probed through the per-connection REST routing (`checkHermesUpdate` with an explicit
 * owner), so every machine speaks for itself whichever machine the window is on. A machine that
 * does not answer after a bounded number of tries reads `unknown`, never "up to date".
 */

import { isHermesCloudUrl } from '@hermes/shared'
import { computed, map } from 'nanostores'

import { checkHermesUpdate } from '@/api/system'
import type { DesktopRegistryConnection, DesktopUpdateStatus } from '@/global'
import { shortVersion } from '@/lib/version-label'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { mapBackendCheck } from '@/store/updates-backend-check'

import { cloudMachineLink } from '../../electron/cloud-machines-types'
import { connectionTargetKey } from '../../electron/connection-target'

export type MachineVersion =
  | { state: 'checking' }
  /** It did not answer (asleep, offline, refused) after every try. */
  | { state: 'unknown' }
  | {
      state: 'known'
      /** True when an update is waiting on it (never for a move back to an older release). */
      behind: boolean
      /** Its update check ran: without it (offline update source, no self-update) the machine is
       *  neither "behind" nor "up to date", only on the version it names. */
      checked: boolean
      /** Hermes Cloud replaces this machine's image itself: no in-app update is offered. */
      cloud: boolean
      current: null | string
      /** The release an update installs, when the backend names one (a stable channel). */
      target: null | string
      /** Its backend can update itself from the app (`can_apply`). */
      updatable: boolean
    }

export type KnownMachineVersion = Extract<MachineVersion, { state: 'known' }>

export const $machineVersions = map<Record<string, MachineVersion>>({})

/** A Hermes Cloud machine, by its saved row: Cloud owns its updates. */
export function isCloudMachineRow(
  row: Pick<DesktopRegistryConnection, 'cloudAccountId' | 'cloudMachineId' | 'kind' | 'url'>
): boolean {
  return row.kind === 'cloud' || Boolean(cloudMachineLink(row)) || Boolean(row.url && isHermesCloudUrl(row.url))
}

const cleanVersion = (value: null | string | undefined): null | string =>
  value && value !== 'unknown' ? shortVersion(value) : null

/** One machine's version from its backend's update check (already mapped by `mapBackendCheck`). */
export function machineVersionFrom(status: DesktopUpdateStatus, cloud: boolean): KnownMachineVersion {
  const waiting = (status.behind ?? 0) > 0 || Boolean(status.updateAvailable)
  const behind = status.supported !== false && !status.error && !status.rollback && !status.held && waiting

  return {
    behind,
    checked: status.supported !== false && !status.error,
    cloud,
    current: cleanVersion(status.currentVersion),
    state: 'known',
    target: behind ? cleanVersion(status.latestTag ?? status.sourceVersion) : null,
    updatable: !cloud && status.supported !== false
  }
}

export const PROBE_ATTEMPTS = 3
const PROBE_BACKOFF_MS = 800

interface ProbeOptions {
  attempts?: number
  force?: boolean
  sleep?: (ms: number) => Promise<void>
}

const wait = (ms: number) => new Promise<void>(resolve => globalThis.setTimeout(resolve, ms))

/** Ask one machine's backend for its version, retrying a bounded number of times. */
export async function probeMachineVersion(
  connectionId: string,
  cloud: boolean,
  { attempts = PROBE_ATTEMPTS, force = false, sleep = wait }: ProbeOptions = {}
): Promise<MachineVersion> {
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      const response = await checkHermesUpdate(force, { connectionId, profile: null })

      return machineVersionFrom(mapBackendCheck(response), cloud)
    } catch {
      if (attempt < attempts) {
        await sleep(PROBE_BACKOFF_MS * attempt)
      }
    }
  }

  return { state: 'unknown' }
}

// One generation per machine: a slower, older probe never overwrites a newer one's answer.
const generations = new Map<string, number>()

/** Re-probe one machine (after its update, or on the user's ask). */
export async function refreshMachineVersion(
  row: DesktopRegistryConnection,
  options: ProbeOptions = {}
): Promise<MachineVersion> {
  const generation = (generations.get(row.id) ?? 0) + 1

  generations.set(row.id, generation)

  if (!$machineVersions.get()[row.id]) {
    $machineVersions.setKey(row.id, { state: 'checking' })
  }

  const result = await probeMachineVersion(row.id, isCloudMachineRow(row), options)

  if (generations.get(row.id) === generation) {
    $machineVersions.setKey(row.id, result)
  }

  return result
}

/** Probe every saved machine at once; each lands on its own. */
export function refreshMachineVersions(options: ProbeOptions = {}): Promise<MachineVersion[]> {
  const rows = $connectionsRegistry.get()?.connections ?? []

  return Promise.all(rows.map(row => refreshMachineVersion(row, options)))
}

const registryShape = (rows: readonly DesktopRegistryConnection[]) =>
  rows.map(row => `${row.id}=${connectionTargetKey(row)}`).join('|')

let watchUnsub: (() => void) | null = null

/** Probe the fleet whenever the saved machines (or where one leads) change. Idempotent. */
export function startMachineVersionWatch(): void {
  if (watchUnsub) {
    return
  }

  let lastShape: string | undefined

  watchUnsub = $connectionsRegistry.subscribe(registry => {
    const shape = registry ? registryShape(registry.connections) : undefined

    if (!registry || shape === lastShape) {
      return
    }

    lastShape = shape
    void refreshMachineVersions()
  })
}

export function stopMachineVersionWatch(): void {
  watchUnsub?.()
  watchUnsub = null
}

export interface MachineBehind {
  current: null | string
  id: string
  label: string
  target: null | string
}

/** The machines an update is waiting on that the app can update (Hermes Cloud updates its own). */
export const $machinesBehind = computed([$machineVersions, $connectionsRegistry], (versions, registry) =>
  (registry?.connections ?? []).flatMap((row): MachineBehind[] => {
    const version = versions[row.id]

    return version?.state === 'known' && version.behind && version.updatable
      ? [{ current: version.current, id: row.id, label: row.label, target: version.target }]
      : []
  })
)

export interface UpdateAllPlan {
  /** Every saved machine, with the version the dialog names for it. */
  rows: { connection: DesktopRegistryConnection; version: MachineVersion | undefined }[]
  /** The ones it updates: behind, and updatable from the app (never a Hermes Cloud one). An
   *  up-to-date machine is skipped, and one that could not be checked is left as is. */
  run: DesktopRegistryConnection[]
}

/** What a bulk update does to each machine, by the version each machine's backend reported: the
 *  one rule Settings' Update all and the updates window's "update everything" both follow. */
export function updateAllPlan(
  connections: readonly DesktopRegistryConnection[],
  versions: Readonly<Record<string, MachineVersion>>
): UpdateAllPlan {
  const rows = connections.map(connection => ({ connection, version: versions[connection.id] }))

  return {
    rows,
    run: rows.flatMap(({ connection, version }) =>
      version?.state === 'known' && version.behind && version.updatable && !isCloudMachineRow(connection)
        ? [connection]
        : []
    )
  }
}
