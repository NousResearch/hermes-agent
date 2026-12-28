/**
 * Each saved machine's Hermes version, as that machine's own backend reports it.
 *
 * The backend is the authority for its version and whether it is behind (`/api/hermes/update/check`,
 * the same check the window's own backend update reads); this store only caches each machine's
 * answer, probed through the per-connection REST routing (`checkHermesUpdate` with an explicit
 * owner), so every machine speaks for itself whichever machine the window is on. A machine that
 * does not answer after a bounded number of tries reads `unknown`, never "up to date".
 */

import { isAgentToolsOnlyConnection, isHermesCloudUrl } from '@hermes/shared'
import { computed, map, type ReadableAtom } from 'nanostores'

import { checkHermesUpdate } from '@/api/system'
import type { DesktopMachineUpdateBlocker, DesktopRegistryConnection, DesktopUpdateStatus } from '@/global'
import { shortVersion } from '@/lib/version-label'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connectionSockets, type ConnectionSocketState } from '@/store/connection-sockets'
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
      /** Desktop will not update this machine itself (an SSH host gateway it attached to, or a
       *  macOS drain it cannot prove): the badge stays, but no Update is offered and Update all
       *  leaves it out. */
      blocker?: DesktopMachineUpdateBlocker
      /** This device's answer came from the app's own updater, so its update is the app's. */
      viaApp?: true
    }

export type KnownMachineVersion = Extract<MachineVersion, { state: 'known' }>

export const $machineVersions = map<Partial<Record<string, MachineVersion>>>({})

/** A Hermes Cloud machine, by its saved row: Cloud owns its updates. */
export function isCloudMachineRow(
  row: Pick<DesktopRegistryConnection, 'cloudAccountId' | 'cloudMachineId' | 'kind' | 'url'>
): boolean {
  return row.kind === 'cloud' || Boolean(cloudMachineLink(row)) || Boolean(row.url && isHermesCloudUrl(row.url))
}

const cleanVersion = (value: null | string | undefined): null | string =>
  value && value !== 'unknown' ? shortVersion(value) : null

/** One machine's version from its backend's update check (already mapped by `mapBackendCheck`). */
export function machineVersionFrom(
  status: DesktopUpdateStatus,
  cloud: boolean,
  blocker?: DesktopMachineUpdateBlocker | null
): KnownMachineVersion {
  const waiting = (status.behind ?? 0) > 0 || Boolean(status.updateAvailable)
  const behind = status.supported !== false && !status.error && !status.rollback && !status.held && waiting

  return {
    behind,
    ...(blocker ? { blocker } : {}),
    checked: status.supported !== false && !status.error,
    cloud,
    current: cleanVersion(status.currentVersion),
    state: 'known',
    target: behind ? cleanVersion(status.latestTag ?? status.sourceVersion) : null,
    updatable: !cloud && status.supported !== false && !blocker
  }
}

/** Attach main's known refusal reason to a machine's answer: its badge stays, its Update does not. */
export function withUpdateBlocker(
  version: MachineVersion,
  blocker: DesktopMachineUpdateBlocker | null | undefined
): MachineVersion {
  if (!blocker || version.state !== 'known' || version.cloud) {
    return version
  }

  return { ...version, blocker, updatable: false }
}

/** This device is the desktop app and the agent it runs: one update brings both current (a bundled
 *  runtime ships inside the app; a checkout's hand-off runs `hermes update` on the tree the app is
 *  built from), and main's Update all runs the app's updater for a `local` row, never its backend's
 *  self-update. So once that updater answers, the row is the app's: its version, whether it is
 *  behind and the release an update installs. An app with no working updater (a commit build, a
 *  steward-owned install) keeps the backend's own answer. */
export function withClientUpdater(version: MachineVersion, client: DesktopUpdateStatus | null): MachineVersion {
  if (!client || client.supported === false || version.state === 'checking') {
    return version
  }

  const updater = machineVersionFrom(client, false)
  const backend = version.state === 'known' ? version.current : null

  return { ...updater, current: updater.current ?? backend, updatable: true, viaApp: true }
}

export const PROBE_ATTEMPTS = 3
const PROBE_BACKOFF_MS = 800
/** A probe the user waits on reaches a cold machine once, bounded, so one dead box cannot stall it. */
export const INTERACTIVE_PROBE_TIMEOUT_MS = 8_000

export interface ProbeOptions {
  attempts?: number
  force?: boolean
  /** The user is waiting on this answer (Update all, a machine's Update): it may dial a machine no
   *  socket holds open. Every other probe is background contact (`passive`): main answers it only
   *  from a backend already warm, never opening an SSH tunnel, a remote dashboard or a local child,
   *  so a cold machine reads `unknown` until it is opened or the user asks. A Hermes Cloud machine
   *  is asked passively either way. */
  interactive?: boolean
  /** Main's known SSH update blocker for this machine; null means it reported none. Omitted asks. */
  blocker?: DesktopMachineUpdateBlocker | null
  sleep?: (ms: number) => Promise<void>
}

const wait = (ms: number) => new Promise<void>(resolve => globalThis.setTimeout(resolve, ms))

/** Which SSH machines main would refuse to update right now; a failed read leaves the old answer. */
async function readUpdateBlockers(): Promise<Record<string, DesktopMachineUpdateBlocker>> {
  if (typeof window === 'undefined') {
    return {}
  }

  try {
    return (await window.hermesDesktop?.connections?.updateBlockers?.()) ?? {}
  } catch {
    return {}
  }
}

/** Ask one machine's backend for its version, retrying a bounded number of times. */
export async function probeMachineVersion(
  connectionId: string,
  cloud: boolean,
  { attempts, force = false, interactive = false, sleep = wait }: ProbeOptions = {}
): Promise<MachineVersion> {
  const tries = attempts ?? (interactive ? 1 : PROBE_ATTEMPTS)
  // A Hermes Cloud machine is never updated from here, so even a click must not wake it to ask.
  const contact = interactive ? { passive: cloud, timeoutMs: INTERACTIVE_PROBE_TIMEOUT_MS } : { passive: true }

  for (let attempt = 1; attempt <= tries; attempt++) {
    try {
      const response = await checkHermesUpdate(force, { connectionId, profile: null }, contact)

      return machineVersionFrom(mapBackendCheck(response), cloud)
    } catch {
      if (attempt < tries) {
        await sleep(PROBE_BACKOFF_MS * attempt)
      }
    }
  }

  return { state: 'unknown' }
}

interface Probe {
  /** A slower, older probe never overwrites a newer one's answer. */
  generation: number
  settled: Promise<unknown>
  target: string
}

const probes = new Map<string, Probe>()
// Where each stored answer came from: an answer for the address a row led to before an edit is
// not that row's answer.
const answeredTargets = new Map<string, string>()
let clientUpdater: ReadableAtom<DesktopUpdateStatus | null> | null = null

/** The row with this id still leads where it did when its probe started (no registry: nothing moved). */
function stillLeadsTo(id: string, target: string): boolean {
  const registry = $connectionsRegistry.get()
  const row = registry?.connections.find(connection => connection.id === id)

  return registry ? row !== undefined && connectionTargetKey(row) === target : true
}

function publish(row: DesktopRegistryConnection, result: MachineVersion, target: string, interactive: boolean) {
  const stored = $machineVersions.get()[row.id]

  // A background probe that could not reach a cold machine does not erase what it said when asked.
  if (!interactive && result.state === 'unknown' && stored?.state === 'known' && answeredTargets.get(row.id) === target) {
    return
  }

  answeredTargets.set(row.id, target)
  $machineVersions.setKey(row.id, row.kind === 'local' ? withClientUpdater(result, clientUpdater?.get() ?? null) : result)
}

/** Re-probe one machine (after its update, or on the user's ask). */
export async function refreshMachineVersion(
  row: DesktopRegistryConnection,
  options: ProbeOptions = {}
): Promise<MachineVersion> {
  const target = connectionTargetKey(row)
  const previous = probes.get(row.id)
  const generation = (previous?.generation ?? 0) + 1

  if (!$machineVersions.get()[row.id] || answeredTargets.get(row.id) !== target) {
    $machineVersions.setKey(row.id, { state: 'checking' })
  }

  // A request still out for where this row led before would coalesce with this one (same connection
  // and path) and answer for the old machine: let it land first.
  const probe = () => probeMachineVersion(row.id, isCloudMachineRow(row), options)
  const pending = previous && previous.target !== target ? previous.settled.then(probe) : probe()
  const pendingBlockers = row.kind === 'ssh' && options.blocker === undefined ? readUpdateBlockers() : null

  probes.set(row.id, { generation, settled: pending.catch(() => undefined), target })
  const result = await pending
  const blocker =
    row.kind === 'ssh'
      ? options.blocker !== undefined
        ? options.blocker
        : ((await pendingBlockers)?.[row.id] ?? null)
      : null
  const version = withUpdateBlocker(result, blocker)

  // An answer for where the row led before an edit is not this machine's.
  if (!stillLeadsTo(row.id, target)) {
    return { state: 'unknown' }
  }

  if (probes.get(row.id)?.generation === generation) {
    publish(row, version, target, Boolean(options.interactive))
  }

  // The caller acts on this answer itself: a newer background probe may own the shared entry.
  return row.kind === 'local' ? withClientUpdater(version, clientUpdater?.get() ?? null) : version
}

// A machine restarts after its update; ask it again once it has had time to come back.
const RECHECK_AFTER_UPDATE_MS = 45_000

/** Ask each updated machine for its version again once it is back, so its badge does not go stale.
 *  The user started the update, so the re-check may reach a machine no socket holds open. */
export function recheckAfterUpdate(rows: readonly DesktopRegistryConnection[]): void {
  globalThis.setTimeout(() => {
    for (const row of rows) {
      void refreshMachineVersion(row, { force: true, interactive: true })
    }
  }, RECHECK_AFTER_UPDATE_MS)
}

/** Probe every saved machine at once; each lands on its own. Resolves to each machine's answer, by id. */
export async function refreshMachineVersions(
  options: ProbeOptions = {}
): Promise<Partial<Record<string, MachineVersion>>> {
  const rows = ($connectionsRegistry.get()?.connections ?? []).filter(row => !isAgentToolsOnlyConnection(row))
  // One read for the whole fleet: each SSH answer carries the blocker main knows for it.
  const blockers = rows.some(row => row.kind === 'ssh') ? await readUpdateBlockers() : {}
  const answers = await Promise.all(
    rows.map(row =>
      refreshMachineVersion(row, row.kind === 'ssh' ? { ...options, blocker: blockers[row.id] ?? null } : options)
    )
  )

  return Object.fromEntries(rows.map((row, index) => [row.id, answers[index]]))
}

const registryShape = (rows: readonly DesktopRegistryConnection[]) =>
  rows.map(row => `${row.id}=${connectionTargetKey(row)}`).join('|')

/** A removed machine's answer (and its probe) goes with it. */
function forgetRemovedMachines(rows: readonly DesktopRegistryConnection[]): void {
  const kept = new Set(rows.map(row => row.id))

  for (const id of Object.keys($machineVersions.get())) {
    if (!kept.has(id)) {
      $machineVersions.setKey(id, undefined)
      probes.delete(id)
      answeredTargets.delete(id)
    }
  }
}

/** The app's updater answered again: this device's row follows it. */
function followClientUpdater(client: DesktopUpdateStatus | null): void {
  for (const row of $connectionsRegistry.get()?.connections ?? []) {
    const version = $machineVersions.get()[row.id]

    if (row.kind === 'local' && version && version.state !== 'checking') {
      $machineVersions.setKey(row.id, withClientUpdater(version, client))
    }
  }
}

/** A socket to a machine just opened, so it is warm: a background probe can now get its answer. */
function probeOpenedMachines(next: Readonly<Record<string, ConnectionSocketState>>, previous: Readonly<Record<string, ConnectionSocketState>>) {
  for (const row of $connectionsRegistry.get()?.connections ?? []) {
    if (isAgentToolsOnlyConnection(row)) {
      continue
    }

    const version = $machineVersions.get()[row.id]
    // An SSH connection opening is a fresh bootstrap (it may attach to the host gateway): its
    // version and blocker may have changed, so re-ask even a known one.
    const stale = row.kind === 'ssh' || version?.state !== 'known' || version.current === null

    if (next[row.id] === 'open' && previous[row.id] !== 'open' && stale) {
      void refreshMachineVersion(row)
    }
  }
}

export interface MachineVersionWatchSources {
  /** The window's own backend's update check: its version moving means an update of it finished. */
  backendStatus: ReadableAtom<DesktopUpdateStatus | null>
  /** The app's own updater, which updates this device's row. */
  clientStatus: ReadableAtom<DesktopUpdateStatus | null>
}

let watchUnsubs: (() => void)[] = []

/** Probe the fleet whenever the saved machines (or where one leads) change, and again after an
 *  update finishes or a machine's socket opens. Idempotent. */
export function startMachineVersionWatch({ backendStatus, clientStatus }: MachineVersionWatchSources): void {
  if (watchUnsubs.length) {
    return
  }

  let lastShape: string | undefined
  let lastBackendVersion = backendStatus.get()?.currentVersion
  let lastSockets = $connectionSockets.get()

  clientUpdater = clientStatus
  watchUnsubs = [
    $connectionsRegistry.subscribe(registry => {
      const shape = registry ? registryShape(registry.connections) : undefined

      if (!registry || shape === lastShape) {
        return
      }

      lastShape = shape
      forgetRemovedMachines(registry.connections)
      void refreshMachineVersions()
    }),
    clientStatus.listen(followClientUpdater),
    backendStatus.listen(status => {
      const version = status?.currentVersion

      if (version && lastBackendVersion && version !== lastBackendVersion) {
        void refreshMachineVersions()
      }

      lastBackendVersion = version ?? lastBackendVersion
    }),
    $connectionSockets.listen(sockets => {
      probeOpenedMachines(sockets, lastSockets)
      lastSockets = sockets
    })
  ]
}

export function stopMachineVersionWatch(): void {
  watchUnsubs.forEach(unsub => unsub())
  watchUnsubs = []
  clientUpdater = null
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
    if (isAgentToolsOnlyConnection(row)) {
      return []
    }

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
  versions: Readonly<Partial<Record<string, MachineVersion>>>
): UpdateAllPlan {
  const rows = connections
    .filter(connection => !isAgentToolsOnlyConnection(connection))
    .map(connection => ({ connection, version: versions[connection.id] }))

  return {
    rows,
    run: rows.flatMap(({ connection, version }) =>
      version?.state === 'known' && version.behind && version.updatable && !isCloudMachineRow(connection)
        ? [connection]
        : []
    )
  }
}

/** The machines a bulk update could not check, and so leaves as they are (never a Hermes Cloud
 *  one: Cloud updates it). An empty run with any of these is not "everything is up to date". */
export function uncheckedMachines(plan: UpdateAllPlan): DesktopRegistryConnection[] {
  return plan.rows.flatMap(({ connection, version }) =>
    !isCloudMachineRow(connection) && (version?.state !== 'known' || (!version.checked && !version.cloud))
      ? [connection]
      : []
  )
}
