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
      /** Why it is not checked: a container is updated by replacing it. */
      unchecked?: 'container'
      /** Hermes Cloud replaces this machine's image itself: no in-app update is offered. */
      cloud: boolean
      current: null | string
      /** The release an update installs, when the backend names one (a stable channel). */
      target: null | string
      /** Its backend can update itself from the app (`can_apply`). */
      updatable: boolean
      /** Desktop's SSH updater refuses this machine (an attached host gateway, or a macOS serve it
       *  cannot drain): its update still shows, but Update all leaves it out and only the window's
       *  own machine, which updates through its own gateway, offers Update. */
      blocker?: DesktopMachineUpdateBlocker
      /** This device's answer came from the app's own updater, so its update is the app's. */
      viaApp?: true
      /** That update did not start last time and was rolled back: only the machine's own Update tries it again. */
      failedStart?: true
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

/** What a backend in a container answers; the official Docker image says `managed-runtime`. */
const CONTAINER_INSTALL_METHODS = ['docker', 'managed-runtime']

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
    updatable: !cloud && status.supported !== false,
    ...(status.failedStart ? { failedStart: true } : {})
  }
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
  sleep?: (ms: number) => Promise<void>
}

const wait = (ms: number) => new Promise<void>(resolve => globalThis.setTimeout(resolve, ms))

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

      const version = machineVersionFrom(mapBackendCheck(response), cloud)

      return CONTAINER_INSTALL_METHODS.includes(response.install_method) ? { ...version, unchecked: 'container' } : version
    } catch {
      if (attempt < tries) {
        await sleep(PROBE_BACKOFF_MS * attempt)
      }
    }
  }

  return { state: 'unknown' }
}

/** Add main's refusal to an SSH machine's answer. Read after the probe: an interactive one dials a
 *  cold machine, and only an open connection shows whether it is attached to the host's gateway. */
async function withUpdateBlocker(row: DesktopRegistryConnection, version: MachineVersion): Promise<MachineVersion> {
  if (row.kind !== 'ssh' || version.state !== 'known' || version.cloud) {
    return version
  }

  const blockers = await window.hermesDesktop?.connections?.updateBlockers?.().catch(() => null)
  const blocker = blockers?.[row.id]

  return blocker ? { ...version, blocker } : version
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

/** This device's answer is the app updater's. A check that timed out does not change what is
 *  installed, so it keeps the version this row already named. */
function answerFor(row: DesktopRegistryConnection, result: MachineVersion, target: string): MachineVersion {
  if (row.kind !== 'local') {
    return result
  }

  const answer = withClientUpdater(result, clientUpdater?.get() ?? null)
  const stored = $machineVersions.get()[row.id]
  const known = stored?.state === 'known' && answeredTargets.get(row.id) === target ? stored.current : null

  return answer.state === 'known' ? { ...answer, current: answer.current ?? known } : answer
}

function publish(row: DesktopRegistryConnection, result: MachineVersion, target: string, interactive: boolean) {
  const stored = $machineVersions.get()[row.id]

  // A background probe that could not reach a cold machine does not erase what it said when asked.
  if (!interactive && result.state === 'unknown' && stored?.state === 'known' && answeredTargets.get(row.id) === target) {
    return
  }

  const answer = answerFor(row, result, target)

  answeredTargets.set(row.id, target)
  $machineVersions.setKey(row.id, answer)
}

// A check the user asked for starts this device's backend but waits only seconds for it. Ask again,
// passively, while it finishes starting: no socket has to open for that backend to answer.
const LOCAL_RECHECK_DELAYS_MS = [5_000, 15_000, 30_000, 60_000]
let localRecheck: ReturnType<typeof globalThis.setTimeout> | undefined

const namesVersion = (version: MachineVersion | undefined) => version?.state === 'known' && version.current !== null

function recheckLocalVersion(row: DesktopRegistryConnection, attempt = 0): void {
  globalThis.clearTimeout(localRecheck)

  if (attempt >= LOCAL_RECHECK_DELAYS_MS.length) {
    return
  }

  localRecheck = globalThis.setTimeout(() => {
    if (namesVersion($machineVersions.get()[row.id])) {
      return
    }

    void refreshMachineVersion(row).then(answer => {
      if (!namesVersion(answer)) {
        recheckLocalVersion(row, attempt + 1)
      }
    })
  }, LOCAL_RECHECK_DELAYS_MS[attempt])
}

/** Re-probe one machine (after its update, or on the user's ask). */
export async function refreshMachineVersion(
  row: DesktopRegistryConnection,
  options: ProbeOptions = {}
): Promise<MachineVersion> {
  const target = connectionTargetKey(row)
  const previous = probes.get(row.id)
  const generation = (previous?.generation ?? 0) + 1
  const askedLocal = row.kind === 'local' && Boolean(options.interactive)

  // A background recheck must not start over the user's own check and discard its answer.
  if (askedLocal) {
    globalThis.clearTimeout(localRecheck)
  }

  if (!$machineVersions.get()[row.id] || answeredTargets.get(row.id) !== target) {
    $machineVersions.setKey(row.id, { state: 'checking' })
  }

  // A request still out for where this row led before would coalesce with this one (same connection
  // and path) and answer for the old machine: let it land first.
  const probe = () =>
    probeMachineVersion(row.id, isCloudMachineRow(row), options).then(version => withUpdateBlocker(row, version))
  const pending = previous && previous.target !== target ? previous.settled.then(probe) : probe()

  probes.set(row.id, { generation, settled: pending.catch(() => undefined), target })
  const result = await pending

  // An answer for where the row led before an edit is not this machine's.
  if (!stillLeadsTo(row.id, target)) {
    return { state: 'unknown' }
  }

  if (probes.get(row.id)?.generation === generation) {
    publish(row, result, target, Boolean(options.interactive))
  }

  // The caller acts on this answer itself: a newer background probe may own the shared entry.
  const answer = answerFor(row, result, target)

  if (askedLocal && !namesVersion(answer)) {
    recheckLocalVersion(row)
  }

  return answer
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
  const answers = await Promise.all(rows.map(row => refreshMachineVersion(row, options)))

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
    // A new SSH connection may have attached to the host's gateway: ask that machine again.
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
  globalThis.clearTimeout(localRecheck)
}

export interface MachineBehind {
  current: null | string
  id: string
  label: string
  target: null | string
}

/** The machines an update is waiting on that the app can update (Hermes Cloud updates its own), but for one
 *  whose update did not start: that is not offered unasked. */
export const $machinesBehind = computed([$machineVersions, $connectionsRegistry], (versions, registry) =>
  (registry?.connections ?? []).flatMap((row): MachineBehind[] => {
    if (isAgentToolsOnlyConnection(row)) {
      return []
    }

    const version = versions[row.id]

    return version?.state === 'known' && version.behind && version.updatable && !version.failedStart
      ? [{ current: version.current, id: row.id, label: row.label, target: version.target }]
      : []
  })
)

export interface UpdateAllPlan {
  /** Every saved machine, with the version the dialog names for it. */
  rows: { connection: DesktopRegistryConnection; version: MachineVersion | undefined }[]
  /** The ones it updates: behind, and updatable from the app (never a Hermes Cloud one, an SSH
   *  one the updater refuses, or one whose update did not start last time). An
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
      version?.state === 'known' &&
      version.behind &&
      version.updatable &&
      !version.blocker &&
      !version.failedStart &&
      !isCloudMachineRow(connection)
        ? [connection]
        : []
    )
  }
}

/** The machines a bulk update could not check, and so leaves as they are (never a Hermes Cloud
 *  one: Cloud updates it). An empty run with any of these is not "everything is up to date". */
export function uncheckedMachines(plan: UpdateAllPlan): UpdateAllPlan['rows'] {
  return plan.rows.filter(
    ({ connection, version }) =>
      !isCloudMachineRow(connection) && (version?.state !== 'known' || (!version.checked && !version.cloud))
  )
}

export interface BlockedMachine {
  blocker: DesktopMachineUpdateBlocker
  connection: DesktopRegistryConnection
}

/** The machines a bulk update leaves out although they are behind: Desktop's SSH updater refuses
 *  them, so each has to be updated on the machine itself. */
export function blockedMachines(plan: UpdateAllPlan): BlockedMachine[] {
  return plan.rows.flatMap(({ connection, version }) =>
    version?.state === 'known' && version.behind && version.blocker ? [{ blocker: version.blocker, connection }] : []
  )
}
