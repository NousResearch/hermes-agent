/**
 * Machine-connection telemetry: how many connections this Desktop has saved and of which type,
 * which types it used, how connecting went, and the appearance in use each day. It rides the
 * shared-metrics opt-in (`$desktopMetricsGate`, desktop-metrics.ts): a day keeps only what bound
 * scopes contributed while their collection was on, and a scope reading or turning off drops
 * everything it contributed.
 *
 * Unlike the per-profile records in desktop-metrics.ts, this is ONE record per app
 * (localStorage `hermes.desktop.connection-metrics.v1`): the saved connections are a fact about this
 * Desktop, and reporting them through every connected backend would count one person once per
 * machine. Each finished UTC day is pinned to the first opted-in scope it is sent through and is
 * retried only there, even after that scope turns off (that backend's day latch makes a retry after a
 * lost reply a no-op), then dropped; unsent days expire after a week. Every change to the record
 * runs under one `navigator.locks` lock, so windows never overwrite each other's counts or purges. Connection ids stay in this record; only counts and
 * closed categories are sent, never a label, host, URL, user or key path.
 */

import type { SharedMetricsDesktopConnectionInventory, SharedMetricsDesktopConnectionsParams } from '@hermes/shared'

import type { DesktopConnectionKind, DesktopConnectionsRegistry } from '@/global'
import { readJson, readKey, writeJson } from '@/lib/storage'
import { isTimeoutError } from '@/lib/with-timeout'

import { $connectionsRegistry } from './connection-registry-state'
import { $portalDensity, PORTAL_DENSITIES, type PortalDensity } from './portal-density'
import { $portalSidebarStyle, PORTAL_SIDEBAR_STYLES, type PortalSidebarStyle } from './portal-sidebar-style'
import { $sessionListDensity, type SessionListDensity } from './session-list-density'
import type { SharedMetricsRequester } from './shared-metrics'
import { portalPresentation } from './shell-presentation'

export type ConnectionSwitchTrigger = 'launch' | 'switch'
export type ConnectionSwitchStage = 'failed_activate' | 'failed_dial' | 'failed_sign_in'
export type ConnectionSwitchOutcome = ConnectionSwitchStage | 'ok' | 'timed_out'

// The timestamp orders interactions across scopes and windows; it never leaves this record.
interface Appearance {
  at: number
  values: {
    portal_density: PortalDensity
    session_list_density: SessionListDensity
    shell: 'classic' | 'redesign'
    sidebar_style: PortalSidebarStyle
  }
}

interface ScopeDay {
  /** Local only. The permit follows a rename; a reused profile name gets a new one. */
  permit?: string
  appearance?: Appearance
  connections: string[]
  kinds: DesktopConnectionKind[]
  /** `kind|trigger|outcome` -> attempts. */
  switches: Record<string, number>
}

interface StoredRecord {
  days: Record<string, Record<string, ScopeDay>>
  /** day -> the scope it was first sent through. */
  sent: Record<string, string>
  v: 1
}

export const CONNECTION_METRICS_KEY = 'hermes.desktop.connection-metrics.v1'
const PENDING_DAYS_MAX = 7
const HELD_MAX = 50
const KINDS: readonly DesktopConnectionKind[] = ['cloud', 'local', 'remote', 'ssh']
const TRIGGERS: readonly ConnectionSwitchTrigger[] = ['launch', 'switch']
const OUTCOMES: readonly ConnectionSwitchOutcome[] = [
  'failed_activate',
  'failed_dial',
  'failed_sign_in',
  'ok',
  'timed_out'
]

/** The bound scope hash while its collection is on; null between scopes. */
let activeScope: string | null = null
/** With no scope on: `hold` = a new scope was published and its consent is not read yet, so an
 *  outcome waits for that read; `drop` = the bound scope is off, undecided or unreadable. */
let between: 'drop' | 'hold' = 'drop'
/** Repeated interactions with the same appearance cost no storage write. */
let lastNoted: { day: string; id: string; key: string; scope: string } | null = null
/** Outcomes noted while a published scope's consent is being read, with when they finished. */
let held: { at: number; key: string }[] = []
let flushing = false
/** The bound collector's consent permit (desktop-metrics): a window whose cached gate outlived a
 *  withdrawal elsewhere records nothing. */
type Permit = boolean | string
let permitted: () => Permit = () => true

function stillGranted(permit: Permit): boolean {
  return typeof permit === 'string' ? readKey(permit) === '1' : Boolean(permit && permitted())
}

/** This window's record changes, in order; `navigator.locks` orders them against other windows. */
let chain: Promise<void> = Promise.resolve()
const RECORD_LOCK = `${CONNECTION_METRICS_KEY}.write`

// A peer can supersede this window's sample (including a window-specific shell override).
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (lastNoted && (event.key === CONNECTION_METRICS_KEY || event.key === null)) {
      lastNoted.key = ''
    }
  })
}

function serialize(task: () => Promise<void> | void): Promise<void> {
  const locks = typeof navigator === 'undefined' ? undefined : navigator.locks
  const run = async () => {
    if (locks) {
      await locks.request(RECORD_LOCK, async () => task())
    } else {
      await task()
    }
  }
  const next = chain.then(run, run)

  chain = next.catch(() => undefined)

  return next
}

export function setConnectionMetricsPermit(permit: () => Permit): void {
  permitted = permit
}

function utcDay(now = Date.now()): string {
  return new Date(now).toISOString().slice(0, 10)
}

function isKind(value: unknown): value is DesktopConnectionKind {
  return typeof value === 'string' && (KINDS as readonly string[]).includes(value)
}

function isSwitchKey(key: string): boolean {
  const [kind, trigger, outcome] = key.split('|')

  return (
    isKind(kind) &&
    (TRIGGERS as readonly string[]).includes(trigger) &&
    (OUTCOMES as readonly string[]).includes(outcome)
  )
}

// Never spread arbitrary localStorage keys onto the wire. Older and switch-only days have no sample.
function readAppearance(sample?: Appearance): Appearance | undefined {
  if (!sample?.values || !Number.isFinite(sample.at)) {
    return undefined
  }

  const { portal_density, session_list_density, shell, sidebar_style } = sample.values

  if (
    !PORTAL_DENSITIES.includes(portal_density) ||
    !PORTAL_SIDEBAR_STYLES.includes(sidebar_style) ||
    !['compact', 'comfortable', 'detailed'].includes(session_list_density) ||
    (shell !== 'classic' && shell !== 'redesign')
  ) {
    return undefined
  }

  return { at: sample.at, values: { portal_density, session_list_density, shell, sidebar_style } }
}

function readScopeDay(raw: unknown): ScopeDay | null {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const entry = raw as Partial<ScopeDay>

  if (entry.permit !== undefined && (typeof entry.permit !== 'string' || !stillGranted(entry.permit))) {
    return null
  }

  const switches = Object.fromEntries(
    Object.entries(entry.switches ?? {}).filter(
      ([key, count]) => isSwitchKey(key) && typeof count === 'number' && count > 0
    )
  )

  return {
    appearance: readAppearance(entry.appearance),
    permit: entry.permit,
    connections: Array.isArray(entry.connections) ? entry.connections.filter(id => typeof id === 'string') : [],
    kinds: Array.isArray(entry.kinds) ? entry.kinds.filter(isKind) : [],
    switches
  }
}

function read(): StoredRecord {
  const raw = readJson<Partial<StoredRecord>>(CONNECTION_METRICS_KEY)
  const days: StoredRecord['days'] = {}

  for (const [day, scopes] of Object.entries(raw?.v === 1 && raw.days ? raw.days : {})) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || !scopes || typeof scopes !== 'object') {
      continue
    }

    for (const [scope, entry] of Object.entries(scopes)) {
      const parsed = readScopeDay(entry)

      if (parsed) {
        days[day] = { ...days[day], [scope]: parsed }
      }
    }
  }

  const sent = Object.fromEntries(
    Object.entries(raw?.v === 1 && raw.sent ? raw.sent : {}).filter(
      ([day, owner]) => day in days && typeof owner === 'string'
    )
  )

  return { days, sent, v: 1 }
}

function write(record: StoredRecord, now = Date.now()): void {
  const oldest = utcDay(now - PENDING_DAYS_MAX * 86_400_000)
  const days = Object.fromEntries(
    Object.entries(record.days).filter(([day, scopes]) => day >= oldest && Object.keys(scopes).length > 0)
  )
  const sent = Object.fromEntries(Object.entries(record.sent).filter(([day]) => day in days))

  writeJson(CONNECTION_METRICS_KEY, Object.keys(days).length > 0 ? { days, sent, v: 1 } : null)
}

function mutateScopeDay(scope: string, permit: Permit, update: (entry: ScopeDay) => void, now = Date.now()): void {
  const record = read()
  const day = utcDay(now)
  const previous = record.days[day]?.[scope]
  const token = typeof permit === 'string' ? permit : undefined
  const entry: ScopeDay =
    previous && (!previous.permit || previous.permit === token)
      ? previous
      : { connections: [], kinds: [], switches: {} }

  entry.permit = token

  update(entry)
  record.days[day] = { ...record.days[day], [scope]: entry }
  write(record, now)
}

function commit(scope: string, outcomes: readonly { at: number; key: string }[]): Promise<void> {
  if (outcomes.length === 0) {
    return Promise.resolve()
  }

  const permit = permitted()

  // Each outcome lands on the UTC day it finished, even when its scope's read came after midnight.
  return serialize(() => {
    if (!stillGranted(permit)) {
      return
    }

    for (const { at, key } of outcomes) {
      mutateScopeDay(
        scope,
        permit,
        entry => {
          entry.switches[key] = (entry.switches[key] ?? 0) + 1
        },
        at
      )
    }
  })
}

function connectionKind(connectionId: string): DesktopConnectionKind | null {
  const kind = $connectionsRegistry.get()?.connections.find(entry => entry.id === connectionId)?.kind

  return kind ?? (connectionId === 'local' ? 'local' : null)
}

/** The bound scope's collection is on: outcomes count under it, and those waiting for its read land. */
export function activateConnectionScope(scope: string): Promise<void> {
  if (!permitted()) {
    return Promise.resolve()
  }

  // A newly granted permit cannot reuse an interaction from a prior consent period.
  lastNoted = null
  activeScope = scope
  const waiting = held

  held = []

  return commit(scope, waiting)
}

/** The user worked in the bound scope while its collection is on: its connection was used today.
 *  `connectionId` '' or null is the local pool. */
export function noteConnectionInUse(scope: string, connectionId: string | null, now = Date.now()): Promise<void> {
  const permit = permitted()

  if (!permit) {
    return Promise.resolve()
  }

  const landed = activeScope === scope ? Promise.resolve() : activateConnectionScope(scope)
  const id = connectionId || 'local'
  const kind = connectionKind(id)
  // Snapshot the effective stores before waiting on another writer, not at next day's flush.
  const values: Appearance['values'] = {
    portal_density: $portalDensity.get(),
    session_list_density: $sessionListDensity.get(),
    shell: portalPresentation() ? 'redesign' : 'classic',
    sidebar_style: $portalSidebarStyle.get()
  }
  const day = utcDay(now)
  const key = `${scope}|${id}|${kind}|${day}|${JSON.stringify(values)}`

  if (key === lastNoted?.key) {
    return landed
  }

  lastNoted = { day, id, key, scope }

  return serialize(() => {
    if (!stillGranted(permit)) {
      return
    }

    mutateScopeDay(
      scope,
      permit,
      entry => {
        if (!entry.appearance || now >= entry.appearance.at) {
          entry.appearance = { at: now, values }
        }

        if (!entry.connections.includes(id)) {
          entry.connections.push(id)
        }

        if (kind && !entry.kinds.includes(kind)) {
          entry.kinds.push(kind)
        }
      },
      now
    )
  })
}

/** A picker commits after pointerdown/keydown. Refresh only this window's already sampled
 *  scope and day, through the same permit; a preference change never starts a day. */
export function refreshConnectionAppearance(now = Date.now()): void {
  if (lastNoted && activeScope === lastNoted.scope && lastNoted.day === utcDay(now)) {
    void noteConnectionInUse(lastNoted.scope, lastNoted.id, now)
  }
}

/** A new scope was published (`hold`: outcomes wait for its consent read), or the bound scope read
 *  off or undecided (`drop`: nothing is kept until a scope turns on). */
export function releaseConnectionScope(next: 'drop' | 'hold'): void {
  activeScope = null
  between = next
  lastNoted = null

  // Each publication starts a fresh queue: its consent cannot authorize the previous scope's outcomes.
  held = []
}

/** The published scope's consent read failed: nobody vouches for what waited on it. */
export function dropHeldConnectionOutcomes(): void {
  if (activeScope === null) {
    releaseConnectionScope('drop')
  }
}

/** One finished connect to a saved connection: the launch restore (`launch`) or a user switch. */
export function noteConnectionSwitch(
  kind: DesktopConnectionKind,
  launch: boolean,
  outcome: ConnectionSwitchOutcome,
  now = Date.now()
): void {
  try {
    const trigger: ConnectionSwitchTrigger = launch ? 'launch' : 'switch'
    const key = `${kind}|${trigger}|${outcome}`

    if (!isSwitchKey(key)) {
      return
    }

    if (activeScope) {
      if (permitted()) {
        void commit(activeScope, [{ at: now, key }])
      }
    } else if (between === 'hold') {
      held = [...held, { at: now, key }].slice(-HELD_MAX)
    }
  } catch {
    // Telemetry never surfaces.
  }
}

/** A connect that failed in `stage` (a timeout at any stage reads `timed_out`). A pick the user
 *  abandoned (aborted, not by a timeout) is not a failed connect and records nothing. */
export function noteConnectionSwitchFailure(
  kind: DesktopConnectionKind,
  launch: boolean,
  stage: ConnectionSwitchStage,
  error: unknown,
  aborted: boolean
): void {
  const timedOut = isTimeoutError(error)

  if (timedOut || !aborted) {
    noteConnectionSwitch(kind, launch, timedOut ? 'timed_out' : stage)
  }
}

/** A scope read or turned collection off, or its profile was deleted: drop what it contributed,
 *  and anything waiting for a scope. */
export function purgeConnectionMetrics(scope: string, withdrawn?: string): Promise<void> {
  const current = permitted()
  const replaced = withdrawn && typeof current === 'string' && current !== withdrawn

  lastNoted = null

  if (!replaced && (activeScope === scope || activeScope === null)) {
    releaseConnectionScope('drop')
  }

  // A day's first destination stays pinned even when it goes off: its backend may have recorded
  // the day already, so the rest of that day expires rather than reach a second backend.
  return serialize(() => {
    const record = read()

    for (const scopes of Object.values(record.days)) {
      // read() already discarded revoked permits under any name. Clear legacy
      // contributions by scope, but never delete a replacement cohort.
      if (!withdrawn || !scopes[scope]?.permit || scopes[scope].permit === withdrawn) {
        delete scopes[scope]
      }
    }

    write(record)
  })
}

/** A profile rename: its contribution moves with it, so turning the new name off still removes it. */
export function renameConnectionMetricsScope(from: string, to: string): Promise<void> {
  if (from === to) {
    return Promise.resolve()
  }

  lastNoted = null

  if (activeScope === from) {
    releaseConnectionScope('hold')
  }

  return serialize(() => {
    const record = read()

    for (const scopes of Object.values(record.days)) {
      const moved = scopes[from]

      if (moved) {
        // Frame migration retires any prior destination permit. Do not blend it
        // into the incoming profile, even if both were active on this day.
        if (moved.permit !== scopes[to]?.permit) {
          scopes[to] = moved
          delete scopes[from]
          continue
        }

        const into = scopes[to] ?? { connections: [], kinds: [], switches: {} }

        if (moved.appearance && (!into.appearance || moved.appearance.at > into.appearance.at)) {
          into.appearance = moved.appearance
        }

        moved.connections.forEach(id => into.connections.includes(id) || into.connections.push(id))
        moved.kinds.forEach(kind => into.kinds.includes(kind) || into.kinds.push(kind))

        for (const [key, count] of Object.entries(moved.switches)) {
          into.switches[key] = (into.switches[key] ?? 0) + count
        }

        scopes[to] = into
        delete scopes[from]
      }
    }

    for (const [day, owner] of Object.entries(record.sent)) {
      if (owner === from) {
        record.sent[day] = to
      }
    }

    write(record)
  })
}

/** Counts read from the saved registry when a day is reported (no label, host, URL or id). */
export function connectionInventory(registry: DesktopConnectionsRegistry): SharedMetricsDesktopConnectionInventory {
  const saved = (kind: DesktopConnectionKind) => registry.connections.filter(entry => entry.kind === kind)
  const remoteLike = [...saved('remote'), ...saved('cloud')]
  // Two saved connections reporting one backend install id are one machine.
  const backends = new Set(registry.connections.map(entry => entry.installId ?? `connection:${entry.id}`))
  const primary = registry.connections.find(entry => entry.id === registry.primary)?.kind

  return {
    access_headers: registry.connections.filter(entry => (entry.headerNames?.length ?? 0) > 0).length,
    cloud_manual: saved('cloud').filter(entry => !entry.autoDiscovered).length,
    cloud_synced: saved('cloud').filter(entry => entry.autoDiscovered).length,
    distinct_backends: backends.size,
    launch_mode:
      registry.launchMode === 'last-used' ? 'last_used' : registry.launchMode === 'primary' ? 'primary' : 'unknown',
    oauth_auth: remoteLike.filter(entry => entry.authMode === 'oauth').length,
    primary_kind: primary ?? 'unknown',
    saved_cloud: saved('cloud').length,
    saved_remote: saved('remote').length,
    saved_ssh: saved('ssh').length,
    token_auth: remoteLike.filter(entry => entry.authMode !== 'oauth').length
  }
}

function mergeDay(
  scopes: Record<string, ScopeDay>,
  registry: DesktopConnectionsRegistry
): Omit<SharedMetricsDesktopConnectionsParams, 'day'> {
  let latest: Appearance | undefined
  const connections = new Set<string>()
  const kinds = new Set<DesktopConnectionKind>()
  const switches: Record<string, number> = {}

  for (const entry of Object.values(scopes)) {
    if (entry.appearance && (!latest || entry.appearance.at > latest.at)) {
      latest = entry.appearance
    }

    entry.connections.forEach(id => connections.add(id))
    entry.kinds.forEach(kind => kinds.add(kind))

    for (const [key, count] of Object.entries(entry.switches)) {
      switches[key] = (switches[key] ?? 0) + count
    }
  }

  return {
    inventory: { ...connectionInventory(registry), ...latest?.values },
    used_count: connections.size,
    used_kinds: KINDS.filter(kind => kinds.has(kind)),
    switches: Object.entries(switches).map(([key, count]) => {
      const [kind, trigger, outcome] = key.split('|') as [
        DesktopConnectionKind,
        ConnectionSwitchTrigger,
        ConnectionSwitchOutcome
      ]

      return { count, kind, outcome, trigger }
    })
  }
}

// Check every contributor again after releasing the lock, not just the sending scope.
function readyReport(scopes: Record<string, ScopeDay>, params: SharedMetricsDesktopConnectionsParams) {
  const contributors = Object.values(scopes)

  return () => (contributors.every(entry => !entry.permit || stillGranted(entry.permit)) ? params : undefined)
}

// Older gateways refuse extra inventory fields before the handler runs. Keep their
// connection counts, but never retry an ambiguous network failure with a different payload.
async function sendConnectionReport(
  request: SharedMetricsRequester,
  params: SharedMetricsDesktopConnectionsParams,
  through: string,
  permit: Permit
) {
  try {
    return await request<{ recorded?: boolean }>('shared_metrics.desktop_connections', { ...params })
  } catch (error) {
    const refusal = error as { code?: number; data?: { reason?: string } } | null
    const invalid = refusal?.code === 4000 || (refusal?.code === 4001 && refusal.data?.reason === 'invalid_params')

    if (!invalid || !params.inventory?.sidebar_style) {
      throw error
    }

    // A scope may have withdrawn while the first request was in flight.
    const { day } = params
    const retry: { report?: ReturnType<typeof readyReport> } = {}

    // Queue behind pending purges and renames. Never hold the write lock over the network.
    await serialize(() => {
      const record = read()
      const scopes = record.days[day]
      const registry = $connectionsRegistry.get()

      if (registry && scopes && record.sent[day] === through) {
        retry.report = readyReport(scopes, {
          day,
          ...mergeDay(scopes, registry),
          inventory: connectionInventory(registry)
        })
      }
    })

    const legacy = retry.report?.()

    if (!legacy || !stillGranted(permit)) {
      return undefined
    }

    return request<{ recorded?: boolean }>('shared_metrics.desktop_connections', { ...legacy })
  }
}

async function sendFinishedDays(request: SharedMetricsRequester, through: string, now: number): Promise<void> {
  const registry = $connectionsRegistry.get()

  if (!registry) {
    return
  }

  const today = utcDay(now)
  const permit = permitted()

  for (const day of Object.keys(read().days)
    .filter(entry => entry < today)
    .sort()) {
    const claim: { report?: ReturnType<typeof readyReport> } = {}

    // Claim and acknowledge under the write lock; the request runs outside it, so no window's
    // counts, purges or renames wait on the network.
    await serialize(() => {
      const record = read()
      const scopes = record.days[day]

      // A day already sent elsewhere is retried only there: a second backend would count it again.
      if (!scopes || (record.sent[day] ?? through) !== through) {
        return
      }

      record.sent[day] = through
      write(record, now)
      claim.report = readyReport(scopes, { day, ...mergeDay(scopes, registry) })
    })

    const params = claim.report?.()

    if (!params || !stillGranted(permit)) {
      continue
    }

    const result = await sendConnectionReport(request, params, through, permit)

    if (result?.recorded !== true) {
      return
    }

    await serialize(() => {
      const record = read()

      delete record.days[day]
      delete record.sent[day]
      write(record, now)
    })
  }
}

/** Send every finished day through `request`, the opted-in backend of scope `through`. One window
 *  sends at a time. */
export async function flushConnectionDays(
  request: SharedMetricsRequester,
  through: string,
  now = Date.now()
): Promise<void> {
  if (flushing) {
    return
  }

  flushing = true

  try {
    const locks = typeof navigator === 'undefined' ? undefined : navigator.locks

    if (locks) {
      await locks.request(`${CONNECTION_METRICS_KEY}.flush`, { ifAvailable: true }, async lock => {
        if (lock) {
          await sendFinishedDays(request, through, now)
        }
      })
    } else {
      await sendFinishedDays(request, through, now)
    }
  } catch {
    // An older backend (no such method) or a flap: the day waits for the next attach.
  } finally {
    flushing = false
  }
}

/** Test-only: forget in-memory state (localStorage is the test's to clear). */
export function resetConnectionMetricsForTests(): void {
  activeScope = null
  between = 'drop'
  lastNoted = null
  held = []
  flushing = false
  permitted = () => true
  chain = Promise.resolve()
}
