/**
 * A bounded, per-(machine, profile) local paint cache for the sidebar's recent
 * session rows.
 *
 * The list itself is server truth (`/api/profiles/sessions/sidebar`), and this
 * cache is only the last painted page so a cold launch or a profile/machine
 * switch has rows on frame 1 instead of a skeleton that waits out the first
 * RPC. It is deliberately NOT another session store:
 *
 *  - Scoped in its own key by machine + profile, so a profile or gateway can
 *    never paint another's rows. A connection repoint changes the machine
 *    coordinate, not just the profile.
 *  - Bounded: at most {@link SIDEBAR_SNAPSHOT_MAX_ROWS} recent rows per scope
 *    and {@link SIDEBAR_SNAPSHOT_MAX_SCOPES} scopes total. localStorage stays
 *    small no matter how many sessions a profile holds.
 *  - Privacy-safe: only the lightweight row metadata the sidebar already
 *    renders is serialized. Message bodies (`preview`) and secrets never are.
 *  - Fail-closed: malformed JSON, an unknown schema version, or unavailable /
 *    full storage reads as "no snapshot" and never throws into the UI.
 *
 * Hydration only replaces rows when the list is empty or still showing this
 * module's own snapshot. Live rows are never replaced by a cached page, and
 * the first live refresh reconciles through the normal merge path, which keeps
 * pins/selection and drops rows the backend no longer lists.
 */

import { atom } from 'nanostores'

import type { HermesConnection } from '@/global'
import { readKey, writeKey } from '@/lib/storage'
import { $sessionListProfileScope, ALL_PROFILES, normalizeProfileKey } from '@/store/profile'
import { $connection, $sessions, setSessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

export const SIDEBAR_SNAPSHOT_VERSION = 1
export const SIDEBAR_SNAPSHOT_KEY_PREFIX = 'hermes.desktop.sidebar.snapshot.v1'
/** A scope keeps the most-recent page(s) only. The sidebar's own default page
 *  is 50 rows; 200 covers the filtered view without letting a long history
 *  serialize megabyte-sized blobs. */
export const SIDEBAR_SNAPSHOT_MAX_ROWS = 200
/** Distinct machine+profile scopes kept before the least-recently-written is
 *  evicted (with its storage key). */
export const SIDEBAR_SNAPSHOT_MAX_SCOPES = 8

const SIDEBAR_SNAPSHOT_INDEX_KEY = `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`
const PERSIST_DEBOUNCE_MS = 250

/** True when the painted rows came from this cache and the first live page for
 *  the same scope has not landed yet. Drives the sidebar's quiet busy state —
 *  never a skeleton, because rows are already on screen. */
export const $sidebarSnapshotRefreshing = atom(false)

interface SnapshotScope {
  machine: string
  profile: string
}

interface StoredSidebarSnapshot {
  v: number
  savedAt: number
  rows: unknown[]
}

interface SnapshotIndexEntry {
  key: string
  at: number
}

type PaintedSource = 'live' | 'none' | 'snapshot'

interface PaintedScope {
  key: null | string
  source: PaintedSource
}

let painted: PaintedScope = { key: null, source: 'none' }
let persistTimer: null | ReturnType<typeof setTimeout> = null
let bootInstalled = false
// The last resolved machine this window published. `$connection` goes null on
// a reconnect blip, and cold boot has no descriptor yet; keeping the observed
// coordinate means an empty atom is never read as "this is the local machine".
let observedMachine = 'local'
let connectionObserved = false

function observeConnection(): void {
  if ($connection.get()) {
    observedMachine = sidebarSnapshotMachineKey($connection.get())
    connectionObserved = true
  }
}

/** The machine coordinate a snapshot key is scoped to. A registry id alone is
 *  not enough: a Settings apply can re-point the same id at a different
 *  backend, so the resolved base URL rides along. Local keeps the bare
 *  coordinate every single-backend install already shares. */
export function sidebarSnapshotMachineKey(connection: HermesConnection | null | undefined): string {
  const connectionId = connection?.connectionId?.trim()

  if (connectionId && connectionId !== 'local') {
    return `registry:${encodeURIComponent(connectionId)}:${encodeURIComponent(connection.baseUrl ?? '')}`
  }

  if (connection?.mode === 'remote') {
    return `remote:${encodeURIComponent(connection.baseUrl ?? '')}`
  }

  return 'local'
}

function snapshotProfile(profileScope: string): string {
  return profileScope === ALL_PROFILES ? 'all' : normalizeProfileKey(profileScope)
}

/** Storage key for one machine+profile sidebar paint cache. The machine and
 *  profile are encoded separately so a profile name carrying `/`, `.` or a
 *  colon can neither collide with nor escape its scope. */
export function sidebarSnapshotScopeKey(machine: string, profileScope: string): string {
  // `|` as the delimiter: encodeURIComponent encodes it inside either part, so
  // a base URL or profile name can never split into another component.
  return `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.${encodeURIComponent(machine)}|${encodeURIComponent(
    snapshotProfile(profileScope)
  )}`
}

function scopeFromKey(key: string): SnapshotScope {
  const encoded = key.slice(SIDEBAR_SNAPSHOT_KEY_PREFIX.length + 1)
  const [machine = '', profile = 'default'] = encoded.split('|')

  try {
    return { machine: decodeURIComponent(machine), profile: decodeURIComponent(profile) }
  } catch {
    return { machine, profile }
  }
}

/** Scope for a list read that names `profileScope` (a backend profile or
 *  `all`) on the window's current connection. */
export function sidebarSnapshotScopeForProfile(
  profileScope: string,
  connection: HermesConnection | null = $connection.get()
): string {
  // A null descriptor is "not resolved yet", not "local": keying it as local
  // is how a remote window would hydrate (and later persist) the wrong
  // machine's rows before its descriptor lands.
  return sidebarSnapshotScopeKey(connection ? sidebarSnapshotMachineKey(connection) : observedMachine, profileScope)
}

/** Scope the sidebar is showing right now, for writes that happen outside a
 *  fetch (renames, optimistic removals). */
export function currentSidebarSnapshotScope(): string {
  return sidebarSnapshotScopeForProfile($sessionListProfileScope.get())
}

/** The row fields the sidebar paints. `preview` (message text) and everything
 *  not listed here is deliberately dropped before it reaches localStorage. */
const SNAPSHOT_ROW_FIELDS = [
  'title',
  'profile',
  'connection_id',
  'source',
  'is_default_profile',
  'started_at',
  'last_active',
  'ended_at',
  'message_count',
  'cwd',
  'git_branch',
  'git_repo_root',
  'pinned',
  'unread',
  'archived',
  'parent_session_id',
  '_reset_from',
  '_branched_from',
  '_lineage_root_id',
  '_lineage_ids',
  'continuation_kind',
  'is_active',
  'model',
  'input_tokens',
  'output_tokens',
  'actual_cost_usd',
  'estimated_cost_usd',
  'handoff_platform',
  'handoff_state',
  'tool_call_count',
  'scheduler_owned',
  'cron_execution_id'
] as const satisfies readonly (keyof SessionInfo)[]

function snapshotRow(row: SessionInfo): SessionInfo {
  const out = { id: row.id } as SessionInfo

  for (const field of SNAPSHOT_ROW_FIELDS) {
    if (row[field] !== undefined) {
      ;(out as unknown as Record<string, unknown>)[field] = row[field]
    }
  }

  // Shape completeness for consumers that read these without optional guards;
  // the message preview is NEVER persisted, so a cached row has no text to
  // leak and no stale body to display.
  out.preview = null

  return out
}

function recency(row: SessionInfo): number {
  return Math.max(row.last_active || 0, row.started_at || 0)
}

/** Most-recent rows first, capped. Duplicate ids (one session re-listed under
 *  a lineage tip) keep the newest occurrence. */
function boundedRows(rows: readonly SessionInfo[]): SessionInfo[] {
  const seen = new Set<string>()
  const unique: SessionInfo[] = []

  for (const row of [...rows].sort((a, b) => recency(b) - recency(a))) {
    if (!row.id || seen.has(row.id)) {
      continue
    }

    seen.add(row.id)
    unique.push(row)

    if (unique.length >= SIDEBAR_SNAPSHOT_MAX_ROWS) {
      break
    }
  }

  return unique
}

const number = (value: unknown, fallback = 0): number => (typeof value === 'number' && Number.isFinite(value) ? value : fallback)
const optionalNumber = (value: unknown): null | number => (typeof value === 'number' && Number.isFinite(value) ? value : null)
const optionalString = (value: unknown): null | string => (typeof value === 'string' ? value : null)

const stringList = (value: unknown): string[] | undefined =>
  Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === 'string') : undefined

/** Validate one stored row into a SessionInfo, or null when it cannot name a
 *  session. Unknown/missing optionals fall back rather than rejecting the
 *  whole cache — one bad entry must not block the other 199. */
function parseStoredRow(value: unknown): null | SessionInfo {
  if (!value || typeof value !== 'object') {
    return null
  }

  const row = value as Record<string, unknown>
  const id = typeof row.id === 'string' ? row.id.trim() : ''

  if (!id) {
    return null
  }

  const parsed: SessionInfo = {
    id,
    title: optionalString(row.title),
    profile: typeof row.profile === 'string' ? row.profile : undefined,
    connection_id: typeof row.connection_id === 'string' ? row.connection_id : undefined,
    source: optionalString(row.source),
    is_default_profile: typeof row.is_default_profile === 'boolean' ? row.is_default_profile : undefined,
    started_at: number(row.started_at),
    last_active: number(row.last_active),
    ended_at: optionalNumber(row.ended_at),
    message_count: number(row.message_count),
    cwd: optionalString(row.cwd),
    git_branch: optionalString(row.git_branch),
    git_repo_root: optionalString(row.git_repo_root),
    pinned: typeof row.pinned === 'boolean' ? row.pinned : undefined,
    unread: typeof row.unread === 'boolean' ? row.unread : undefined,
    archived: typeof row.archived === 'boolean' ? row.archived : undefined,
    parent_session_id: optionalString(row.parent_session_id),
    _reset_from: optionalString(row._reset_from),
    _branched_from: optionalString(row._branched_from),
    _lineage_root_id: optionalString(row._lineage_root_id),
    _lineage_ids: stringList(row._lineage_ids),
    continuation_kind: row.continuation_kind === 'compression' ? 'compression' : undefined,
    is_active: row.is_active === true,
    model: optionalString(row.model),
    input_tokens: number(row.input_tokens),
    output_tokens: number(row.output_tokens),
    actual_cost_usd: optionalNumber(row.actual_cost_usd),
    estimated_cost_usd: optionalNumber(row.estimated_cost_usd),
    handoff_platform: optionalString(row.handoff_platform),
    handoff_state: optionalString(row.handoff_state),
    tool_call_count: number(row.tool_call_count),
    scheduler_owned: typeof row.scheduler_owned === 'boolean' ? row.scheduler_owned : undefined,
    cron_execution_id: optionalString(row.cron_execution_id),
    preview: null
  }

  return parsed
}

/** Decode a raw stored value. Returns null for absence, malformed JSON, a
 *  different schema, or a non-array payload — "no usable cache". */
export function decodeSidebarSnapshot(raw: null | string): null | SessionInfo[] {
  if (raw === null) {
    return null
  }

  let parsed: unknown

  try {
    parsed = JSON.parse(raw)
  } catch {
    return null
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null
  }

  const stored = parsed as Partial<StoredSidebarSnapshot>

  if (stored.v !== SIDEBAR_SNAPSHOT_VERSION || !Array.isArray(stored.rows)) {
    return null
  }

  return stored.rows.slice(0, SIDEBAR_SNAPSHOT_MAX_ROWS).flatMap(row => {
    const parsedRow = parseStoredRow(row)

    return parsedRow ? [parsedRow] : []
  })
}

function readIndex(): SnapshotIndexEntry[] {
  const raw = readKey(SIDEBAR_SNAPSHOT_INDEX_KEY)

  if (raw === null) {
    return []
  }

  try {
    const parsed = JSON.parse(raw) as unknown

    if (!Array.isArray(parsed)) {
      return []
    }

    return parsed.flatMap(entry => {
      if (!entry || typeof entry !== 'object') {
        return []
      }

      const { key, at } = entry as Partial<SnapshotIndexEntry>

      return typeof key === 'string' && key && typeof at === 'number' && Number.isFinite(at) ? [{ key, at }] : []
    })
  } catch {
    return []
  }
}

function writeIndex(entries: SnapshotIndexEntry[]): void {
  writeKey(SIDEBAR_SNAPSHOT_INDEX_KEY, JSON.stringify(entries))
}

/** Record `key` as freshly written, evicting the oldest scopes (and deleting
 *  their keys) past the cap. A corrupt index is replaced, not trusted. */
function touchIndex(key: string, at: number): void {
  const entries = readIndex().filter(entry => entry.key !== key)
  entries.push({ key, at })

  if (entries.length > SIDEBAR_SNAPSHOT_MAX_SCOPES) {
    entries.sort((a, b) => a.at - b.at)

    while (entries.length > SIDEBAR_SNAPSHOT_MAX_SCOPES) {
      const evicted = entries.shift()

      if (evicted) {
        writeKey(evicted.key, null)
      }
    }
  }

  writeIndex(entries)
}

function removeFromIndex(key: string): void {
  const entries = readIndex()

  if (!entries.some(entry => entry.key === key)) {
    return
  }

  writeIndex(entries.filter(entry => entry.key !== key))
}

/** Read a scope's cached rows. Null means absent, unreadable, or corrupt; an
 *  empty array means a stored page had no usable rows. Both paint nothing. */
export function readSidebarSnapshot(scopeKey: string): null | SessionInfo[] {
  const rows = decodeSidebarSnapshot(readKey(scopeKey))

  return rows
}

/** Persist the last painted page for `scopeKey`. An empty list is an explicit
 *  "this scope has no sessions" and REMOVES the cached page, so a deleted or
 *  archived-to-nothing sidebar cannot resurrect from localStorage. */
export function saveSidebarSnapshot(scopeKey: string, rows: readonly SessionInfo[]): void {
  const bounded = boundedRows(rows)

  if (bounded.length === 0) {
    writeKey(scopeKey, null)
    removeFromIndex(scopeKey)

    return
  }

  const payload: StoredSidebarSnapshot = {
    v: SIDEBAR_SNAPSHOT_VERSION,
    savedAt: Date.now(),
    rows: bounded.map(snapshotRow)
  }

  let encoded: string

  try {
    encoded = JSON.stringify(payload)
  } catch {
    return
  }

  try {
    writeKey(scopeKey, encoded)
    touchIndex(scopeKey, payload.savedAt)
  } catch {
    // writeKey already swallows quota/permission errors. This guards a future
    // change to that contract: the sidebar must keep working without a cache.
  }
}

/** Paint the cached page for `scopeKey` when the list is empty (or still this
 *  module's own snapshot) and mark the sidebar as quietly refreshing. Never
 *  replaces live rows. Returns the number of rows painted. */
export function hydrateSidebarSnapshot(scopeKey: string): number {
  const rows = readSidebarSnapshot(scopeKey)
  const current = $sessions.get()

  if (painted.source === 'live' && painted.key === scopeKey && current.length > 0) {
    return current.length
  }

  // Live rows for another scope are still real data for this window; a
  // context switch wipes them explicitly (gateway switch), and blanking a
  // populated list here would show two skeletons instead of one. Only a
  // snapshot we painted can be swapped wholesale.
  if (current.length > 0 && painted.source !== 'snapshot') {
    return current.length
  }

  if (!rows || rows.length === 0) {
    $sidebarSnapshotRefreshing.set(false)

    if (painted.source === 'snapshot') {
      setSessions([])
      painted = { key: null, source: 'none' }
    }

    return 0
  }

  setSessions(rows)
  painted = { key: scopeKey, source: 'snapshot' }
  $sidebarSnapshotRefreshing.set(true)

  return rows.length
}

/** Follow the window's (machine, profile) coordinate. On a machine change the
 *  previous machine's snapshot — never live rows — is dropped before the new
 *  scope hydrates, so a cold launch on a remote gateway cannot paint this
 *  machine's cached chats. A same-machine profile/scope change keeps live rows
 *  (the agents view is a filter, not another backend). */
export function ensureSidebarSnapshotForScope(scopeKey: string): void {
  if (painted.key === scopeKey && $sessions.get().length > 0) {
    return
  }

  const machineChanged = painted.key !== null && scopeFromKey(painted.key).machine !== scopeFromKey(scopeKey).machine

  if (machineChanged) {
    if (painted.source !== 'none') {
      setSessions([])
    }

    painted = { key: null, source: 'none' }
    $sidebarSnapshotRefreshing.set(false)
  } else if (painted.source === 'live' && $sessions.get().length > 0) {
    // Same machine: the live page is still authoritative for this window.
    return
  } else if (painted.source !== 'none') {
    // Same scope emptied by a wipe (reconnect), or a snapshot for another
    // profile on the same machine: drop it before repainting from cache.
    setSessions([])
    painted = { key: null, source: 'none' }
  }

  hydrateSidebarSnapshot(scopeKey)
}

/** Record that the first live page for `scopeKey` landed. This is the cache
 *  write: the reconciled list (pins/selection preserved, removed rows gone)
 *  replaces the snapshot, and an explicitly empty page removes it. */
/** Carry a missing reconciler result through to the current list rather than
 *  erasing the cache on a caller bug. */
export function markSidebarSnapshotLive(scopeKey: string, rows: null | readonly SessionInfo[]): void {
  painted = { key: scopeKey, source: 'live' }
  $sidebarSnapshotRefreshing.set(false)
  saveSidebarSnapshot(scopeKey, rows ?? $sessions.get())
}

/** Finish a refresh that painted from the cache, including failures: the
 *  quiet busy state must not outlive the request that started it. */
export function finishSidebarSnapshotRefresh(scopeKey: string): void {
  if (painted.key === scopeKey && painted.source === 'snapshot') {
    $sidebarSnapshotRefreshing.set(false)
  }
}

function scheduleSnapshotPersist(): void {
  if (persistTimer !== null) {
    clearTimeout(persistTimer)
  }

  persistTimer = setTimeout(() => {
    persistTimer = null

    const rows = $sessions.get()

    // Empty lists are only authoritative when a live page says so (handled by
    // markSidebarSnapshotLive). A wipe/switch in progress must not erase a
    // valid cache for the scope being left.
    if (rows.length === 0 || painted.key === null) {
      return
    }

    if (painted.key !== currentSidebarSnapshotScope()) {
      return
    }

    saveSidebarSnapshot(painted.key, rows)
  }, PERSIST_DEBOUNCE_MS)
}

/** Install cold-boot hydration + scope tracking. Idempotent; called once from
 *  the renderer entry so the first render already has rows. Tests call the
 *  explicit hydrate/ensure functions instead. */
export function installSidebarSnapshotBoot(): void {
  if (bootInstalled) {
    return
  }

  bootInstalled = true

  // Only a resolved descriptor names a machine. Local cold boot publishes one
  // within the same frame as the first paint; hydrating before that would paint
  // the local cache into a window that is actually about to restore a remote
  // gateway.
  observeConnection()

  if (connectionObserved) {
    hydrateSidebarSnapshot(currentSidebarSnapshotScope())
  }

  $connection.subscribe(() => {
    const hadConnection = connectionObserved

    observeConnection()

    if (connectionObserved && (!hadConnection || $connection.get())) {
      ensureSidebarSnapshotForScope(currentSidebarSnapshotScope())
    }
  })
  $sessionListProfileScope.subscribe(() => {
    if (connectionObserved) {
      ensureSidebarSnapshotForScope(currentSidebarSnapshotScope())
    }
  })
  // Renames, optimistic removals and activity bumps mutate $sessions directly;
  // the debounce coalesces a burst of per-turn updates into one write.
  $sessions.subscribe(() => scheduleSnapshotPersist())
}

/** Test-only: reset module bookkeeping without touching storage. */
export function _resetSidebarSnapshotForTests(): void {
  if (persistTimer !== null) {
    clearTimeout(persistTimer)
    persistTimer = null
  }

  painted = { key: null, source: 'none' }
  observedMachine = 'local'
  connectionObserved = false
  $sidebarSnapshotRefreshing.set(false)
}
