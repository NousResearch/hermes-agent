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
import { sshAgentKey, sshTargetKey } from '@/lib/connection-scoped'
import { readKey, writeKey } from '@/lib/storage'
import { clearClosedErrors } from '@/store/closed-errors'
import { $sessionListProfileScope, ALL_PROFILES, normalizeProfileKey } from '@/store/profile'
import {
  $connection,
  $sessions,
  $unlistedSessionOwnerRows,
  listedTurnRunning,
  preTurnActivity,
  replyActivity,
  sessionPinId,
  setSessions,
  setSessionsLoading
} from '@/store/session'
import { primaryConnectionId } from '@/store/session-copy'
import { $ownedSessionStatus, $sessionDotStateById, hasLiveTurn } from '@/store/session-dot-state'
import { $sessionTiles } from '@/store/session-states'
import { ownerUnreadId } from '@/store/session-unread'
import { rowsToSave } from '@/store/sidebar-draft-rows'
import { launchesOnThisMachine } from '@/store/windows'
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

// Store listeners run during setSessions, before the refresh state changes. Keep
// provenance on the row through local spreads, but out of JSON and live pages.
const snapshotSource = Symbol('sidebarSnapshot')

export function isSidebarSnapshotRow(row: SessionInfo): boolean {
  return snapshotSource in row
}

/** Tag a display-only cached row so listeners (pin sync, deletion checks) treat it as provisional. */
export function markSidebarSnapshotRow<T extends SessionInfo>(row: T): T {
  return { ...row, [snapshotSource]: true }
}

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
let persistTimer: number | undefined
let bootInstalled = false
// Serialized `rows` payload last persisted (or hydrated) per scope so unchanged
// periodic sidebar refreshes skip rewriting ~240 KB + the scope index into LevelDB.
const lastSavedRowsByScope = new Map<string, string>()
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
 *  backend, so the endpoint rides along. For SSH that is the host, not the
 *  base URL: the tunnel's loopback port changes every launch, and a cache
 *  keyed on it never paints a relaunch (HADESK-478). The configured SSH
 *  port does ride along (`sshTargetKey`). Local keeps the bare
 *  coordinate every single-backend install already shares. */
export function sidebarSnapshotMachineKey(connection: HermesConnection | null | undefined): string {
  const connectionId = connection?.connectionId?.trim()

  if (connection && connectionId && connectionId !== 'local') {
    const endpoint = connection.remoteKind === 'ssh' ? `ssh:${sshTargetKey(connection)}` : (connection.baseUrl ?? '')

    return `registry:${encodeURIComponent(connectionId)}:${encodeURIComponent(endpoint)}`
  }

  if (connection?.mode === 'remote') {
    const agent = connection.remoteKind === 'ssh' ? sshAgentKey(connection) : ''
    const endpoint = agent ? `ssh:${agent}` : (connection.baseUrl ?? '')

    return `remote:${encodeURIComponent(endpoint)}`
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
): null | string {
  // A null descriptor is "not resolved yet", not "local": keying it as local
  // is how a remote window would hydrate (and later persist) the wrong
  // machine's rows before its descriptor lands. Until this window has EVER
  // observed a descriptor there is no machine coordinate to key under, so the
  // cache is a no-op rather than a guessed local scope.
  if (!connection && !connectionObserved) {
    return null
  }

  return sidebarSnapshotScopeKey(connection ? sidebarSnapshotMachineKey(connection) : observedMachine, profileScope)
}

/** Scope the sidebar is showing right now, for writes that happen outside a
 *  fetch (renames, optimistic removals). */
export function currentSidebarSnapshotScope(): null | string {
  return sidebarSnapshotScopeForProfile($sessionListProfileScope.get())
}

/** The row fields the sidebar paints. `preview` (message text) and everything
 *  not listed here is deliberately dropped before it reaches localStorage. */
const SNAPSHOT_ROW_FIELDS = [
  'title',
  'title_source',
  'profile',
  'connection_id',
  'source',
  'is_default_profile',
  'started_at',
  'last_active',
  'last_completed_at',
  'ended_at',
  'message_count',
  'cwd',
  'git_branch',
  'git_repo_root',
  'project_id',
  'pinned',
  'unread',
  'archived',
  'parent_session_id',
  '_reset_from',
  '_branched_from',
  '_voice_chat',
  'fork_after_row_id',
  'first_branch_message',
  '_lineage_root_id',
  '_lineage_ids',
  'continuation_kind',
  'is_active',
  'model',
  'input_tokens',
  'output_tokens',
  'actual_cost_usd',
  'estimated_cost_usd',
  'created_source',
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

function snapshotIdentity(row: SessionInfo, id = row.id) {
  return JSON.stringify([row.connection_id?.trim() || 'local', normalizeProfileKey(row.profile), id])
}

/** Most-recent rows first, capped. Duplicate rows (one session re-listed under
 *  a lineage tip) keep the newest occurrence. Identity is composite: two
 *  gateways (or profiles) can serve the same bare session id, and dropping one
 *  of them would silently lose a machine's chat. */
function boundedRows(rows: readonly SessionInfo[]): SessionInfo[] {
  const seen = new Set<string>()
  const unique: SessionInfo[] = []

  for (const row of [...rows].sort((a, b) => recency(b) - recency(a))) {
    if (!row.id || seen.has(snapshotIdentity(row))) {
      continue
    }

    seen.add(snapshotIdentity(row))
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
const optionalTitleSource = (value: unknown): SessionInfo['title_source'] =>
  value === 'user' || value === 'llm' || value === 'derived' ? value : undefined
const optionalNonNegativeInt = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined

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
    title_source: optionalTitleSource(row.title_source),
    profile: typeof row.profile === 'string' ? row.profile : undefined,
    connection_id: typeof row.connection_id === 'string' ? row.connection_id : undefined,
    source: optionalString(row.source),
    is_default_profile: typeof row.is_default_profile === 'boolean' ? row.is_default_profile : undefined,
    started_at: number(row.started_at),
    last_active: number(row.last_active),
    last_completed_at: row.last_completed_at === undefined ? undefined : optionalNumber(row.last_completed_at),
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
    ...(row._voice_chat === true && { _voice_chat: true }),
    fork_after_row_id: optionalNonNegativeInt(row.fork_after_row_id),
    first_branch_message: typeof row.first_branch_message === 'string' ? row.first_branch_message : undefined,
    _lineage_root_id: optionalString(row._lineage_root_id),
    _lineage_ids: stringList(row._lineage_ids),
    continuation_kind: row.continuation_kind === 'compression' ? 'compression' : undefined,
    // A restarted window has no live turn, so a cached "active" badge is
    // always stale: never paint one until the live page says otherwise.
    is_active: false,
    model: optionalString(row.model),
    input_tokens: number(row.input_tokens),
    output_tokens: number(row.output_tokens),
    actual_cost_usd: optionalNumber(row.actual_cost_usd),
    estimated_cost_usd: optionalNumber(row.estimated_cost_usd),
    created_source: optionalString(row.created_source),
    handoff_platform: optionalString(row.handoff_platform),
    handoff_state: optionalString(row.handoff_state),
    tool_call_count: number(row.tool_call_count),
    scheduler_owned: typeof row.scheduler_owned === 'boolean' ? row.scheduler_owned : undefined,
    cron_execution_id: optionalString(row.cron_execution_id),
    preview: null
  }

  // `project_id` is tri-state: `null` means "infer from the folder", `''` is
  // explicitly detached, a string is an explicit project, and absence means an
  // older backend without the column. Keep absence absent (never coerce it to
  // null) so cached rows group exactly like the live page and the project
  // backend-support probe is not falsely poisoned on cold launch.
  if (Object.hasOwn(row, 'project_id') && (row.project_id === null || typeof row.project_id === 'string')) {
    parsed.project_id = row.project_id
  }

  return parsed
}

/** Decode a raw stored value. Returns null for absence, malformed JSON, a
 *  different schema, or a non-array payload — "no usable cache". */
function decodeStoredSnapshot(raw: null | string): null | { rows: SessionInfo[]; rowsJson: string } {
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

  const bounded = stored.rows.slice(0, SIDEBAR_SNAPSHOT_MAX_ROWS)
  const rows = bounded.flatMap(row => {
    const parsedRow = parseStoredRow(row)

    return parsedRow ? [parsedRow] : []
  })

  return { rows, rowsJson: JSON.stringify(bounded) }
}

export function decodeSidebarSnapshot(raw: null | string): null | SessionInfo[] {
  return decodeStoredSnapshot(raw)?.rows ?? null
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

function writeIndex(entries: SnapshotIndexEntry[]): boolean {
  return writeKey(SIDEBAR_SNAPSHOT_INDEX_KEY, JSON.stringify(entries))
}

function isNewestInIndex(key: string): boolean {
  const entries = readIndex()

  return entries.length > 0 && entries.reduce((a, b) => (b.at >= a.at ? b : a)).key === key
}

/** Record `key` as freshly written, evicting the oldest scopes (and deleting
 *  their keys) past the cap. A corrupt index is replaced, not trusted. */
function touchIndex(key: string, at: number, baseEntries: SnapshotIndexEntry[] = readIndex()): boolean {
  const entries = baseEntries.filter(entry => entry.key !== key)
  entries.push({ key, at })

  if (entries.length > SIDEBAR_SNAPSHOT_MAX_SCOPES) {
    entries.sort((a, b) => a.at - b.at)

    while (entries.length > SIDEBAR_SNAPSHOT_MAX_SCOPES) {
      const evicted = entries.shift()

      if (evicted) {
        lastSavedRowsByScope.delete(evicted.key)
        writeKey(evicted.key, null)
      }
    }
  }

  return writeIndex(entries) && entries.some(entry => entry.key === key)
}

/** Evict oldest cached scopes one at a time when a write hits quota, stopping
 *  immediately if deletion itself fails (e.g. read-only storage). */
function writeWithQuotaRecovery(scopeKey: string, encoded: string, savedAt: number): boolean {
  if (writeKey(scopeKey, encoded)) {
    return touchIndex(scopeKey, savedAt)
  }

  const remaining = readIndex().sort((a, b) => a.at - b.at)
  let indexDirty = false

  for (let i = 0; i < remaining.length; ) {
    const candidate = remaining[i]

    if (!candidate || candidate.key === scopeKey) {
      i += 1
      continue
    }

    if (!writeKey(candidate.key, null)) {
      break
    }

    remaining.splice(i, 1)
    lastSavedRowsByScope.delete(candidate.key)
    indexDirty = true

    if (writeKey(scopeKey, encoded)) {
      return touchIndex(scopeKey, savedAt, remaining)
    }
  }

  if (indexDirty) {
    writeIndex(remaining)
  }

  return false
}

/** Drop memoized rows for scopes the newest index no longer lists. A second
 *  window can replace the shared index from a stale read without touching this
 *  window's page key, so the memo must not suppress the identical refresh that
 *  would put the page back under eviction. */
function invalidateUnindexedMemos(): void {
  const indexed = new Set(readIndex().map(entry => entry.key))

  for (const key of lastSavedRowsByScope.keys()) {
    if (!indexed.has(key)) {
      lastSavedRowsByScope.delete(key)
    }
  }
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

/** A legacy gateway cannot reconstruct a finished time on cold open. Keep the
 *  pre-turn position in the existing scoped snapshot, never the live status. */
function snapshotRows(scope: string, rows: SessionInfo[]) {
  const owned = $ownedSessionStatus.get()
  const dots = $sessionDotStateById.get()
  const legacyTurn = (row: SessionInfo) => {
    if (row.last_completed_at !== undefined) {
      return false
    }
    const status = owned[ownerUnreadId(row.id, normalizeProfileKey(row.profile), row.connection_id || 'local')]
    const live = status ?? (owned[row.id] === undefined ? dots[row.id] : 'idle')
    return listedTurnRunning(row) || hasLiveTurn(live)
  }
  if (!rows.some(legacyTurn)) {
    return rows.map(snapshotRow)
  }

  const key = (row: SessionInfo) => snapshotIdentity(row, sessionPinId(row))
  const previous = new Map(readSidebarSnapshot(scope)?.map(row => [key(row), replyActivity(row)]))
  return rows.map(row => {
    const saved = snapshotRow(row)
    if (legacyTurn(row)) {
      saved.last_active = preTurnActivity(row, previous.get(key(row)) ?? row.started_at)
    }
    return saved
  })
}

/** Persist the last painted page for `scopeKey`. An empty list is an explicit
 *  "this scope has no sessions" and REMOVES the cached page, so a deleted or
 *  archived-to-nothing sidebar cannot resurrect from localStorage. */
export function saveSidebarSnapshot(scopeKey: string, rows: readonly SessionInfo[]): void {
  const bounded = boundedRows(rows)

  if (bounded.length === 0) {
    lastSavedRowsByScope.delete(scopeKey)
    writeKey(scopeKey, null)
    removeFromIndex(scopeKey)

    return
  }

  let rowsJson: string

  try {
    rowsJson = JSON.stringify(snapshotRows(scopeKey, bounded))
  } catch {
    return
  }

  if (lastSavedRowsByScope.get(scopeKey) === rowsJson) {
    // The rows are already stored; still mark the scope as recently used, or a scope the user
    // keeps open but whose chats did not change would be the first one evicted.
    if (!isNewestInIndex(scopeKey)) {
      touchIndex(scopeKey, Date.now())
    }

    return
  }

  const savedAt = Date.now()
  const encoded = `{"v":${SIDEBAR_SNAPSHOT_VERSION},"savedAt":${savedAt},"rows":${rowsJson}}`
  lastSavedRowsByScope.delete(scopeKey)

  try {
    if (writeWithQuotaRecovery(scopeKey, encoded, savedAt)) {
      lastSavedRowsByScope.set(scopeKey, rowsJson)
    }
  } catch {
    // writeKey already swallows quota/permission errors. This guards a future
    // change to that contract: the sidebar must keep working without a cache.
  }
}

/** A row of a saved page with its machine named: the page's own machine is left out there. */
function onPage(scopeKey: string, row: SessionInfo): SessionInfo {
  const { machine } = scopeFromKey(scopeKey)
  const [kind, id = ''] = machine.split(':')
  // A remote the registry does not name is the window's primary only while that has no name either.
  const unnamed = kind === 'remote' && !primaryConnectionId()

  return row.connection_id || unnamed
    ? row
    : { ...row, connection_id: kind === 'registry' ? decodeURIComponent(id) : machine }
}

/** Take a chat out of every saved page. Only the scope on screen is rewritten as its list changes, so
 *  the next launch or machine switch would paint a removed chat from another scope's page. */
export function dropSidebarSnapshotRows(ids: readonly string[], removed: (row: SessionInfo) => boolean): void {
  for (const { key } of readIndex()) {
    const raw = readKey(key)

    if (!raw || !ids.some(id => raw.includes(JSON.stringify(id)))) {
      continue
    }

    const rows = decodeSidebarSnapshot(raw) ?? []
    const kept = rows.filter(row => !removed(onPage(key, row)))

    if (kept.length !== rows.length) {
      saveSidebarSnapshot(key, kept)
    }
  }
}

/** Paint the cached page for `scopeKey` when the list is empty (or still this
 *  module's own snapshot) and mark the sidebar as quietly refreshing. Never
 *  replaces live rows. Returns the number of rows painted. */
export function hydrateSidebarSnapshot(scopeKey: string): number {
  const decoded = decodeStoredSnapshot(readKey(scopeKey))
  const rows = decoded?.rows ?? null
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

  if (decoded && readIndex().some(entry => entry.key === scopeKey)) {
    lastSavedRowsByScope.set(scopeKey, decoded.rowsJson)
  }

  setSessions(rows.map(row => ({ ...row, [snapshotSource]: true })))
  painted = { key: scopeKey, source: 'snapshot' }
  $sidebarSnapshotRefreshing.set(true)

  return rows.length
}

/** True while `scopeKey`'s rows on screen came from the cache and no live page
 *  has landed yet. Callers must treat that list as provisional: rows may be
 *  stale, so it must not seed carry-forward/reconciliation survivors. */
export function isSidebarSnapshotPainted(scopeKey: string): boolean {
  return painted.source === 'snapshot' && painted.key === scopeKey
}

/** True once a live page (populated or explicitly empty) has already settled for
 *  `scopeKey`, so subsequent background refreshes do not re-raise loading skeletons. */
export function isSidebarSnapshotLive(scopeKey: string): boolean {
  return painted.source === 'live' && painted.key === scopeKey
}

/** Whether the list on screen is a gateway's answer yet, for whichever scope it shows. */
export function isSidebarListLive(): boolean {
  return painted.source === 'live'
}

/** Reset painted live/snapshot provenance when a gateway switch wipes the sidebar
 *  lists so the incoming gateway's initial refresh raises skeletons cleanly. */
export function resetSidebarSnapshotLiveState(): void {
  cancelSnapshotPersist()
  painted = { key: null, source: 'none' }
  $sidebarSnapshotRefreshing.set(false)
}

/** Follow the window's (machine, profile) coordinate. On a machine change the
 *  previous machine's cache is dropped before the new scope hydrates, so a
 *  cold launch on a remote gateway cannot paint this machine's cached chats.
 *  Rows are only removed once the target scope's snapshot can repaint them (or
 *  they are this module's own unverified cache): wiping live rows with nothing
 *  to paint flashes "No sessions" before the live refresh even starts. A
 *  same-machine profile/scope change keeps live rows (the agents view is a
 *  filter, not another backend). */
export function ensureSidebarSnapshotForScope(scopeKey: string): void {
  if (painted.key === scopeKey && (painted.source === 'live' || $sessions.get().length > 0)) {
    return
  }

  const machineChanged = painted.key !== null && scopeFromKey(painted.key).machine !== scopeFromKey(scopeKey).machine

  if (machineChanged) {
    // A pending persist belongs to the machine (and rows) being left.
    cancelSnapshotPersist()
    const cached = readSidebarSnapshot(scopeKey)
    const hasCached = Boolean(cached && cached.length > 0)

    if (hasCached || painted.source === 'snapshot' || $sessions.get().length === 0) {
      setSessions([])
    }

    if (!hasCached && $sessions.get().length === 0) {
      // Nothing to paint and no live page yet: hold the skeleton instead of
      // rendering "No sessions" for a machine we have not fetched yet.
      setSessionsLoading(true)
    }

    painted = { key: null, source: 'none' }
    $sidebarSnapshotRefreshing.set(false)
  } else if (painted.source === 'live' && $sessions.get().length > 0) {
    // Same machine: the live page is still authoritative for this window.
    return
  } else if (painted.source !== 'none') {
    // Same scope emptied by a wipe (reconnect), or a snapshot for another
    // profile on the same machine: drop it before repainting from cache.
    cancelSnapshotPersist()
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
  // A debounce queued against the previous painted list must not overwrite the
  // authoritative page this call is writing.
  cancelSnapshotPersist()
  painted = { key: scopeKey, source: 'live' }
  $sidebarSnapshotRefreshing.set(false)
  saveSidebarSnapshot(scopeKey, rowsToSave(rows ?? $sessions.get()))
}

/** Finish a refresh that painted from the cache, including failures: the
 *  quiet busy state must not outlive the request that started it. */
export function finishSidebarSnapshotRefresh(scopeKey: string): void {
  if (painted.key === scopeKey && painted.source === 'snapshot') {
    $sidebarSnapshotRefreshing.set(false)
  }
}

function cancelSnapshotPersist(): void {
  clearTimeout(persistTimer)
  persistTimer = undefined
}

/** Remove every cached sidebar page (and their index). Sign-out is the one
 *  event that invalidates all of this window's (machine, profile) caches: the
 *  next account's launch must not paint the previous account's chats. */
export function clearAllSidebarSnapshots(): void {
  // Every sign-out and account change comes through here, also those that stay on the page.
  clearClosedErrors()
  cancelSnapshotPersist()
  lastSavedRowsByScope.clear()
  painted = { key: null, source: 'none' }
  $sidebarSnapshotRefreshing.set(false)
  const keys = new Set(readIndex().map(entry => entry.key))

  // Also sweep keys the index lost (a crash between save and touchIndex, or an
  // older build), so no orphaned page survives the sign-out.
  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)

      if (key?.startsWith(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.`)) {
        keys.add(key)
      }
    }
  } catch {
    // Storage unavailable: the indexed keys below are still best-effort.
  }

  for (const key of keys) {
    writeKey(key, null)
  }
}

function scheduleSnapshotPersist(): void {
  // Only a live page may be persisted: a snapshot is an older copy of the
  // cache, and a wipe in progress must never rewrite the scope being left.
  if (painted.source !== 'live') {
    return
  }

  clearTimeout(persistTimer)

  persistTimer = window.setTimeout(() => {
    persistTimer = undefined

    const rows = rowsToSave($sessions.get())

    // The scope (or provenance) may have moved during the debounce.
    if (painted.source !== 'live' || rows.length === 0 || painted.key === null) {
      return
    }

    if (painted.key !== currentSidebarSnapshotScope()) {
      return
    }

    saveSidebarSnapshot(painted.key, rows)
  }, PERSIST_DEBOUNCE_MS)
}

/** The window opens on this machine, and on the scope the list starts with: another
 *  profile's launch waits for its descriptor instead of painting this one's rows first. */
function launchesOnLocalScope(): boolean {
  const profile = window.hermesDesktop?.localProfile

  return (
    launchesOnThisMachine() && [ALL_PROFILES, normalizeProfileKey(profile)].includes($sessionListProfileScope.get())
  )
}

/** Install cold-boot hydration + scope tracking. Idempotent; called once from
 *  the renderer entry so the first render already has rows. Tests call the
 *  explicit hydrate/ensure functions instead. */
export function installSidebarSnapshotBoot(): void {
  if (bootInstalled) {
    return
  }

  bootInstalled = true

  // Only a resolved descriptor names a machine, or the main process, which says at
  // launch when that machine is this one (a gateway that has to start publishes no
  // descriptor for seconds). Anything else would paint the local cache into a window
  // that is actually about to restore a remote gateway.
  observeConnection()
  connectionObserved ||= launchesOnLocalScope()

  if (connectionObserved) {
    const scope = currentSidebarSnapshotScope()

    if (scope) {
      hydrateSidebarSnapshot(scope)
    }
  }

  $connection.subscribe(() => {
    const hadConnection = connectionObserved

    observeConnection()

    if (connectionObserved && (!hadConnection || $connection.get())) {
      const scope = currentSidebarSnapshotScope()

      if (scope) {
        ensureSidebarSnapshotForScope(scope)
      }
    }
  })
  $sessionListProfileScope.subscribe(() => {
    const scope = currentSidebarSnapshotScope()

    if (connectionObserved && scope) {
      ensureSidebarSnapshotForScope(scope)
    }
  })
  // Another window writing, removing or clearing a snapshot invalidates this
  // window's dedup cache so the next local change persists cleanly.
  if (typeof window !== 'undefined') {
    window.addEventListener('storage', event => {
      if (event.key === null) {
        lastSavedRowsByScope.clear()
      } else if (event.key.startsWith(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.`)) {
        lastSavedRowsByScope.delete(event.key)

        if (event.key === SIDEBAR_SNAPSHOT_INDEX_KEY) {
          invalidateUnindexedMemos()
        }
      }
    })
  }

  // Renames, optimistic removals and activity bumps mutate $sessions directly;
  // the debounce coalesces a burst of per-turn updates into one write.
  $sessions.subscribe(() => scheduleSnapshotPersist())
  // Opening or closing an unsent chat's tab changes the list on screen without touching $sessions.
  $unlistedSessionOwnerRows.listen(() => scheduleSnapshotPersist())
  $sessionTiles.listen(() => scheduleSnapshotPersist())
}

/** Test-only: reset module bookkeeping without touching storage. */
export function _resetSidebarSnapshotForTests(): void {
  cancelSnapshotPersist()
  lastSavedRowsByScope.clear()

  painted = { key: null, source: 'none' }
  observedMachine = 'local'
  connectionObserved = false
  $sidebarSnapshotRefreshing.set(false)
}
