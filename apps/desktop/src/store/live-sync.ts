import type {
  ProfileSessionsChangePayload,
  ProjectsChangedPayload,
  SessionsChangedPayload
} from '@hermes/shared'
import { atom } from 'nanostores'

// Event-driven "backend data changed" signals — the workspace-events twin for
// gateway-side state. The change watcher in tui_gateway broadcasts
// `pet.changed` / `cron.changed` / `sessions.changed` / `projects.changed` when
// its on-disk signatures move (see server._broadcast_watched_changes), the
// gateway-event lifecycle handler routes them here, and the surfaces that used
// to poll subscribe to these ticks and refresh — scoped to the affected
// (connection, profile, session_id) when the backend supplies S5 metadata, and
// falling back to a full refresh on legacy empty `{}` payloads, sequence gaps,
// or backend restarts.
//
// `$changeEventsAvailable` is the compat gate: gateway.ready advertises
// `change_events: true` on backends that broadcast. Consumers keep their old
// polls as SLOW backstops when it's true and at the legacy cadence when it's
// false (an older backend), so nothing goes dark mid-upgrade.

export const $changeEventsAvailable = atom(false)

export const $cronChangeTick = atom(0)
export const $sessionsChangeTick = atom(0)
export const $platformsChangeTick = atom(0)
export const $projectsChangeTick = atom(0)
export const $pairingChangeTick = atom(0)

/** `pet.info.meta`-shaped payload carried on `pet.changed` — lets the pet skip
 *  the heavy sprite refetch when the broadcast already says enabled=false. */
export interface PetChangeMeta {
  enabled: boolean
  slug?: string
  displayName?: string
  scale?: number
  spritesheetRevision?: string
}

export const $petChange = atom<{ meta?: PetChangeMeta; tick: number }>({ tick: 0 })

/** `setup.ready` — the boot bootstrap (free-tier identity + provider resolution)
 *  finished, so inference readiness and the free-tier verdict may have just
 *  changed. One-shot: the status snapshot re-reads both legs once instead of
 *  waiting for its next ambient tick. */
export const $setupReadyTick = atom(0)

/** Monotonic clock for "how fresh is this backend boot?" — bumped on every
 *  `setup.ready` from the active source and on every gateway switch/wipe, so
 *  onboarding can tell a round that answered inside the boot window (secrets
 *  may still be hydrating; a `runtime_check` ok:false is not yet evidence)
 *  from a steady-state one. Kept here, beside the tick, so both come from the
 *  same lifecycle seam. */
export const $gatewayBootGeneration = atom(0)

/** When the active source's socket last said `gateway.ready` (the backend dispatches requests from
 *  then on); null before the first. The onboarding due check counts its way-out budget from it. */
export const $gatewayReadyAt = atom<null | number>(null)

/** Socket origin attached by the Desktop lifecycle handler when routing a change notice. */
export interface ChangeNoticeOrigin {
  connectionId?: null | string
  replayEpoch?: null | string
}

/** Normalized per-profile session delta after sequence-gap / restart evaluation. */
export interface ProfileSessionsChangeNotice {
  deletedIds?: string[]
  fullRefresh: boolean
  profile: string
  seq?: number
  sessionIds?: string[]
  treeChanged: boolean
}

/** Scoped `sessions.changed` metadata paired with `$sessionsChangeTick`. */
export interface SessionsChangeNotice {
  broadcastId?: string
  changes: null | ProfileSessionsChangeNotice[]
  connectionId: null | string
  fullRefresh: boolean
  profiles: null | string[]
  replayEpoch?: string
  tick: number
}

/** Scoped `projects.changed` metadata paired with `$projectsChangeTick`. */
export interface ProjectsChangeNotice {
  broadcastId?: string
  connectionId: null | string
  fullRefresh: boolean
  profiles: null | string[]
  profileSeqs?: Record<string, number>
  replayEpoch?: string
  tick: number
}

export interface MergedOwnerSessionsDelta {
  connectionId: null | string
  deletedIds: Set<string>
  fullRefresh: boolean
  profile: string
  sessionIds: Set<string>
  treeChanged: boolean
}

export interface MergedSessionsChangeBatch {
  byOwner: Map<string, MergedOwnerSessionsDelta>
  unscoped: boolean
  unscopedConnections: Set<null | string>
}

export const $sessionsChangeNotice = atom<null | SessionsChangeNotice>(null)
export const $projectsChangeNotice = atom<null | ProjectsChangeNotice>(null)

const SEEN_BROADCAST_IDS_MAX = 256
const seenBroadcastIds = new Set<string>()

interface SeqWatermark {
  epoch?: string
  needsFullRefresh?: boolean
  seq: number
}

const sessionsSeqByOwner = new Map<string, SeqWatermark>()
const projectsSeqByOwner = new Map<string, SeqWatermark>()
const connectionEpochByConn = new Map<string, string>()

/** Canonical connection key for change notices: `'local'`, `''`, `null`, `undefined` share `null`. */
export function normalizeChangeConnectionId(connectionId: null | string | undefined): null | string {
  const trimmed = String(connectionId ?? '').trim()

  return !trimmed || trimmed === 'local' ? null : trimmed
}

/** Canonical profile key for change notices (matches `store/profile.ts` without a circular import). */
export function normalizeChangeProfile(profile: null | string | undefined): string {
  return String(profile ?? '').trim().toLowerCase() || 'default'
}

export function changeNoticeOwnerKey(connectionId: null | string | undefined, profile: string): string {
  return JSON.stringify([normalizeChangeConnectionId(connectionId), normalizeChangeProfile(profile)])
}

export function changeNoticeConnectionMatches(
  noticeConnectionId: null | string | undefined,
  targetConnectionId: null | string | undefined
): boolean {
  return normalizeChangeConnectionId(noticeConnectionId) === normalizeChangeConnectionId(targetConnectionId)
}

function isLegacyUnscopedNotice(notice: { connectionId: null | string; profiles: null | string[] }): boolean {
  return notice.connectionId === null && notice.profiles === null
}

function rememberBroadcastId(
  kind: 'projects' | 'sessions',
  connectionId: null | string,
  broadcastId: string | undefined
): boolean {
  if (!broadcastId) {
    return true
  }

  const key = `${kind}\u0000${connectionId ?? ''}\u0000${broadcastId}`

  if (seenBroadcastIds.has(key)) {
    return false
  }

  seenBroadcastIds.add(key)

  if (seenBroadcastIds.size > SEEN_BROADCAST_IDS_MAX) {
    const oldest = seenBroadcastIds.values().next().value

    if (oldest !== undefined) {
      seenBroadcastIds.delete(oldest)
    }
  }

  return true
}

function evaluateProfileSeq(
  table: Map<string, SeqWatermark>,
  key: string,
  seq: number | undefined,
  epoch: string | undefined
): { forceFullRefresh: boolean; stale: boolean } {
  if (typeof seq !== 'number' || !Number.isFinite(seq) || seq <= 0) {
    return { forceFullRefresh: false, stale: false }
  }

  const prev = table.get(key)

  if (!prev) {
    table.set(key, { ...(epoch ? { epoch } : {}), seq })

    return { forceFullRefresh: false, stale: false }
  }

  const epochChanged = Boolean(epoch && prev.epoch && epoch !== prev.epoch)

  if (epochChanged || prev.needsFullRefresh) {
    table.set(key, { ...(epoch ? { epoch } : {}), seq })

    return { forceFullRefresh: true, stale: false }
  }

  if (seq === prev.seq + 1) {
    table.set(key, { ...(epoch ? { epoch } : {}), seq })

    return { forceFullRefresh: false, stale: false }
  }

  if (seq > prev.seq + 1) {
    // Sequence gap: at least one broadcast was missed — force a full profile refresh.
    table.set(key, { ...(epoch ? { epoch } : {}), seq })

    return { forceFullRefresh: true, stale: false }
  }

  // seq <= prev.seq: stale duplicate on the same epoch, or restart without epoch info.
  if (epoch && prev.epoch === epoch) {
    return { forceFullRefresh: false, stale: true }
  }

  table.set(key, { ...(epoch ? { epoch } : {}), seq })

  return { forceFullRefresh: true, stale: false }
}

function cleanStringList(values: unknown): string[] | undefined {
  if (!Array.isArray(values)) {
    return undefined
  }

  const out = [...new Set(values.filter((v): v is string => typeof v === 'string' && v.trim().length > 0))]

  return out.length > 0 ? out : undefined
}

function normalizeRawProfileChanges(
  rawChanges: readonly ProfileSessionsChangePayload[],
  connectionId: null | string,
  epoch: string | undefined,
  topLevelFullRefresh: boolean
): { admitted: ProfileSessionsChangeNotice[]; allStale: boolean } {
  const admitted: ProfileSessionsChangeNotice[] = []
  let sawEntry = false

  for (const raw of rawChanges) {
    if (!raw || typeof raw.profile !== 'string' || !raw.profile.trim()) {
      continue
    }

    sawEntry = true
    const profile = normalizeChangeProfile(raw.profile)
    const key = changeNoticeOwnerKey(connectionId, profile)
    const seqVerdict = evaluateProfileSeq(sessionsSeqByOwner, key, raw.seq, epoch)

    if (seqVerdict.stale) {
      continue
    }

    const sessionIds = cleanStringList(raw.session_ids)
    const deletedIds = cleanStringList(raw.deleted_ids)
    const fullRefresh = Boolean(
      topLevelFullRefresh || raw.full_refresh || seqVerdict.forceFullRefresh || (!sessionIds && !deletedIds)
    )
    const treeChanged = Boolean(fullRefresh || raw.tree_changed || deletedIds?.length)

    admitted.push({
      ...(deletedIds && !fullRefresh ? { deletedIds } : {}),
      fullRefresh,
      profile,
      ...(typeof raw.seq === 'number' ? { seq: raw.seq } : {}),
      ...(sessionIds && !fullRefresh ? { sessionIds } : {}),
      treeChanged
    })
  }

  return { admitted, allStale: sawEntry && admitted.length === 0 }
}

export function noteGatewayReady(): void {
  $gatewayReadyAt.set(Date.now())
}

/** Observe a connection's `gateway.ready` epoch: when a backend restarts with a new
 *  `replay_epoch`, mark any previously tracked profiles on that connection to perform
 *  a full refresh on their next notice and reset stale sequence watermarks. */
export function noteChangeNoticeConnectionReady(
  connectionId: null | string | undefined,
  replayEpoch?: null | string
): void {
  const epoch = String(replayEpoch ?? '').trim()

  if (!epoch) {
    return
  }

  const connKey = normalizeChangeConnectionId(connectionId) ?? ''
  const previous = connectionEpochByConn.get(connKey)
  connectionEpochByConn.set(connKey, epoch)

  if (!previous || previous === epoch) {
    return
  }

  const prefix = JSON.stringify([normalizeChangeConnectionId(connectionId), '']).slice(0, -3)

  for (const table of [sessionsSeqByOwner, projectsSeqByOwner]) {
    for (const [key, mark] of table.entries()) {
      if (key.startsWith(prefix)) {
        table.set(key, { ...mark, epoch, needsFullRefresh: true, seq: 0 })
      }
    }
  }
}

export function setChangeEventsAvailable(available: boolean): void {
  $changeEventsAvailable.set(available)
}

export function notifyPetChanged(meta?: PetChangeMeta): void {
  $petChange.set({ meta, tick: $petChange.get().tick + 1 })
}

export function notifyCronChanged(): void {
  $cronChangeTick.set($cronChangeTick.get() + 1)
}

export function notifySessionsChanged(
  payload?: null | SessionsChangedPayload,
  origin?: ChangeNoticeOrigin
): void {
  const connectionId = normalizeChangeConnectionId(origin?.connectionId)
  const replayEpoch = String(origin?.replayEpoch ?? '').trim() || undefined
  const broadcastId = typeof payload?.broadcast_id === 'string' && payload.broadcast_id.trim()
    ? payload.broadcast_id.trim()
    : undefined

  if (!rememberBroadcastId('sessions', connectionId, broadcastId)) {
    return
  }

  const rawChanges = Array.isArray(payload?.changes) ? payload.changes : null
  const rawProfiles = cleanStringList(payload?.profiles)
  const topFullRefresh = Boolean(payload?.full_refresh)

  let changes: null | ProfileSessionsChangeNotice[] = null
  let profiles: null | string[] = rawProfiles ? rawProfiles.map(normalizeChangeProfile) : null
  let fullRefresh = topFullRefresh

  if (rawChanges && rawChanges.length > 0) {
    const evaluated = normalizeRawProfileChanges(rawChanges, connectionId, replayEpoch, topFullRefresh)

    if (evaluated.allStale) {
      return
    }

    changes = evaluated.admitted
    profiles = [...new Set(changes.map(entry => entry.profile))]
    fullRefresh = changes.some(entry => entry.fullRefresh)
  } else if (profiles && profiles.length > 0) {
    // Scoped profile-only notice (no row deltas) -> full refresh for those profiles only.
    fullRefresh = true
    changes = profiles.map(profile => ({
      fullRefresh: true,
      profile,
      treeChanged: true
    }))
  } else {
    // Legacy empty `{}` or unscoped notice.
    fullRefresh = true
    profiles = null
    changes = null
  }

  const tick = $sessionsChangeTick.get() + 1
  $sessionsChangeNotice.set({
    ...(broadcastId ? { broadcastId } : {}),
    changes,
    connectionId,
    fullRefresh,
    profiles,
    ...(replayEpoch ? { replayEpoch } : {}),
    tick
  })
  $sessionsChangeTick.set(tick)
}

export function notifyPlatformsChanged(): void {
  $platformsChangeTick.set($platformsChangeTick.get() + 1)
}

function admitProjectProfileSeqs(
  profiles: readonly string[],
  rawSeqs: Record<string, number>,
  connectionId: null | string,
  replayEpoch: string | undefined
): { activeProfiles: string[]; profileSeqs: Record<string, number> } {
  const activeProfiles: string[] = []
  const profileSeqs: Record<string, number> = {}

  for (const profile of profiles) {
    const seq = rawSeqs[profile]
    const verdict = evaluateProfileSeq(projectsSeqByOwner, changeNoticeOwnerKey(connectionId, profile), seq, replayEpoch)

    if (!verdict.stale) {
      activeProfiles.push(profile)

      if (typeof seq === 'number') {
        profileSeqs[profile] = seq
      }
    }
  }

  return { activeProfiles, profileSeqs }
}

export function notifyProjectsChanged(
  payload?: null | ProjectsChangedPayload,
  origin?: ChangeNoticeOrigin
): void {
  const connectionId = normalizeChangeConnectionId(origin?.connectionId)
  const replayEpoch = String(origin?.replayEpoch ?? '').trim() || undefined
  const broadcastId =
    typeof payload?.broadcast_id === 'string' && payload.broadcast_id.trim()
      ? payload.broadcast_id.trim()
      : undefined

  if (!rememberBroadcastId('projects', connectionId, broadcastId)) {
    return
  }

  const rawProfiles = cleanStringList(payload?.profiles)
  let profiles = rawProfiles ? rawProfiles.map(normalizeChangeProfile) : null
  const rawSeqs = payload?.profile_seqs && typeof payload.profile_seqs === 'object' ? payload.profile_seqs : undefined
  let profileSeqs: Record<string, number> | undefined

  if (profiles && rawSeqs) {
    const admitted = admitProjectProfileSeqs(profiles, rawSeqs, connectionId, replayEpoch)

    if (admitted.activeProfiles.length === 0) {
      return
    }

    profiles = admitted.activeProfiles
    profileSeqs = admitted.profileSeqs
  }

  const tick = $projectsChangeTick.get() + 1
  $projectsChangeNotice.set({
    ...(broadcastId ? { broadcastId } : {}),
    connectionId,
    fullRefresh: true,
    profiles,
    ...(profileSeqs ? { profileSeqs } : {}),
    ...(replayEpoch ? { replayEpoch } : {}),
    tick
  })
  $projectsChangeTick.set(tick)
}

export function notifyPairingChanged(): void {
  $pairingChangeTick.set($pairingChangeTick.get() + 1)
}

export function notifySetupReady(): void {
  $setupReadyTick.set($setupReadyTick.get() + 1)
  $gatewayBootGeneration.set($gatewayBootGeneration.get() + 1)
}

/** Return the scoped `sessions.changed` notice for `tick`, or a legacy unscoped fallback
 *  when a caller/test bumped `$sessionsChangeTick` directly without metadata. */
export function sessionsChangeNoticeForTick(tick: number): SessionsChangeNotice {
  const current = $sessionsChangeNotice.get()

  if (current && current.tick === tick) {
    return current
  }

  return {
    changes: null,
    connectionId: null,
    fullRefresh: true,
    profiles: null,
    tick
  }
}

/** Return the scoped `projects.changed` notice for `tick`, or a legacy unscoped fallback. */
export function projectsChangeNoticeForTick(tick: number): ProjectsChangeNotice {
  const current = $projectsChangeNotice.get()

  if (current && current.tick === tick) {
    return current
  }

  return {
    connectionId: null,
    fullRefresh: true,
    profiles: null,
    tick
  }
}

/** True when a `sessions.changed` notice applies to `(connectionId, profile)` (`profile === 'all'` matches any profile on that connection). */
export function sessionsNoticeMatchesOwner(
  notice: SessionsChangeNotice,
  connectionId: null | string | undefined,
  profile: string
): boolean {
  if (isLegacyUnscopedNotice(notice)) {
    return true
  }

  if (!changeNoticeConnectionMatches(notice.connectionId, connectionId)) {
    return false
  }

  if (notice.profiles === null) {
    return true
  }

  if (profile === 'all' || profile === '__all__') {
    return notice.profiles.length > 0
  }

  const target = normalizeChangeProfile(profile)

  return notice.profiles.includes(target)
}

/** True when a `projects.changed` notice applies to `(connectionId, profile)`. */
export function projectsNoticeMatchesOwner(
  notice: ProjectsChangeNotice,
  connectionId: null | string | undefined,
  profile: string
): boolean {
  if (isLegacyUnscopedNotice(notice)) {
    return true
  }

  if (!changeNoticeConnectionMatches(notice.connectionId, connectionId)) {
    return false
  }

  if (notice.profiles === null) {
    return true
  }

  if (profile === 'all' || profile === '__all__') {
    return notice.profiles.length > 0
  }

  const target = normalizeChangeProfile(profile)

  return notice.profiles.includes(target)
}

export function createSessionsChangeBatch(): MergedSessionsChangeBatch {
  return { byOwner: new Map(), unscoped: false, unscopedConnections: new Set() }
}

/** Fold one `sessions.changed` notice into a coalesced batch so nothing is lost across
 *  trailing-edge throttles or typing deferrals. */
export function mergeSessionsChangeBatch(batch: MergedSessionsChangeBatch, notice: SessionsChangeNotice): void {
  if (isLegacyUnscopedNotice(notice)) {
    batch.unscoped = true

    return
  }

  if (notice.profiles === null || !notice.changes) {
    batch.unscopedConnections.add(notice.connectionId)

    return
  }

  for (const change of notice.changes) {
    const key = changeNoticeOwnerKey(notice.connectionId, change.profile)
    const existing = batch.byOwner.get(key) ?? {
      connectionId: notice.connectionId,
      deletedIds: new Set<string>(),
      fullRefresh: false,
      profile: change.profile,
      sessionIds: new Set<string>(),
      treeChanged: false
    }

    if (change.fullRefresh) {
      existing.fullRefresh = true
      existing.treeChanged = true
      existing.sessionIds.clear()
      existing.deletedIds.clear()
    } else if (!existing.fullRefresh) {
      for (const id of change.sessionIds ?? []) {
        existing.deletedIds.delete(id)
        existing.sessionIds.add(id)
      }

      for (const id of change.deletedIds ?? []) {
        existing.sessionIds.delete(id)
        existing.deletedIds.add(id)
      }
    }

    if (change.treeChanged) {
      existing.treeChanged = true
    }

    batch.byOwner.set(key, existing)
  }
}

export type DeltaWriteTarget = 'archived' | 'cron' | 'messaging' | 'portalProjects' | 'projectTree' | 'recents'

export interface DeltaRefreshCommit {
  connectionId?: null | string
  coveredSessionKeys?: readonly string[]
  excludedConnections?: readonly string[]
  excludedProfiles?: readonly string[]
  excludedSessionKeys?: readonly string[]
  kind: 'all' | 'connection' | 'owner'
  profile?: string
  projectId?: string
  startedAt: number
  target: DeltaWriteTarget
}

interface StoredDeltaRefreshCommit {
  connKey: null | string
  coveredSessionKeys: Set<string>
  excludedConnections: Set<null | string>
  excludedProfiles: Set<string>
  excludedSessionKeys: Set<string>
  kind: 'all' | 'connection' | 'owner'
  profile: string
  startedAt: number
}

interface CarriedSessionWatermark {
  connKey: null | string
  profile: string
  watermark: number
}

interface TargetRefreshWatermarks {
  carriedSessionMax: Map<string, CarriedSessionWatermark>
  connMax: Map<null | string, number>
  exclusionCommits: StoredDeltaRefreshCommit[]
  globalMax: number
  ownerMax: Map<string, number>
  ownerProjectMax: Map<string, number>
}

const MAX_EXCLUSION_COMMITS_PER_TARGET = 64
let deltaFenceClock = 0
const activeDeltaReadTicks = new Set<number>()

export function deltaSessionExclusionKey(
  owner: { connectionId?: null | string; profile?: null | string },
  sessionId: string
): string {
  return `${changeNoticeOwnerKey(owner.connectionId ?? null, owner.profile ?? 'default')}\u0000${sessionId}`
}

function parseDeltaSessionExclusionOwner(key: string): { connKey: null | string; profile: string } | null {
  const sep = key.indexOf('\u0000')

  if (sep <= 0) {
    return null
  }

  try {
    const parsed = JSON.parse(key.slice(0, sep)) as [null | string, string]

    if (!Array.isArray(parsed) || parsed.length !== 2) {
      return null
    }

    return {
      connKey: normalizeChangeConnectionId(parsed[0]),
      profile: normalizeChangeProfile(parsed[1])
    }
  } catch {
    return null
  }
}

function createTargetWatermarks(): TargetRefreshWatermarks {
  return {
    carriedSessionMax: new Map(),
    connMax: new Map(),
    exclusionCommits: [],
    globalMax: 0,
    ownerMax: new Map(),
    ownerProjectMax: new Map()
  }
}

const refreshWatermarksByTarget: Record<DeltaWriteTarget, TargetRefreshWatermarks> = {
  archived: createTargetWatermarks(),
  cron: createTargetWatermarks(),
  messaging: createTargetWatermarks(),
  portalProjects: createTargetWatermarks(),
  projectTree: createTargetWatermarks(),
  recents: createTargetWatermarks()
}

function ownerProjectWatermarkKey(ownerKey: string, projectId: string): string {
  return `${ownerKey}\u0000${projectId}`
}

function bumpMax(map: Map<string, number>, key: string, value: number): void {
  if (value > (map.get(key) ?? 0)) {
    map.set(key, value)
  }
}

function baseWatermarkForOwner(
  bucket: TargetRefreshWatermarks,
  connKey: null | string,
  profile: string
): number {
  const ownerKey = changeNoticeOwnerKey(connKey, profile)

  return Math.max(bucket.globalMax, bucket.connMax.get(connKey) ?? 0, bucket.ownerMax.get(ownerKey) ?? 0)
}

function ownerWithinCommitScope(
  kind: 'all' | 'connection' | 'owner',
  commitConnKey: null | string,
  commitProfile: string,
  ownerConn: null | string,
  ownerProfile: string
): boolean {
  if (kind === 'all') {
    return true
  }

  if (commitConnKey !== ownerConn) {
    return false
  }

  return kind === 'connection' || commitProfile === ownerProfile
}

function maxExclusionCommitWatermark(
  bucket: TargetRefreshWatermarks,
  connKey: null | string,
  profile: string,
  sessionKey: string
): number {
  let max = 0

  for (const commit of bucket.exclusionCommits) {
    if (commit.startedAt > max && exclusionCommitCoversOwner(commit, connKey, profile, sessionKey)) {
      max = commit.startedAt
    }
  }

  return max
}

function applySessionExclusionWatermark(
  bucket: TargetRefreshWatermarks,
  kind: 'all' | 'connection' | 'owner',
  connKey: null | string,
  profile: string,
  startedAt: number,
  excludedSessionKeys: ReadonlySet<string>
): void {
  // 1. Freeze each newly excluded session at its pre-commit covering watermark
  //    (including any earlier partial-exclusion commit that covered it).
  for (const key of excludedSessionKeys) {
    if (bucket.carriedSessionMax.has(key)) {
      continue
    }

    const parsed = parseDeltaSessionExclusionOwner(key)

    if (!parsed || !ownerWithinCommitScope(kind, connKey, profile, parsed.connKey, parsed.profile)) {
      continue
    }

    const preCommitWm = Math.max(
      baseWatermarkForOwner(bucket, parsed.connKey, parsed.profile),
      maxExclusionCommitWatermark(bucket, parsed.connKey, parsed.profile, key)
    )

    if (startedAt > preCommitWm) {
      bucket.carriedSessionMax.set(key, {
        connKey: parsed.connKey,
        profile: parsed.profile,
        watermark: preCommitWm
      })
    }
  }

  // 2. Promote or clear previously carried sessions that this commit covered.
  for (const [key, entry] of bucket.carriedSessionMax.entries()) {
    if (excludedSessionKeys.has(key)) {
      continue
    }

    if (!ownerWithinCommitScope(kind, connKey, profile, entry.connKey, entry.profile)) {
      continue
    }

    const baseWm = baseWatermarkForOwner(bucket, entry.connKey, entry.profile)

    if (startedAt >= baseWm) {
      bucket.carriedSessionMax.delete(key)
    } else if (startedAt > entry.watermark) {
      entry.watermark = startedAt
    }
  }

  // 3. Advance the base scope watermark. Only drop partial commits that are
  //    strictly dominated by THIS exclusion-free commit's own `startedAt`.
  if (kind === 'all') {
    if (startedAt > bucket.globalMax) {
      bucket.globalMax = startedAt
    }

    if (excludedSessionKeys.size === 0) {
      bucket.exclusionCommits = bucket.exclusionCommits.filter(entry => entry.startedAt > startedAt)
    }
  } else if (kind === 'connection') {
    if (startedAt > (bucket.connMax.get(connKey) ?? 0)) {
      bucket.connMax.set(connKey, startedAt)
    }
  } else {
    bumpMax(bucket.ownerMax, changeNoticeOwnerKey(connKey, profile), startedAt)
  }
}

function pruneExclusionCommits(bucket: TargetRefreshWatermarks): void {
  if (bucket.exclusionCommits.length <= MAX_EXCLUSION_COMMITS_PER_TARGET) {
    return
  }

  if (activeDeltaReadTicks.size > 0) {
    let minActive = Number.POSITIVE_INFINITY

    for (const tick of activeDeltaReadTicks) {
      if (tick < minActive) {
        minActive = tick
      }
    }

    bucket.exclusionCommits = bucket.exclusionCommits.filter(entry => entry.startedAt > minActive)

    return
  }

  bucket.exclusionCommits.shift()
}

/** Monotonic logical clock shared between delta GET starts and authoritative refresh
 *  starts so each target slice can fence only delta GETs older than a refresh whose
 *  committed response actually covered that owner. */
export function nextDeltaFenceTick(): number {
  deltaFenceClock += 1

  return deltaFenceClock
}

/** Register an in-flight delta read so rare partial-exclusion commits cannot be
 *  pruned while this read is still awaiting its response. */
export function beginDeltaFenceRead(): number {
  const tick = nextDeltaFenceTick()
  activeDeltaReadTicks.add(tick)

  return tick
}

export function endDeltaFenceRead(tick: number): void {
  activeDeltaReadTicks.delete(tick)
}

/** Record that an authoritative refresh started at `commit.startedAt` committed fresh
 *  data for `commit.target` covering the specified scope (minus any uncovered connections,
 *  failed profiles, or carried-forward sessions). */
export function recordDeltaRefreshCommit(commit: DeltaRefreshCommit): void {
  const bucket = refreshWatermarksByTarget[commit.target]
  const connKey = normalizeChangeConnectionId(commit.connectionId)
  const profile = commit.kind === 'owner' ? normalizeChangeProfile(commit.profile) : ''
  const excludedConnections = new Set((commit.excludedConnections ?? []).map(c => normalizeChangeConnectionId(c)))
  const excludedProfiles = new Set((commit.excludedProfiles ?? []).map(p => normalizeChangeProfile(p)))
  const excludedSessionKeys = new Set((commit.excludedSessionKeys ?? []).filter(Boolean))
  const coveredSessionKeys = new Set((commit.coveredSessionKeys ?? []).filter(Boolean))

  if (commit.kind === 'owner') {
    if (excludedConnections.has(connKey) || excludedProfiles.has('all') || excludedProfiles.has(profile)) {
      return
    }

    if (commit.projectId) {
      bumpMax(
        bucket.ownerProjectMax,
        ownerProjectWatermarkKey(changeNoticeOwnerKey(connKey, profile), commit.projectId),
        commit.startedAt
      )

      return
    }

    applySessionExclusionWatermark(bucket, 'owner', connKey, profile, commit.startedAt, excludedSessionKeys)

    return
  }

  if (excludedConnections.size === 0 && excludedProfiles.size === 0) {
    applySessionExclusionWatermark(bucket, commit.kind, connKey, '', commit.startedAt, excludedSessionKeys)

    return
  }

  bucket.exclusionCommits.push({
    connKey,
    coveredSessionKeys,
    excludedConnections,
    excludedProfiles,
    excludedSessionKeys,
    kind: commit.kind,
    profile,
    startedAt: commit.startedAt
  })
  pruneExclusionCommits(bucket)
}

function exclusionCommitCoversOwner(
  commit: StoredDeltaRefreshCommit,
  ownerConn: null | string,
  ownerProfile: string,
  sessionKey: null | string
): boolean {
  if (sessionKey && commit.excludedSessionKeys.has(sessionKey)) {
    return false
  }

  if (sessionKey && commit.coveredSessionKeys.has(sessionKey)) {
    return true
  }

  if (commit.excludedConnections.has(ownerConn)) {
    return false
  }

  if (
    (commit.excludedProfiles.has('all') || commit.excludedProfiles.has(ownerProfile)) &&
    (commit.kind !== 'all' || commit.connKey === ownerConn)
  ) {
    return false
  }

  return ownerWithinCommitScope(commit.kind, commit.connKey, commit.profile, ownerConn, ownerProfile)
}

/** True when no authoritative refresh for `target` that started after `deltaStartedAt`
 *  has committed coverage for `owner` (and optional `projectId` / `sessionId`). */
export function isDeltaTargetCurrent(
  target: DeltaWriteTarget,
  owner: { connectionId: null | string; profile: string },
  deltaStartedAt: number,
  scope?: { projectId?: string; sessionId?: string } | string
): boolean {
  const projectId = typeof scope === 'string' ? scope : scope?.projectId
  const sessionId = typeof scope === 'string' ? undefined : scope?.sessionId
  const bucket = refreshWatermarksByTarget[target]
  const ownerConn = normalizeChangeConnectionId(owner.connectionId)
  const ownerProfile = normalizeChangeProfile(owner.profile)
  const ownerKey = changeNoticeOwnerKey(ownerConn, ownerProfile)
  const sessionKey = sessionId ? `${ownerKey}\u0000${sessionId}` : null
  const effectiveWatermark =
    sessionKey && bucket.carriedSessionMax.has(sessionKey)
      ? bucket.carriedSessionMax.get(sessionKey)!.watermark
      : baseWatermarkForOwner(bucket, ownerConn, ownerProfile)

  if (effectiveWatermark > deltaStartedAt) {
    return false
  }

  if (projectId && (bucket.ownerProjectMax.get(ownerProjectWatermarkKey(ownerKey, projectId)) ?? 0) > deltaStartedAt) {
    return false
  }

  for (const commit of bucket.exclusionCommits) {
    if (commit.startedAt > deltaStartedAt && exclusionCommitCoversOwner(commit, ownerConn, ownerProfile, sessionKey)) {
      return false
    }
  }

  return true
}

/** Reset on gateway wipe/reconnect — a new backend re-advertises capability on
 *  its own gateway.ready, and stale ticks/watermarks must not fire refreshes into
 *  stores the wipe just cleared. */
export function resetLiveSync(): void {
  $changeEventsAvailable.set(false)
  $gatewayBootGeneration.set($gatewayBootGeneration.get() + 1)
  $sessionsChangeNotice.set(null)
  $projectsChangeNotice.set(null)
  seenBroadcastIds.clear()
  sessionsSeqByOwner.clear()
  projectsSeqByOwner.clear()
  connectionEpochByConn.clear()
  activeDeltaReadTicks.clear()

  for (const target of Object.keys(refreshWatermarksByTarget) as DeltaWriteTarget[]) {
    const bucket = refreshWatermarksByTarget[target]
    bucket.globalMax = 0
    bucket.connMax.clear()
    bucket.ownerMax.clear()
    bucket.ownerProjectMax.clear()
    bucket.carriedSessionMax.clear()
    bucket.exclusionCommits.length = 0
  }
}
