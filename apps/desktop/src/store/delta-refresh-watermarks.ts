/** Per-target refresh coverage watermarks that fence out slower pre-refresh
 *  single-row delta GETs without discarding unaffected slices, uncovered
 *  connections, failed profiles, or carried-forward open/paged rows. */
import {
  changeNoticeOwnerKey,
  normalizeChangeConnectionId,
  normalizeChangeProfile
} from './change-notice-keys'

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
  carriedProjectSessionMax: Map<string, number>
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
    carriedProjectSessionMax: new Map(),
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

function applyProjectSessionExclusionWatermark(
  bucket: TargetRefreshWatermarks,
  ownerKey: string,
  projectId: string,
  startedAt: number,
  excludedSessionKeys: ReadonlySet<string>
): void {
  const projectKey = ownerProjectWatermarkKey(ownerKey, projectId)
  const ownerPrefix = `${ownerKey}\u0000`
  const projectPrefix = `${projectKey}\u0000`
  const prevProjectWm = bucket.ownerProjectMax.get(projectKey) ?? 0

  for (const key of excludedSessionKeys) {
    if (!key.startsWith(ownerPrefix)) {
      continue
    }

    const sessionId = key.slice(ownerPrefix.length)

    if (!sessionId) {
      continue
    }

    const projSessionKey = `${projectPrefix}${sessionId}`

    if (!bucket.carriedProjectSessionMax.has(projSessionKey) && startedAt > prevProjectWm) {
      bucket.carriedProjectSessionMax.set(projSessionKey, prevProjectWm)
    }
  }

  for (const [projSessionKey, carriedWm] of bucket.carriedProjectSessionMax.entries()) {
    if (!projSessionKey.startsWith(projectPrefix)) {
      continue
    }

    const sessionId = projSessionKey.slice(projectPrefix.length)

    if (excludedSessionKeys.has(`${ownerPrefix}${sessionId}`)) {
      continue
    }

    if (startedAt >= prevProjectWm) {
      bucket.carriedProjectSessionMax.delete(projSessionKey)
    } else if (startedAt > carriedWm) {
      bucket.carriedProjectSessionMax.set(projSessionKey, startedAt)
    }
  }

  bumpMax(bucket.ownerProjectMax, projectKey, startedAt)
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
      applyProjectSessionExclusionWatermark(
        bucket,
        changeNoticeOwnerKey(connKey, profile),
        commit.projectId,
        commit.startedAt,
        excludedSessionKeys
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

  if (projectId) {
    const projectKey = ownerProjectWatermarkKey(ownerKey, projectId)
    const projSessionKey = sessionId ? `${projectKey}\u0000${sessionId}` : null
    const projectWm =
      projSessionKey && bucket.carriedProjectSessionMax.has(projSessionKey)
        ? bucket.carriedProjectSessionMax.get(projSessionKey)!
        : (bucket.ownerProjectMax.get(projectKey) ?? 0)

    if (projectWm > deltaStartedAt) {
      return false
    }
  }

  for (const commit of bucket.exclusionCommits) {
    if (commit.startedAt > deltaStartedAt && exclusionCommitCoversOwner(commit, ownerConn, ownerProfile, sessionKey)) {
      return false
    }
  }

  return true
}

/** Clear every target's refresh watermarks and active-read set on gateway wipe/reconnect. */
export function resetDeltaRefreshWatermarks(): void {
  activeDeltaReadTicks.clear()

  for (const target of Object.keys(refreshWatermarksByTarget) as DeltaWriteTarget[]) {
    const bucket = refreshWatermarksByTarget[target]
    bucket.globalMax = 0
    bucket.connMax.clear()
    bucket.ownerMax.clear()
    bucket.ownerProjectMax.clear()
    bucket.carriedProjectSessionMax.clear()
    bucket.carriedSessionMax.clear()
    bucket.exclusionCommits.length = 0
  }
}
