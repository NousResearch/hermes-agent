import { getSession } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalNonExplicitShelfSessions,
  agentPortalProjectsFor,
  capturePortalSyncEpoch,
  clearLegacyPortalSessionProjectEntries,
  DETACHED_PORTAL_PROJECT,
  isPortalOwnerRegistered,
  isPortalSyncCurrent,
  ownerSupportsProjectMembership,
  type PortalLocalProjectReads,
  type PortalProject,
  type PortalProjectBackendSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalDetachedSessionIds,
  $portalNoProjectPreviewSessions,
  forgetPortalDetachedSessions,
  hydrateCarriedPortalSession,
  localFiledSessionIdsForProject,
  persistedPortalDetachedIdsFor,
  visiblePortalCarriedRows
} from '@/store/portal-projects-carried'
import {
  captureMembershipWriteEpoch,
  keepLandedPortalMemberships,
  scopeForPortalOwner,
  sessionRowMatchesPortalOwner
} from '@/store/portal-projects-sync'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  tombstoneRowIds
} from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

// Chats filed in a local-only project that `$sessions` had not loaded when the project was opened.
// The backend cannot list a local-only project (its membership is the local filing), so the filed
// chats are read by id into `$portalLocalProjectSessions` and rendered like a backend project's
// hydrated rows; without this, a chat older than the recents window was missing from its project
// after a reload.

/** Waits before re-reading a chat whose lookup failed without saying it is gone (unreachable,
 *  timeout, a 5xx); once they are spent the chat is left out for this window. */
const RETRY_DELAYS_MS = [2_000, 8_000, 30_000]

const inFlight = new Map<string, Promise<void>>()
/** Failed lookups awaiting their next try, by `failureKeyFor`: how many failed and when the next may run. */
const transientFailures = new Map<string, { failures: number; retryAt: number }>()
const retryTimers = new Map<string, { at: number; timer: ReturnType<typeof setTimeout> }>()

/** The fetched rows a project view merges: the backend list for a backend project, the by-id reads
 *  for a local-only one. A read chat no longer filed to the project (detached, moved) is left out:
 *  its row carries no `project_id`, so the folder fallback would otherwise keep it here. Deleting or
 *  archiving a chat since its read hides it, also after a tree refresh prunes the tombstone. */
export function portalProjectSessionsEntry(
  project: Pick<PortalProject, 'backend' | 'id'>,
  owner: AgentSidebarOwner,
  backendCache: Readonly<Record<string, PortalProjectBackendSessions>>,
  localCache: Readonly<Record<string, PortalLocalProjectReads>>
): PortalProjectBackendSessions | undefined {
  const key = portalProjectCacheKey(owner, project.id)

  if (project.backend) {
    return backendCache[key]
  }

  const reads = localCache[key]

  if (!reads) {
    return undefined
  }

  if (
    reads.loading &&
    reads.rows.length === 0 &&
    reads.sessionIds.length === 0 &&
    (reads.failedIds?.length ?? 0) === 0
  ) {
    return { failed: false, loading: true, sessionCount: 0, sessionIds: [], sessions: null }
  }

  const { sessionProject } = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  const sessions = reads.rows
    .filter(({ filedId }) => sessionProject[filedId] === project.id)
    .filter(({ row }) => !row.hidden)
    .filter(({ row, tombstones }) => !tombstoneRowIds(row).some(id => sessionRemovalIntersected(tombstones, id)))
    .map(({ row }) => row)

  const attemptedIds = reads.failedIds?.length ? [...reads.sessionIds, ...reads.failedIds] : reads.sessionIds

  return {
    failed: false,
    loading: Boolean(reads.loading),
    sessionCount: sessions.length,
    sessionIds: attemptedIds,
    sessions
  }
}

function filedSessionIds(owner: AgentSidebarOwner, projectId: string): string[] {
  const { sessionProject } = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  return Object.entries(sessionProject)
    .filter(([, filedTo]) => filedTo === projectId)
    .map(([sessionId]) => sessionId)
}

function ownerRow(row: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const connectionId = row.connection_id?.trim() || owner.connectionId || undefined

  return {
    ...row,
    profile: row.profile?.trim() || owner.profile || 'default',
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}

/** Only a not-found answer proves the chat is gone; anything else may answer on a later try. */
function isGoneLookup(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b(404|410)\b|session not found/i.test(message)
}

const failureKeyFor = (key: string, sessionId: string) => `${key}\0${sessionId}`

/** Arm one timer for the project's earliest pending retry, so every failed id gets its try. */
function scheduleNextRetry(owner: AgentSidebarOwner, projectId: string, key: string): void {
  const prefix = failureKeyFor(key, '')
  const now = Date.now()
  let next = Number.POSITIVE_INFINITY

  for (const [failureKey, { retryAt }] of transientFailures) {
    if (failureKey.startsWith(prefix) && retryAt > now) {
      next = Math.min(next, retryAt)
    }
  }

  const pending = retryTimers.get(key)

  if (next === Number.POSITIVE_INFINITY || (pending && pending.at <= next)) {
    return
  }

  if (pending) {
    clearTimeout(pending.timer)
  }

  const timer = setTimeout(() => {
    retryTimers.delete(key)
    void (inFlight.get(key) ?? Promise.resolve()).then(() => fetchLocalPortalProjectSessions(owner, projectId))
  }, next - now)

  retryTimers.set(key, { at: next, timer })
}

function failedIdsForKey(key: string): string[] {
  const prefix = failureKeyFor(key, '')
  const out: string[] = []

  for (const failureKey of transientFailures.keys()) {
    if (failureKey.startsWith(prefix)) {
      out.push(failureKey.slice(prefix.length))
    }
  }

  return out
}

/** Read this local-only project's filed chats that are not loaded yet; a no-op once every filed id
 *  has settled. A chat the backend says is gone is left out (and pruned from `sessionProject`); a
 *  failed lookup is retried a bounded number of times before it is too. A failed id is not re-read
 *  before its wait passes, so sidebar re-renders cannot spend the attempts early. */
export function fetchLocalPortalProjectSessions(owner: AgentSidebarOwner, projectId: string): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const key = portalProjectCacheKey(owner, projectId)
  const existing = inFlight.get(key)

  if (existing) {
    return existing
  }

  const previous = $portalLocalProjectSessions.get()[key]
  const read = new Set(previous?.sessionIds ?? [])
  const loaded = $sessions.get().filter(row => sessionRowMatchesPortalOwner(row, owner))

  const now = Date.now()

  const missing = filedSessionIds(owner, projectId).filter(
    id =>
      !read.has(id) &&
      (transientFailures.get(failureKeyFor(key, id))?.retryAt ?? 0) <= now &&
      !loaded.some(row => sessionMatchesStoredId(row, id))
  )

  if (missing.length === 0) {
    scheduleNextRetry(owner, projectId, key)

    return Promise.resolve()
  }

  const tombstones = captureSessionTombstoneGenerations()
  const syncEpoch = capturePortalSyncEpoch(owner)

  $portalLocalProjectSessions.set({
    ...$portalLocalProjectSessions.get(),
    [key]: {
      ...(previous?.failedIds ? { failedIds: previous.failedIds } : {}),
      loading: true,
      rows: previous?.rows ?? [],
      sessionIds: previous?.sessionIds ?? []
    }
  })

  const job = Promise.allSettled(missing.map(id => getSession(id, scopeForPortalOwner(owner))))
    .then(results => {
      if (!isPortalSyncCurrent(owner, syncEpoch)) {
        return
      }

      const current = $portalLocalProjectSessions.get()[key]
      const rows = new Map((current?.rows ?? []).map(entry => [entry.filedId, entry]))
      const settled = new Set(current?.sessionIds ?? [])
      const goneIds: string[] = []

      results.forEach((result, index) => {
        const filedId = missing[index]
        const failureKey = failureKeyFor(key, filedId)

        if (result.status === 'fulfilled' && result.value?.id) {
          rows.set(filedId, { filedId, row: ownerRow(result.value, owner), tombstones })
        } else if (result.status === 'rejected' && !isGoneLookup(result.reason)) {
          const failures = (transientFailures.get(failureKey)?.failures ?? 0) + 1

          if (failures <= RETRY_DELAYS_MS.length) {
            transientFailures.set(failureKey, { failures, retryAt: Date.now() + RETRY_DELAYS_MS[failures - 1] })

            return
          }
        } else if (result.status === 'rejected' && isGoneLookup(result.reason)) {
          goneIds.push(filedId)
        }

        transientFailures.delete(failureKey)
        settled.add(filedId)
      })

      const failedIds = failedIdsForKey(key)

      $portalLocalProjectSessions.set({
        ...$portalLocalProjectSessions.get(),
        [key]: {
          ...(failedIds.length > 0 ? { failedIds } : {}),
          loading: false,
          rows: [...rows.values()],
          sessionIds: [...settled]
        }
      })

      if (goneIds.length > 0) {
        const { sessionProject } = agentPortalProjectsFor($portalAgentProjects.get(), owner)
        const stillFiledGone = goneIds.filter(id => sessionProject[id] === projectId)

        if (stillFiledGone.length > 0) {
          clearLegacyPortalSessionProjectEntries(owner, stillFiledGone)
        }
      }

      scheduleNextRetry(owner, projectId, key)
    })
    .finally(() => {
      inFlight.delete(key)

      if (isPortalSyncCurrent(owner, syncEpoch)) {
        const current = $portalLocalProjectSessions.get()[key]

        if (current?.loading) {
          $portalLocalProjectSessions.set({
            ...$portalLocalProjectSessions.get(),
            [key]: { ...current, loading: false }
          })
        }
      }
    })

  inFlight.set(key, job)

  return job
}

const detachedInFlight = new Map<string, Promise<void>>()
const detachedSettled = new Map<string, { epoch: string; ids: Set<string> }>()
const detachedTransientFailures = new Map<string, { failures: number; retryAt: number }>()
const detachedRetryTimers = new Map<string, { at: number; timer: ReturnType<typeof setTimeout> }>()

const detachedFailureKey = (ownerKey: string, sessionId: string) => `${ownerKey}\0${sessionId}`

function scheduleDetachedRetry(owner: AgentSidebarOwner, ownerKey: string): void {
  const prefix = detachedFailureKey(ownerKey, '')
  const now = Date.now()
  let next = Number.POSITIVE_INFINITY

  for (const [failureKey, { retryAt }] of detachedTransientFailures) {
    if (failureKey.startsWith(prefix) && retryAt > now) {
      next = Math.min(next, retryAt)
    }
  }

  const pending = detachedRetryTimers.get(ownerKey)

  if (next === Number.POSITIVE_INFINITY || (pending && pending.at <= next)) {
    return
  }

  if (pending) {
    clearTimeout(pending.timer)
  }

  const timer = setTimeout(() => {
    detachedRetryTimers.delete(ownerKey)
    void (detachedInFlight.get(ownerKey) ?? Promise.resolve()).then(() => fetchDetachedPortalSessions(owner))
  }, next - now)

  detachedRetryTimers.set(ownerKey, { at: next, timer })
}

function settledDetachedIdsFor(ownerKey: string, epoch: string): Set<string> {
  const entry = detachedSettled.get(ownerKey)

  if (entry && entry.epoch === epoch) {
    return entry.ids
  }

  const ids = new Set<string>()
  detachedSettled.set(ownerKey, { epoch, ids })

  return ids
}

function detachedCandidatesFor(owner: AgentSidebarOwner, loaded: readonly SessionInfo[]): string[] {
  const persisted = persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)
  const legacy = ownerSupportsProjectMembership(owner, loaded)
    ? []
    : localFiledSessionIdsForProject(
        agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject,
        DETACHED_PORTAL_PROJECT
      )

  return [...new Set([...persisted, ...legacy])]
}

function applyDetachedLookupResult(params: {
  detachedId: string
  fetchMembershipEpoch: number
  forgetIds: string[]
  owner: AgentSidebarOwner
  ownerKey: string
  result: PromiseSettledResult<SessionInfo>
  settled: Set<string>
  tombstones: ReturnType<typeof captureSessionTombstoneGenerations>
}): void {
  const { detachedId, fetchMembershipEpoch, forgetIds, owner, ownerKey, result, settled, tombstones } = params
  const failureKey = detachedFailureKey(ownerKey, detachedId)

  if (result.status === 'fulfilled' && result.value?.id) {
    const hasBackendProjectId = Object.hasOwn(result.value, 'project_id')
    const [row] = keepLandedPortalMemberships([ownerRow(result.value, owner)], fetchMembershipEpoch)
    const removed = row.archived || row.hidden || tombstoneRowIds(row).some(id => sessionRemovalIntersected(tombstones, id))

    if (removed) {
      forgetIds.push(detachedId)
    } else if (hasBackendProjectId) {
      if (row.project_id === DETACHED_PORTAL_PROJECT) {
        hydrateCarriedPortalSession(owner, detachedId, row, tombstones)
      } else {
        forgetIds.push(detachedId)
      }
    } else if (
      agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject[detachedId] === DETACHED_PORTAL_PROJECT
    ) {
      hydrateCarriedPortalSession(owner, detachedId, row, tombstones)
    } else {
      forgetIds.push(detachedId)
    }
  } else if (result.status === 'rejected' && !isGoneLookup(result.reason)) {
    const failures = (detachedTransientFailures.get(failureKey)?.failures ?? 0) + 1

    if (failures <= RETRY_DELAYS_MS.length) {
      detachedTransientFailures.set(failureKey, { failures, retryAt: Date.now() + RETRY_DELAYS_MS[failures - 1] })

      return
    }
  } else {
    forgetIds.push(detachedId)
  }

  detachedTransientFailures.delete(failureKey)
  settled.add(detachedId)
}

/** Revalidate persisted older detached chats that fell outside both `$sessions` and `projects.tree`'s
 *  `__no_project__` preview window (or legacy `sessionProject[id] === ""` detaches) via `getSession`.
 *  Confirmed deletions, archives, and backend re-filings drop cleanly without resurrecting stale rows. */
export function fetchDetachedPortalSessions(owner: AgentSidebarOwner): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const ownerKey = agentSidebarKey(owner)
  const existing = detachedInFlight.get(ownerKey)

  if (existing) {
    return existing
  }

  const syncEpoch = capturePortalSyncEpoch(owner)
  const epochKey = `${syncEpoch.connectionEpoch}:${syncEpoch.ownerEpoch}`
  const settled = settledDetachedIdsFor(ownerKey, epochKey)
  const loaded = $sessions.get().filter(row => sessionRowMatchesPortalOwner(row, owner))
  const knownRows = [
    ...loaded,
    ...($portalNoProjectPreviewSessions.get()[ownerKey] ?? []),
    ...($portalNonExplicitShelfSessions.get()[ownerKey] ?? []),
    ...visiblePortalCarriedRows($portalCarriedSessions.get()).filter(row => sessionRowMatchesPortalOwner(row, owner))
  ]
  const removedNow = $removedSessionIds.get()
  const archivedRows = $archivedSessions.get()
  const now = Date.now()

  const missing = detachedCandidatesFor(owner, loaded).filter(
    id =>
      !settled.has(id) &&
      !removedNow.has(id) &&
      (detachedTransientFailures.get(detachedFailureKey(ownerKey, id))?.retryAt ?? 0) <= now &&
      !knownRows.some(row => sessionMatchesStoredId(row, id)) &&
      !archivedRows.some(row => sessionMatchesStoredId(row, id))
  )

  if (missing.length === 0) {
    scheduleDetachedRetry(owner, ownerKey)

    return Promise.resolve()
  }

  const tombstones = captureSessionTombstoneGenerations()
  const fetchMembershipEpoch = captureMembershipWriteEpoch()

  const job = Promise.allSettled(missing.map(id => getSession(id, scopeForPortalOwner(owner))))
    .then(results => {
      if (!isPortalSyncCurrent(owner, syncEpoch)) {
        return
      }

      const activeSettled = settledDetachedIdsFor(ownerKey, epochKey)
      const forgetIds: string[] = []

      results.forEach((result, index) => {
        applyDetachedLookupResult({
          detachedId: missing[index],
          fetchMembershipEpoch,
          forgetIds,
          owner,
          ownerKey,
          result,
          settled: activeSettled,
          tombstones
        })
      })

      if (forgetIds.length > 0) {
        forgetPortalDetachedSessions(owner, forgetIds)
      }

      scheduleDetachedRetry(owner, ownerKey)
    })
    .finally(() => {
      detachedInFlight.delete(ownerKey)
    })

  detachedInFlight.set(ownerKey, job)

  return job
}

/** Clear in-memory detached-lookup settlement and retries (test helper). */
export function resetDetachedPortalSessionHydration(): void {
  for (const { timer } of detachedRetryTimers.values()) {
    clearTimeout(timer)
  }

  detachedRetryTimers.clear()
  detachedTransientFailures.clear()
  detachedSettled.clear()
  detachedInFlight.clear()
}
