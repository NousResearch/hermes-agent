import { isGatewayReauthRequired } from '@hermes/shared'

import { getSession } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { onMachineSignedIn } from '@/store/machine-sign-in'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  agentPortalProjectsFor,
  capturePortalSyncEpoch,
  clearLegacyPortalSessionProjectEntries,
  isPortalOwnerRegistered,
  isPortalSyncCurrent,
  type PortalLocalProjectReads,
  type PortalProject,
  type PortalProjectBackendSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'
import { scopeForPortalOwner, sessionRowMatchesPortalOwner } from '@/store/portal-projects-sync'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import {
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  tombstoneRowIds
} from '@/store/session-removal'

// Chats filed in a local-only project that `$sessions` had not loaded when the project was opened.
// The backend cannot list a local-only project (its membership is the local filing), so the filed
// chats are read by id into `$portalLocalProjectSessions` and rendered like a backend project's
// hydrated rows; without this, a chat older than the recents window was missing from its project
// after a reload.

/** Waits before re-reading a chat whose lookup failed without saying it is gone (unreachable,
 *  timeout, a 5xx); once they are spent the chat is left out for this window. */
const RETRY_DELAYS_MS = [2_000, 8_000, 30_000]

const inFlight = new Map<string, Promise<void>>()
const pendingLocalRecheck = new Set<string>()
/** Failed lookups awaiting their next try, by `failureKeyFor`: how many failed and when the next may run. */
const transientFailures = new Map<string, { failures: number; retryAt: number }>()
const retryTimers = new Map<string, { at: number; timer: ReturnType<typeof setTimeout> }>()
/** Projects whose machine refused this app's sign-in: read again only once it takes one. */
const signedOut = new Map<string, { owner: AgentSidebarOwner; projectId: string }>()

onMachineSignedIn(connectionId => {
  for (const [key, { owner, projectId }] of signedOut) {
    if (owner.connectionId === connectionId) {
      signedOut.delete(key)
      void fetchLocalPortalProjectSessions(owner, projectId)
    }
  }
})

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

function callGetSession(id: string, scope: ReturnType<typeof scopeForPortalOwner>): Promise<SessionInfo> {
  try {
    return Promise.resolve(getSession(id, scope))
  } catch (error) {
    return Promise.reject(error)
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

  if (signedOut.has(key)) {
    return Promise.resolve()
  }

  const existing = inFlight.get(key)

  if (existing) {
    pendingLocalRecheck.add(key)

    return existing.then(() => {
      if (pendingLocalRecheck.delete(key)) {
        return fetchLocalPortalProjectSessions(owner, projectId)
      }
    })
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

  const job = Promise.allSettled(missing.map(id => callGetSession(id, scopeForPortalOwner(owner))))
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
          if (owner.connectionId && isGatewayReauthRequired(result.reason)) {
            signedOut.set(key, { owner, projectId })

            return
          }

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

/** Clear pending local-project recheck state (test helper). */
export function resetLocalPortalProjectHydration(): void {
  pendingLocalRecheck.clear()
  signedOut.clear()
}
