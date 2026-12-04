import { atom } from 'nanostores'

import { getSession } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  agentPortalProjectsFor,
  type PortalProject,
  type PortalProjectBackendSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'
import { scopeForPortalOwner, sessionRowMatchesPortalOwner } from '@/store/portal-projects-sync'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import {
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'

interface LocalProjectReads {
  rows: { row: SessionInfo; tombstones: SessionTombstoneGenerationSnapshot }[]
  sessionIds: string[]
}

/** Chats filed in a local-only project that `$sessions` had not loaded when the project was opened.
 *  The backend cannot list a local-only project (its membership is the local filing), so the filed
 *  chats are read by id and rendered like a backend project's hydrated rows; without this, a chat
 *  older than the recents window was missing from its project after a reload. Keyed like
 *  `$portalProjectSessions`; `sessionIds` are the filed ids already read. Each row keeps the tombstone
 *  generations from before its read: deleting or archiving the chat since then hides it, also after a
 *  tree refresh prunes the tombstone. */
export const $portalLocalProjectSessions = atom<Readonly<Record<string, LocalProjectReads>>>({})

const inFlight = new Map<string, Promise<void>>()

/** The fetched rows a project view merges: the backend list for a backend project, the by-id reads
 *  for a local-only one. */
export function portalProjectSessionsEntry(
  project: Pick<PortalProject, 'backend' | 'id'>,
  owner: AgentSidebarOwner,
  backendCache: Readonly<Record<string, PortalProjectBackendSessions>>,
  localCache: Readonly<Record<string, LocalProjectReads>>
): PortalProjectBackendSessions | undefined {
  const key = portalProjectCacheKey(owner, project.id)

  if (project.backend) {
    return backendCache[key]
  }

  const reads = localCache[key]

  if (!reads) {
    return undefined
  }

  const sessions = reads.rows
    .filter(({ row, tombstones }) => !tombstoneRowIds(row).some(id => sessionRemovalIntersected(tombstones, id)))
    .map(({ row }) => row)

  return { failed: false, loading: false, sessionCount: sessions.length, sessionIds: reads.sessionIds, sessions }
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

/** Read this local-only project's filed chats that are not loaded yet; a no-op once every filed id
 *  has been read. A chat that fails to load (deleted, unreachable) is left out. */
export function fetchLocalPortalProjectSessions(owner: AgentSidebarOwner, projectId: string): Promise<void> {
  const key = portalProjectCacheKey(owner, projectId)
  const existing = inFlight.get(key)

  if (existing) {
    return existing
  }

  const previous = $portalLocalProjectSessions.get()[key]
  const read = new Set(previous?.sessionIds ?? [])
  const loaded = $sessions.get().filter(row => sessionRowMatchesPortalOwner(row, owner))

  const missing = filedSessionIds(owner, projectId).filter(
    id => !read.has(id) && !loaded.some(row => sessionMatchesStoredId(row, id))
  )

  if (missing.length === 0) {
    return Promise.resolve()
  }

  const tombstones = captureSessionTombstoneGenerations()

  const job = Promise.allSettled(missing.map(id => getSession(id, scopeForPortalOwner(owner))))
    .then(results => {
      const current = $portalLocalProjectSessions.get()[key]
      const rows = new Map((current?.rows ?? []).map(read => [read.row.id, read]))

      for (const result of results) {
        if (result.status === 'fulfilled' && result.value?.id) {
          rows.set(result.value.id, { row: ownerRow(result.value, owner), tombstones })
        }
      }

      const sessionIds = [...new Set([...(current?.sessionIds ?? []), ...missing])]

      $portalLocalProjectSessions.set({
        ...$portalLocalProjectSessions.get(),
        [key]: { rows: [...rows.values()], sessionIds }
      })
    })
    .finally(() => {
      inFlight.delete(key)
    })

  inFlight.set(key, job)

  return job
}
