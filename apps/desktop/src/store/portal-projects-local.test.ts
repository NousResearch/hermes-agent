// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import {
  $portalAgentProjects,
  agentPortalProjectsFor,
  createPortalProject,
  mergePortalProjectView,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import {
  $portalLocalProjectSessions,
  fetchLocalPortalProjectSessions,
  portalProjectSessionsEntry
} from '@/store/portal-projects-local'
import { $sessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions } from '@/store/session-removal'

const getSession = vi.fn()

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSession: (...args: unknown[]) => getSession(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null
}))

const owner = { connectionId: null, profile: 'default' }

const row = (id: string, startedAt: number): SessionInfo =>
  ({ id, message_count: 2, profile: 'default', project_id: null, started_at: startedAt, title: id }) as SessionInfo

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalLocalProjectSessions.set({})
  getSession.mockReset()
  recordPortalBackendProjectSupport(owner, true)
})

describe('a local-only project after a reload', () => {
  it('lists a filed chat older than the loaded window, and not once it is deleted', async () => {
    const created = createPortalProject(owner, 'Notes', 'old-1')
    const project = created!.project
    expect(project.backend).toBeFalsy()

    // After a reload only the recents window is loaded; the filed chat is older than it.
    const recent = row('recent-1', 2000)
    $sessions.set([recent])
    getSession.mockImplementation(async (id: string) => (id === 'old-1' ? row('old-1', 10) : Promise.reject()))

    await fetchLocalPortalProjectSessions(owner, project.id)

    const agentProjects = agentPortalProjectsFor($portalAgentProjects.get(), owner)

    const view = () =>
      mergePortalProjectView({
        agentProjects,
        allAgentSessionsById: new Map([[recent.id, recent]]),
        archivedIds: new Set(),
        backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
        backendSupportsProjectId: true,
        isPinned: () => false,
        loadedProjectSessions: [],
        owner,
        project,
        removedIds: new Set(),
        searching: false
      })

    expect(view().sessions.map(session => session.id)).toEqual(['old-1'])
    expect(view().count).toBe(1)

    // Deleted, then a tree refresh no longer lists it and prunes the tombstone: it stays gone.
    tombstoneSessions(['old-1'])
    $removedSessionIds.set(new Set())

    expect(view().sessions).toEqual([])
  })
})
