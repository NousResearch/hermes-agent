// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  agentPortalProjectsFor,
  createPortalProject,
  mergePortalProjectView,
  moveSessionToPortalProject,
  type PortalProject,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { fetchLocalPortalProjectSessions, portalProjectSessionsEntry } from '@/store/portal-projects-local'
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

const row = (id: string, startedAt: number, cwd?: string): SessionInfo =>
  ({ cwd, id, message_count: 2, profile: 'default', project_id: null, started_at: startedAt, title: id }) as SessionInfo

const recent = row('recent-1', 2000)

const viewIds = (project: PortalProject) =>
  mergePortalProjectView({
    agentProjects: agentPortalProjectsFor($portalAgentProjects.get(), owner),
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
  }).sessions.map(session => session.id)

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalLocalProjectSessions.set({})
  getSession.mockReset()
  recordPortalBackendProjectSupport(owner, true)
  // After a reload only the recents window is loaded; the filed chats are older than it.
  $sessions.set([recent])
})

afterEach(() => {
  vi.useRealTimers()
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

  it('lists a filed chat whose first lookup failed once a retry reaches it', async () => {
    vi.useFakeTimers()
    const project = createPortalProject(owner, 'Notes', 'old-1')!.project
    getSession.mockRejectedValueOnce(new Error('fetch failed')).mockResolvedValue(row('old-1', 10))

    await fetchLocalPortalProjectSessions(owner, project.id)
    expect(viewIds(project)).toEqual([])

    await vi.advanceTimersByTimeAsync(30_000)
    await fetchLocalPortalProjectSessions(owner, project.id)

    expect(viewIds(project)).toEqual(['old-1'])
  })

  it('settles a chat the gateway refuses with the canonical 4001 not_found', async () => {
    vi.useFakeTimers()
    const project = createPortalProject(owner, 'Notes', 'old-1')!.project
    // The refusal's message is the bare word `not_found`; `data.reason` is the evidence. Read as a
    // transient failure the id is retried and, if the row turns up, listed as if it were alive.
    const refusal = Object.assign(new Error('not_found'), { code: 4001, data: { reason: 'not_found' } })
    getSession.mockRejectedValueOnce(refusal).mockResolvedValue(row('old-1', 10))

    await fetchLocalPortalProjectSessions(owner, project.id)
    await vi.advanceTimersByTimeAsync(60_000)
    await fetchLocalPortalProjectSessions(owner, project.id)

    expect(viewIds(project)).toEqual([])
  })

  it('drops a read chat from its folder-backed project once it is detached', async () => {
    const project = createPortalProject(owner, 'Notes', 'old-1', '/work/notes')!.project
    getSession.mockResolvedValue(row('old-1', 10, '/work/notes'))

    await fetchLocalPortalProjectSessions(owner, project.id)
    expect(viewIds(project)).toEqual(['old-1'])

    moveSessionToPortalProject(owner, 'old-1', null, { detach: true })

    expect(viewIds(project)).toEqual([])
  })
})
