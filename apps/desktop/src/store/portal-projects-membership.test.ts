// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type * as GatewayStore from '@/store/gateway'
import type * as ProjectsStore from '@/store/projects'

const getSessionMutationSnapshot = vi.fn()
const requestGatewayForAgent = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSessionMutationSnapshot: (...args: unknown[]) => getSessionMutationSnapshot(...args),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  refreshProjects: vi.fn().mockResolvedValue(undefined),
  refreshProjectTree: vi.fn().mockResolvedValue(undefined)
}))

import type { SessionInfo } from '@/hermes'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectSessions,
  agentPortalProjectsFor,
  createPortalProject,
  dropPortalAgentProjects,
  mergeBackendPortalProjects,
  portalOptimisticKey,
  type PortalProject,
  recordPortalBackendProjectSupport,
  rekeyPortalAgentProjects,
  resolvePortalProjectForSession,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  carryPortalSession,
  sidebarPortalCarriedRows,
  visiblePortalCarriedRows,
  withPortalCarriedMembership
} from '@/store/portal-projects-carried'
import {
  captureMembershipWriteEpoch,
  createPortalProjectSynced,
  deletePortalProjectSynced,
  fetchPortalProjectSessions,
  keepLandedPortalMemberships,
  moveSessionToPortalProjectSynced,
  persistPortalSessionMembership,
  portalSessionRowFor,
  restorePortalSessionMembershipSynced,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'

const owner = { connectionId: null, profile: 'default' }

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectBackendSupport.set({})
  $portalOptimisticSessionProject.set({})
  $portalCarriedSessions.set({})
  $sessions.set([])
  requestGatewayForAgent.mockReset()
  // The post-write projects.list sync must keep listing the backend project, or it drops it.
  requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
    method === 'projects.list' ? { projects: [{ id: 'p_backend', name: 'Backend' }] } : { projects: [] }
  )
  setSessionProjectMembershipRemote.mockReset()
  getSessionMutationSnapshot.mockReset()
})

/** Where the sidebar files the chat now, as the resolver every view uses decides it. */
function shownProject(sessionId: string): string | null {
  const row = $sessions.get().find(item => item.id === sessionId) as SessionInfo

  return resolvePortalProjectForSession(agentPortalProjectsFor($portalAgentProjects.get(), owner), row, undefined, {
    backendSupportsProjectId: true,
    optimistic: $portalOptimisticSessionProject.get()[portalOptimisticKey(owner, sessionId)]
  })
}

function seedProjects(): { backendProject: PortalProject; localProject: PortalProject } {
  recordPortalBackendProjectSupport(owner, true)
  mergeBackendPortalProjects(owner, [{ id: 'p_backend', name: 'Backend' }])
  const localProject = createPortalProject(owner, 'Local only')!.project

  const backendProject = agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.find(
    project => project.id === 'p_backend'
  )!

  return { backendProject, localProject }
}

describe('local-only project moves on a project_id-capable backend', () => {
  it.each([
    ['assigned to a backend project', 'p_backend'],
    ['explicitly detached', '']
  ])('moves a chat %s into a local-only project', async (_label, storedProjectId) => {
    const { localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: storedProjectId, started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: null, revision: 2 })

    expect(await moveSessionToPortalProjectSynced(owner, 's-1', localProject)).toBe(true)

    // The backend filing that outranks localStorage is reset to auto, so the local filing shows.
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith('s-1', { state: 'auto' }, { profile: 'default' })
    expect(shownProject('s-1')).toBe(localProject.id)
  })

  it('keeps the chat where it was when the backend refuses the reset', async () => {
    const { localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_backend', started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockRejectedValue(new Error('409 revision_conflict'))

    expect(await moveSessionToPortalProjectSynced(owner, 's-1', localProject)).toBe(false)
    expect(shownProject('s-1')).toBe('p_backend')
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBeUndefined()
  })

  it('Undo returns a chat to the local-only project it was moved out of', async () => {
    const { backendProject, localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: null, revision: 2 })
    await moveSessionToPortalProjectSynced(owner, 's-1', localProject)
    expect(shownProject('s-1')).toBe(localProject.id)

    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_backend', revision: 3 })
    await moveSessionToPortalProjectSynced(owner, 's-1', backendProject)
    expect(shownProject('s-1')).toBe('p_backend')

    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: null, revision: 4 })
    await restorePortalSessionMembershipSynced(owner, 's-1', {
      backendSupported: true,
      fallbackProject: localProject,
      storedProjectId: null
    })
    expect(shownProject('s-1')).toBe(localProject.id)
  })

  it('create-and-move Undo returns a chat to its local-only project when the backend created the project', async () => {
    const { localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: null, revision: 2 })
    await moveSessionToPortalProjectSynced(owner, 's-1', localProject)

    const record = { id: 'p_new', name: 'New' }
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.create'
        ? { project: record }
        : { projects: method === 'projects.list' ? [{ id: 'p_backend', name: 'Backend' }, record] : [] }
    )
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_new', revision: 3 })
    const created = (await createPortalProjectSynced(owner, 'New', { moveSessionId: 's-1' }))!
    expect(shownProject('s-1')).toBe('p_new')

    deletePortalProjectSynced(owner, created.project, {
      backendSupported: true,
      previousProjectId: created.previousProjectId,
      previousProjectPath: null,
      previousStoredProjectId: null,
      sessionId: 's-1'
    })

    await vi.waitFor(() => expect($portalOptimisticSessionProject.get()).toEqual({}))
    expect(shownProject('s-1')).toBe(localProject.id)
  })

  it('create-and-move Undo returns a chat to the local-only project it was moved out of', async () => {
    const { localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: null, revision: 2 })
    await moveSessionToPortalProjectSynced(owner, 's-1', localProject)
    const created = createPortalProject(owner, 'Fresh', 's-1')!
    expect(shownProject('s-1')).toBe(created.project.id)

    deletePortalProjectSynced(owner, created.project, {
      backendSupported: true,
      previousProjectId: created.previousProjectId,
      previousProjectPath: null,
      previousStoredProjectId: null,
      sessionId: 's-1'
    })

    await vi.waitFor(() => expect($portalOptimisticSessionProject.get()).toEqual({}))
    expect(shownProject('s-1')).toBe(localProject.id)
  })
})

describe('a sidebar page read before a project move', () => {
  it('keeps the newest move when a compressed chat was moved under its root and its tip', async () => {
    const tip = { _lineage_root_id: 's-root', id: 's-tip', profile: 'default', project_id: 'p_a' } as SessionInfo
    $sessions.set([tip])
    const readEpoch = captureMembershipWriteEpoch()

    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_b', revision: 2 })
    await persistPortalSessionMembership(owner, 's-root', { project_id: 'p_b', state: 'assigned' })
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_c', revision: 3 })
    await persistPortalSessionMembership(owner, 's-tip', { project_id: 'p_c', state: 'assigned' })

    expect(keepLandedPortalMemberships([tip], readEpoch)[0]?.project_id).toBe('p_c')
  })
})

describe('Undo of a project move', () => {
  it('leaves a chat moved again since, and restores on a fence read when Undo runs', async () => {
    const { backendProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_old', started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_backend', revision: 2 })
    await moveSessionToPortalProjectSynced(owner, 's-1', backendProject)

    const undo = {
      backendSupported: true,
      fallbackProject: null,
      movedTo: { storedProjectId: 'p_backend' },
      storedProjectId: 'p_old'
    }

    // Another device moved the chat on after this move: Undo must not send it back.
    getSessionMutationSnapshot.mockResolvedValueOnce({
      exists: true,
      project_id: 'p_newer',
      runtime_generation: 1,
      runtime_revision: 3,
      session_id: 's-1'
    })
    setSessionProjectMembershipRemote.mockClear()

    expect(await restorePortalSessionMembershipSynced(owner, 's-1', undo)).toBe(false)
    expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()

    // Still where the move put it: the restore is fenced on the revision Undo just read.
    getSessionMutationSnapshot.mockResolvedValueOnce({
      exists: true,
      project_id: 'p_backend',
      runtime_generation: 1,
      runtime_revision: 2,
      session_id: 's-1'
    })
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_old', revision: 3 })

    expect(await restorePortalSessionMembershipSynced(owner, 's-1', undo)).toBe(true)
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith(
      's-1',
      { project_id: 'p_old', state: 'assigned' },
      { profile: 'default' },
      { identity: expect.objectContaining({ expected_generation: 1, expected_revision: 2 }) }
    )
  })

  it('sends nothing while a newer move of the chat is still in flight', async () => {
    const { backendProject, localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_old', started_at: 1 } as SessionInfo])
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_backend', revision: 2 })
    await moveSessionToPortalProjectSynced(owner, 's-1', backendProject)

    let land: (value: unknown) => void = () => {}
    setSessionProjectMembershipRemote.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          land = resolve
        })
    )
    const newer = moveSessionToPortalProjectSynced(owner, 's-1', localProject)
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(2))
    // The backend has not committed the newer move: the chat still reads as the first move left it.
    getSessionMutationSnapshot.mockResolvedValue({
      exists: true,
      project_id: 'p_backend',
      runtime_generation: 1,
      runtime_revision: 2,
      session_id: 's-1'
    })

    const undo = {
      backendSupported: true,
      fallbackProject: null,
      movedTo: { storedProjectId: 'p_backend' },
      storedProjectId: 'p_old'
    }

    const restored = await restorePortalSessionMembershipSynced(owner, 's-1', undo)
    const writesSent = setSessionProjectMembershipRemote.mock.calls.length
    land({ ok: true, project_id: null, revision: 3 })
    await newer

    expect(restored).toBe(false)
    expect(writesSent).toBe(2)
    expect(shownProject('s-1')).toBe(localProject.id)
  })

  it('restores a move whose older overlapping write is still in flight', async () => {
    const { backendProject, localProject } = seedProjects()
    $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_old', started_at: 1 } as SessionInfo])

    let landOlder: (value: unknown) => void = () => {}
    setSessionProjectMembershipRemote.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          landOlder = resolve
        })
    )
    const older = moveSessionToPortalProjectSynced(owner, 's-1', localProject)
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_backend', revision: 3 })
    await moveSessionToPortalProjectSynced(owner, 's-1', backendProject)
    getSessionMutationSnapshot.mockResolvedValue({
      exists: true,
      project_id: 'p_backend',
      runtime_generation: 1,
      runtime_revision: 3,
      session_id: 's-1'
    })
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_old', revision: 4 })

    const restored = await restorePortalSessionMembershipSynced(owner, 's-1', {
      backendSupported: true,
      fallbackProject: null,
      movedTo: { storedProjectId: 'p_backend' },
      storedProjectId: 'p_old'
    })
    landOlder({ ok: true, project_id: null, revision: 2 })
    await older

    expect(restored).toBe(true)
    expect($sessions.get()[0].project_id).toBe('p_old')
  })
})

describe('overlapping membership writes for one chat', () => {
  function deferredReplies() {
    const replies: { reject: (error: Error) => void; resolve: (value: unknown) => void }[] = []
    setSessionProjectMembershipRemote.mockImplementation(
      () =>
        new Promise((resolve, reject) => {
          replies.push({ reject, resolve })
        })
    )

    return replies
  }

  function seedTwoBackendProjects(): PortalProject[] {
    recordPortalBackendProjectSupport(owner, true)

    const listed = [
      { id: 'p_one', name: 'One' },
      { id: 'p_two', name: 'Two' }
    ]

    mergeBackendPortalProjects(owner, listed)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: listed } : { projects: [] }
    )
    $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])

    return agentPortalProjectsFor($portalAgentProjects.get(), owner).projects
  }

  it('an older reply landing last does not overwrite the newer move', async () => {
    const [one, two] = seedTwoBackendProjects()
    const replies = deferredReplies()
    const first = moveSessionToPortalProjectSynced(owner, 's-1', one)
    const second = moveSessionToPortalProjectSynced(owner, 's-1', two)
    await vi.waitFor(() => expect(replies).toHaveLength(2))

    replies[1].resolve({ ok: true, project_id: 'p_two', revision: 3 })
    await second
    replies[0].resolve({ ok: true, project_id: 'p_one', revision: 2 })
    await first

    expect($sessions.get()[0].project_id).toBe('p_two')
    expect(shownProject('s-1')).toBe('p_two')
  })

  it('keeps the newer move on screen while it is still in flight', async () => {
    const [one, two] = seedTwoBackendProjects()
    const replies = deferredReplies()
    const first = moveSessionToPortalProjectSynced(owner, 's-1', one)
    const second = moveSessionToPortalProjectSynced(owner, 's-1', two)
    await vi.waitFor(() => expect(replies).toHaveLength(2))

    replies[0].resolve({ ok: true, project_id: 'p_one', revision: 2 })
    await first

    expect(shownProject('s-1')).toBe('p_two')
    replies[1].resolve({ ok: true, project_id: 'p_two', revision: 3 })
    await second
    expect(shownProject('s-1')).toBe('p_two')
  })

  it('an older write failing does not end the newer move still in flight', async () => {
    const [one, two] = seedTwoBackendProjects()
    const replies = deferredReplies()
    const first = moveSessionToPortalProjectSynced(owner, 's-1', one)
    const second = moveSessionToPortalProjectSynced(owner, 's-1', two)
    await vi.waitFor(() => expect(replies).toHaveLength(2))

    replies[0].reject(new Error('409 revision_conflict'))
    await first

    expect(shownProject('s-1')).toBe('p_two')
    replies[1].resolve({ ok: true, project_id: 'p_two', revision: 2 })
    await second
  })

  it('shows the older write when it is the one the backend kept', async () => {
    const [one, two] = seedTwoBackendProjects()
    const replies = deferredReplies()
    const first = moveSessionToPortalProjectSynced(owner, 's-1', one)
    const second = moveSessionToPortalProjectSynced(owner, 's-1', two)
    await vi.waitFor(() => expect(replies).toHaveLength(2))

    replies[1].reject(new Error('409 revision_conflict'))
    await second
    replies[0].resolve({ ok: true, project_id: 'p_one', revision: 2 })
    await first

    expect(shownProject('s-1')).toBe('p_one')
  })
})

it.each([
  ['lands', true],
  ['is refused', false]
])('leaves no in-flight filing on a profile renamed before its move %s', async (_label, lands) => {
  seedProjects()
  $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_backend', started_at: 1 } as SessionInfo])

  let answer: (ok: boolean) => void = () => {}

  setSessionProjectMembershipRemote.mockReturnValue(
    new Promise((resolve, reject) => {
      answer = ok =>
        ok ? resolve({ ok: true, project_id: '', revision: 2 }) : reject(new Error('409 revision_conflict'))
    })
  )
  const moving = persistPortalSessionMembership(owner, 's-1', { state: 'detached' })
  rekeyPortalAgentProjects(owner, { connectionId: null, profile: 'renamed' })
  answer(lands)
  await moving

  // Every view reads an override before the backend's membership, so one left behind would hide it.
  expect($portalOptimisticSessionProject.get()).toEqual({})
})

it('an older local-only move landing last does not replace a newer local-only filing', async () => {
  recordPortalBackendProjectSupport(owner, true)
  const first = createPortalProject(owner, 'Local one')!.project
  const second = createPortalProject(owner, 'Local two')!.project
  $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_gone', started_at: 1 } as SessionInfo])
  const replies: ((value: unknown) => void)[] = []
  setSessionProjectMembershipRemote.mockImplementation(
    () =>
      new Promise(resolve => {
        replies.push(resolve)
      })
  )

  const older = moveSessionToPortalProjectSynced(owner, 's-1', first)
  const newer = moveSessionToPortalProjectSynced(owner, 's-1', second)
  await vi.waitFor(() => expect(replies).toHaveLength(2))
  replies[1]({ ok: true, project_id: null, revision: 3 })
  await newer
  replies[0]({ ok: true, project_id: null, revision: 2 })
  await older

  expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(second.id)
  expect(shownProject('s-1')).toBe(second.id)
})

it('files the older local-only move when the newer write landing after it is refused', async () => {
  recordPortalBackendProjectSupport(owner, true)
  const first = createPortalProject(owner, 'Local one')!.project
  const second = createPortalProject(owner, 'Local two')!.project
  $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_gone', started_at: 1 } as SessionInfo])
  const replies: { reject: (error: Error) => void; resolve: (value: unknown) => void }[] = []
  setSessionProjectMembershipRemote.mockImplementation(
    () =>
      new Promise((resolve, reject) => {
        replies.push({ reject, resolve })
      })
  )

  const older = moveSessionToPortalProjectSynced(owner, 's-1', first)
  const newer = moveSessionToPortalProjectSynced(owner, 's-1', second)
  await vi.waitFor(() => expect(replies).toHaveLength(2))
  replies[0].resolve({ ok: true, project_id: null, revision: 2 })
  await older
  expect(shownProject('s-1')).toBe(second.id)
  replies[1].reject(new Error('409 revision_conflict'))
  await newer

  expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(first.id)
  expect(shownProject('s-1')).toBe(first.id)
})

// Two in-flight `auto` PATCHes for one chat share the mutation client's identity, so the backend
// applies one and replays its receipt: both replies carry the same revision.
it.each([
  ['the older reply lands first', [0, 1]],
  ['the newer reply lands first', [1, 0]]
])('files the newer of two local-only moves sharing one revision when %s', async (_order, landing) => {
  recordPortalBackendProjectSupport(owner, true)
  const first = createPortalProject(owner, 'Local one')!.project
  const second = createPortalProject(owner, 'Local two')!.project
  $sessions.set([{ id: 's-1', profile: 'default', project_id: 'p_gone', started_at: 1 } as SessionInfo])
  const replies: ((value: unknown) => void)[] = []
  setSessionProjectMembershipRemote.mockImplementation(
    () =>
      new Promise(resolve => {
        replies.push(resolve)
      })
  )

  const writes = [
    moveSessionToPortalProjectSynced(owner, 's-1', first),
    moveSessionToPortalProjectSynced(owner, 's-1', second)
  ]

  await vi.waitFor(() => expect(replies).toHaveLength(2))

  for (const index of landing) {
    replies[index]({ ok: true, project_id: null, revision: 2 })
    await writes[index]
  }

  expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(second.id)
  expect(shownProject('s-1')).toBe(second.id)
})

describe('the stored row a session menu acts on', () => {
  const research = { connectionId: null, profile: 'research' }

  const row = (profile: string, projectId: string) =>
    ({ id: 's-1', profile, project_id: projectId, started_at: 1 }) as SessionInfo

  it("skips another profile's loaded row with the same id and reads this owner's hydrated row", () => {
    setPortalProjectSessionsLoaded(owner, 'p_backend', [row('default', 'p_backend')], ['s-1'], 1)

    const found = portalSessionRowFor([row('research', 'p_other')], $portalProjectSessions.get(), owner, 's-1')

    expect(found?.project_id).toBe('p_backend')
  })

  it("reads a moved older chat's confirmed project, not its source list's old row", async () => {
    setPortalProjectSessionsLoaded(owner, 'p_backend', [row('default', 'p_backend')], ['s-1'], 1)
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_two', revision: 2 })
    // Hold the post-write project sync until the assertion: this mock's empty tree drops the cached list.

    let releaseSync: () => void = () => {}
    requestGatewayForAgent.mockReturnValue(
      new Promise(resolve => {
        releaseSync = () => resolve({ projects: [] })
      })
    )

    await persistPortalSessionMembership(owner, 's-1', { project_id: 'p_two', state: 'assigned' })

    expect(portalSessionRowFor([], $portalProjectSessions.get(), owner, 's-1')?.project_id).toBe('p_two')
    // Let the held sync finish, so later tests do not join it.
    releaseSync()
    await syncPortalAgentProjects(owner)
  })

  // The chat header and tab menus pass no owner route, so their owner names no connection.
  it('falls back to any loaded row only for a menu without an owner route', () => {
    const remote = { ...row('default', 'p_remote'), connection_id: 'remote-b' } as SessionInfo

    expect(portalSessionRowFor([remote], {}, owner, 's-1', { unrouted: true })?.project_id).toBe('p_remote')
    expect(portalSessionRowFor([remote], {}, owner, 's-1')).toBeUndefined()
  })

  it("prefers this owner's loaded row over its hydrated copy", () => {
    setPortalProjectSessionsLoaded(research, 'p_backend', [row('research', 'p_stale')], ['s-1'], 1)

    const live = [row('default', 'p_other'), row('research', 'p_live')]

    expect(portalSessionRowFor(live, $portalProjectSessions.get(), research, 's-1')?.project_id).toBe('p_live')
  })
})

// Local-only projects and the loose list render only loaded rows: a chat older than the `$sessions`
// window that the user moves there must not drop out of the sidebar once its source list moves on.
describe('an older chat moved outside the loaded window', () => {
  const older = (id: string) =>
    ({ id, profile: 'default', project_id: 'p_backend', started_at: 1, title: 'Older chat' }) as SessionInfo

  /** Move an older chat (only in the backend project's hydrated list) and drop it from that list. */
  async function moveOlder(id: string, target: 'detached' | 'local-only'): Promise<PortalProject> {
    const { localProject } = seedProjects()
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older(id)], [id], 1)
    const stored = target === 'local-only' ? null : ''
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: stored, revision: 2 })

    const moved =
      target === 'local-only'
        ? await moveSessionToPortalProjectSynced(owner, id, localProject)
        : await persistPortalSessionMembership(owner, id, { state: 'detached' })

    expect(moved).toBe(true)
    setPortalProjectSessionsLoaded(owner, 'p_backend', [], [], 0)

    return localProject
  }

  it.each(['local-only', 'detached'] as const)('keeps its confirmed row after a %s move', async target => {
    const localProject = await moveOlder(`s-${target}`, target)
    const carried = visiblePortalCarriedRows($portalCarriedSessions.get())

    expect(carried).toEqual([expect.objectContaining({ id: `s-${target}`, title: 'Older chat' })])

    const filed = resolvePortalProjectForSession(
      agentPortalProjectsFor($portalAgentProjects.get(), owner),
      carried[0],
      undefined,
      {
        backendSupportsProjectId: true
      }
    )

    expect(filed).toBe(target === 'local-only' ? localProject.id : null)
    // The session menu still finds the row, so its check marks and Undo read the new filing.
    expect(portalSessionRowFor([], $portalProjectSessions.get(), owner, `s-${target}`, { carried })).toBe(carried[0])
  })

  it('keeps its row when a project refresh drops it before the move replies', async () => {
    seedProjects()
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older('s-race')], ['s-race'], 1)

    let reply: (value: unknown) => void = () => {}

    setSessionProjectMembershipRemote.mockReturnValue(
      new Promise(resolve => {
        reply = resolve
      })
    )
    const moving = persistPortalSessionMembership(owner, 's-race', { state: 'detached' })
    // The backend committed, and a live refresh of the source project no longer lists the chat.
    setPortalProjectSessionsLoaded(owner, 'p_backend', [], [], 0)
    reply({ ok: true, project_id: '', revision: 2 })

    expect(await moving).toBe(true)
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-race', project_id: '' })
    ])
  })

  it("gives a pin overlay's older snapshot the carried membership", async () => {
    await moveOlder('s-pinned', 'detached')
    const carried = visiblePortalCarriedRows($portalCarriedSessions.get())
    const snapshot = { ...older('s-pinned'), pinned: false }
    const other = { ...older('s-other'), pinned: true }

    expect(withPortalCarriedMembership([snapshot, other], carried, row => row.id)).toEqual([
      { ...snapshot, project_id: '' },
      other
    ])
  })

  it.each([
    ['deleted', () => dropPortalAgentProjects(owner)],
    ['renamed', () => rekeyPortalAgentProjects(owner, { connectionId: null, profile: 'renamed' })]
  ])('carries nothing for the old owner when its profile is %s while the move is in flight', async (_label, change) => {
    seedProjects()
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older('s-owner')], ['s-owner'], 1)

    let reply: (value: unknown) => void = () => {}

    setSessionProjectMembershipRemote.mockReturnValue(
      new Promise(resolve => {
        reply = resolve
      })
    )
    const moving = persistPortalSessionMembership(owner, 's-owner', { state: 'detached' })
    change()
    // A project hydration that was in flight lands for the old owner.
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older('s-owner')], ['s-owner'], 1)
    reply({ ok: true, project_id: '', revision: 2 })
    await moving

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
  })

  it('lists a carried chat in the sidebar only under the machine that owns it', async () => {
    await moveOlder('s-here', 'detached')
    const remote = { connectionId: 'remote-b', profile: 'default' }
    carryPortalSession(remote, 's-there', '', {
      hydrated: { ...older('s-there'), connection_id: 'remote-b' },
      loaded: false
    })
    const carried = $portalCarriedSessions.get()
    const listed = (serving: null | string) => sidebarPortalCarriedRows(carried, serving).map(row => row.id)

    expect(listed(null)).toEqual(['s-here', 's-there'])
    expect(listed('local')).toEqual(['s-here', 's-there'])
    // A row without a machine would be filed under the serving one, which does not own it.
    expect(listed('remote-b')).toEqual(['s-there'])
  })

  /** Answer `projects.project_sessions` for p_backend with these rows (a list from the backend). */
  function listBackendProject(rows: SessionInfo[]) {
    return (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.project_sessions'
        ? { project: { id: 'p_backend', repos: [{ groups: [{ sessions: rows }] }], sessionCount: rows.length } }
        : method === 'projects.list'
          ? { projects: [{ id: 'p_backend', name: 'Backend' }] }
          : { projects: [] }
  }

  it("takes the backend's row from a project list requested after the move", async () => {
    await moveOlder('s-refiled', 'detached')
    // Another device files the chat into p_backend; this window then lists that project.
    requestGatewayForAgent.mockImplementation(async (...args: [unknown, unknown, string]) =>
      listBackendProject([{ ...older('s-refiled'), project_id: 'p_backend', title: 'Refiled' }])(...args)
    )
    await fetchPortalProjectSessions(owner, 'p_backend', { force: true })

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-refiled', project_id: 'p_backend', title: 'Refiled' })
    ])
  })

  it('keeps the machine the carried row had when a later list tags it', async () => {
    await moveOlder('s-tagged', 'detached')
    requestGatewayForAgent.mockImplementation(async (...args: [unknown, unknown, string]) =>
      listBackendProject([{ ...older('s-tagged'), project_id: 'p_backend' }])(...args)
    )
    // The same local owner, fetched under its explicit 'local' connection id, tags the rows it lists.
    await fetchPortalProjectSessions({ connectionId: 'local', profile: 'default' }, 'p_backend', { force: true })

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-tagged', project_id: 'p_backend' })
    ])
    expect(sidebarPortalCarriedRows($portalCarriedSessions.get(), 'remote-b')).toEqual([])
  })

  it('keeps one carried entry when a list gives a compressed chat its new tip', async () => {
    await moveOlder('s-root', 'detached')
    const tip = { ...older('s-tip'), _lineage_root_id: 's-root', project_id: 'p_backend', title: 'Tip' }
    requestGatewayForAgent.mockImplementation(async (...args: [unknown, unknown, string]) =>
      listBackendProject([tip])(...args)
    )
    await fetchPortalProjectSessions(owner, 'p_backend', { force: true })
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: '', revision: 3 })

    expect(await persistPortalSessionMembership(owner, 's-tip', { state: 'detached' })).toBe(true)
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-tip', project_id: '' })
    ])
  })

  it('fetches a collapsed project again on open after its members changed', async () => {
    await moveOlder('s-closed', 'detached')
    await syncPortalAgentProjects(owner)
    // p_backend was opened and fetched earlier, then collapsed.
    setPortalProjectSessionsLoaded(owner, 'p_backend', [], [], 0)
    $portalProjectExpanded.set({})
    const refiled = { ...older('s-closed'), project_id: 'p_backend' }
    // Another device files the chat into p_backend; the tree sync reports the new member.
    requestGatewayForAgent.mockImplementation(async (connection: unknown, profile: unknown, method: string) =>
      method === 'projects.tree'
        ? { projects: [{ id: 'p_backend', sessionCount: 1, sessionIds: ['s-closed'] }] }
        : listBackendProject([refiled])(connection, profile, method)
    )
    await syncPortalAgentProjects(owner)
    // Opening the project fetches without force, as the sidebar does.
    await fetchPortalProjectSessions(owner, 'p_backend')

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-closed', project_id: 'p_backend' })
    ])
  })

  it('keeps its move over a project list requested before the move', async () => {
    seedProjects()
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older('s-early')], ['s-early'], 1)

    let listed: (value: unknown) => void = () => {}

    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.project_sessions'
        ? new Promise(resolve => {
            listed = resolve
          })
        : { projects: [{ id: 'p_backend', name: 'Backend' }] }
    )
    const listing = fetchPortalProjectSessions(owner, 'p_backend', { force: true })
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: '', revision: 2 })
    expect(await persistPortalSessionMembership(owner, 's-early', { state: 'detached' })).toBe(true)
    // The list read before the detach still has the chat in p_backend.
    listed({ project: { id: 'p_backend', repos: [{ groups: [{ sessions: [older('s-early')] }] }], sessionCount: 1 } })
    await listing

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-early', project_id: '' })
    ])
  })

  it('follows a second move made while it is still outside the loaded window', async () => {
    await moveOlder('s-again', 'detached')
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_backend', revision: 3 })

    expect(await persistPortalSessionMembership(owner, 's-again', { project_id: 'p_backend', state: 'assigned' })).toBe(
      true
    )
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-again', project_id: 'p_backend' })
    ])
  })

  it('hides it once archived or deleted, also after the refresh prunes the tombstone', async () => {
    await moveOlder('s-archived', 'detached')
    tombstoneSessions(['s-archived'])

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
    // The projects.tree prune drops the tombstone without a release edge.
    $removedSessionIds.set(new Set())
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
  })

  it('stays hidden when it was archived while the move was in flight', async () => {
    seedProjects()
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older('s-inflight')], ['s-inflight'], 1)

    let reply: (value: unknown) => void = () => {}

    setSessionProjectMembershipRemote.mockReturnValue(
      new Promise(resolve => {
        reply = resolve
      })
    )
    const moving = persistPortalSessionMembership(owner, 's-inflight', { state: 'detached' })
    tombstoneSessions(['s-inflight'])
    reply({ ok: true, project_id: '', revision: 2 })
    await moving
    $removedSessionIds.set(new Set())

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
  })

  it('shows it again when the archive fails and is rolled back', async () => {
    await moveOlder('s-rollback', 'detached')
    tombstoneSessions(['s-rollback'])
    untombstoneSessions(['s-rollback'])

    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).map(row => row.id)).toEqual(['s-rollback'])
  })

  it('gives way to a loaded row once the chat moves again', async () => {
    await moveOlder('s-loaded', 'detached')
    $sessions.set([{ ...older('s-loaded'), project_id: '' }])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_backend', revision: 3 })

    expect(
      await persistPortalSessionMembership(owner, 's-loaded', { project_id: 'p_backend', state: 'assigned' })
    ).toBe(true)
    expect($portalCarriedSessions.get()).toEqual({})
  })

  it("drops a deleted profile's carried chats", async () => {
    await moveOlder('s-profile', 'detached')
    dropPortalAgentProjects(owner)

    expect($portalCarriedSessions.get()).toEqual({})
  })
})

// The dialog offers Undo once creation resolves; an Undo sent before the assignment lands races it
// on the same revision and can lose, leaving the chat filed in the project Undo deleted.
it('create-and-move resolves only once the assignment has landed', async () => {
  recordPortalBackendProjectSupport(owner, true)
  $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])
  const created = { id: 'p_new', name: 'New' }
  requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
    method === 'projects.create' ? { project: created } : { projects: method === 'projects.list' ? [created] : [] }
  )

  let land: (value: unknown) => void = () => {}
  setSessionProjectMembershipRemote.mockImplementation(
    () =>
      new Promise(resolve => {
        land = resolve
      })
  )

  let resolved = false

  const creating = createPortalProjectSynced(owner, 'New', { moveSessionId: 's-1' }).then(result => {
    resolved = true

    return result
  })

  await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1))
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(resolved).toBe(false)

  land({ ok: true, project_id: 'p_new', revision: 2 })

  expect((await creating)?.project.id).toBe('p_new')
  expect(shownProject('s-1')).toBe('p_new')
})

// A timeout or lost reply may come after the backend committed the assignment, or before anything was
// sent: the chat's stored membership tells which. Undo restores only a move that happened.
it.each([
  ['a definitive rejection', new Error('409 revision_conflict'), 'p_new', true],
  ['a timeout after the assignment committed', new Error('Request timed out'), 'p_new', undefined],
  ['a timeout before anything was sent', new Error('Request timed out'), 'p_other', true],
  ['a timeout whose check also fails', new Error('Request timed out'), new Error('offline'), true]
])('create-and-move reports whether the chat moved after %s', async (_label, error, stored, refused) => {
  recordPortalBackendProjectSupport(owner, true)
  $sessions.set([{ id: 's-1', profile: 'default', project_id: null, started_at: 1 } as SessionInfo])
  requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
    method === 'projects.create' ? { project: { id: 'p_new', name: 'New' } } : { projects: [] }
  )
  setSessionProjectMembershipRemote.mockRejectedValue(error)

  if (stored instanceof Error) {
    getSessionMutationSnapshot.mockRejectedValue(stored)
  } else {
    getSessionMutationSnapshot.mockResolvedValue({ exists: true, project_id: stored, runtime_revision: 3 })
  }

  const created = await createPortalProjectSynced(owner, 'New', { moveSessionId: 's-1' })

  expect(created?.moveRefused).toBe(refused)
})
