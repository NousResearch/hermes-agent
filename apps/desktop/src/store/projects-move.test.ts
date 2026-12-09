// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type * as GatewayStore from '@/store/gateway'

const gwRequest = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()
let activeConnection: null | string = 'local'
let gatewayOpens = true
let onEnsureOpen: (() => void) | undefined
// One gateway object for the window, created before the hoisted mocks run.
const gateway = vi.hoisted(() => ({ request: (...args: unknown[]): unknown => gwRequest(...args) }))

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGateway: () => gateway,
  activeGatewayConnectionId: () => activeConnection,
  ensureActiveGatewayOpen: async () => {
    onEnsureOpen?.()

    return gatewayOpens ? gateway : null
  }
}))

import { $portalProjectBackendSupport, recordPortalBackendProjectSupport } from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $projects, $projectTree, moveSessionToProject } from '@/store/projects'
import { $sessions } from '@/store/session'

const owner = { connectionId: 'local', profile: 'default' }

beforeEach(() => {
  activeConnection = 'local'
  gatewayOpens = true
  onEnsureOpen = undefined
  $portalProjectBackendSupport.set({})
  $activeGatewayProfile.set('default')
  $projects.set([])
  $projectTree.set([])
  $sessions.set([])
  gwRequest.mockReset()
  setSessionProjectMembershipRemote.mockReset()
})

describe('Classic moveSessionToProject ordering and membership sync', () => {
  it('reports a gateway that will not open as not connected, not as an owner change', async () => {
    gatewayOpens = false
    $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
    $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])

    await expect(moveSessionToProject('s-1', 'p_app')).rejects.toThrow('Hermes gateway is not connected')
    expect(gwRequest).not.toHaveBeenCalled()
    expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()
  })

  it('runs session.workspace.move first, then sets explicit project_id on project_id-capable backends', async () => {
    recordPortalBackendProjectSupport(owner, true)
    $projectTree.set([
      { id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 },
      { id: '/work/auto', isAuto: true, label: 'auto', path: '/work/auto', repos: [], sessionCount: 0 }
    ])
    $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])

    const callOrder: string[] = []
    gwRequest.mockImplementation(async (method: string) => {
      callOrder.push(method)

      if (method === 'session.workspace.move') {
        return { branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' }
      }

      return { projects: [] }
    })
    setSessionProjectMembershipRemote.mockImplementation(async (_id: string, membership: unknown) => {
      callOrder.push(`membership:${JSON.stringify(membership)}`)

      return { ok: true, project_id: 'p_app', revision: 2 }
    })

    await moveSessionToProject('s-1', 'p_app')

    expect(callOrder.slice(0, 2)).toEqual([
      'session.workspace.move',
      'membership:{"project_id":"p_app","state":"assigned"}'
    ])
    expect($sessions.get()[0]).toMatchObject({ cwd: '/work/app', project_id: 'p_app' })

    // Moving to an isAuto repo clears explicit project_id back to auto (NULL).
    callOrder.length = 0
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: null, revision: 3 })
    await moveSessionToProject('s-1', '/work/auto')
    expect(setSessionProjectMembershipRemote).toHaveBeenLastCalledWith(
      's-1',
      { state: 'auto' },
      { connectionId: 'local', profile: 'default' }
    )
    expect($sessions.get()[0].project_id).toBeNull()
  })

  it('aborts on session_busy before attempting any membership edit', async () => {
    recordPortalBackendProjectSupport(owner, true)
    $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
    $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: 'p_old', started_at: 1 } as never])
    const busyErr = Object.assign(new Error('busy'), { data: { reason: 'session_busy' } })
    gwRequest.mockRejectedValueOnce(busyErr)

    await expect(moveSessionToProject('s-1', 'p_app')).rejects.toThrow()
    expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()
    expect($sessions.get()[0]).toMatchObject({ cwd: '/work/old', project_id: 'p_old' })
  })

  it('keeps committed cwd and reports partial completion if the second membership write fails', async () => {
    recordPortalBackendProjectSupport(owner, true)
    $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
    $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])
    gwRequest.mockImplementation(async (method: string) => {
      if (method === 'session.workspace.move') {
        return { branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' }
      }

      return { projects: [] }
    })
    setSessionProjectMembershipRemote.mockRejectedValueOnce(new Error('409 revision_conflict'))

    await expect(moveSessionToProject('s-1', 'p_app')).rejects.toThrow(
      /Moved chat folder, but failed to update project membership/
    )
    expect($sessions.get()[0].cwd).toBe('/work/app')
  })
})

it('keeps the membership write and cache patch on the machine that ran the move when the user switches mid-move', async () => {
  recordPortalBackendProjectSupport(owner, true)
  $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
  $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])
  let finishMove: ((payload: unknown) => void) | undefined
  gwRequest.mockImplementation((method: string) =>
    method === 'session.workspace.move'
      ? new Promise(resolve => {
          finishMove = resolve
        })
      : Promise.resolve({ projects: [] })
  )
  setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_app', revision: 2 })

  const moving = moveSessionToProject('s-1', 'p_app')
  await vi.waitFor(() => expect(finishMove).toBeDefined())
  // The window switches to another machine whose list holds a same-id copy of the chat.
  activeConnection = 'remote-b'
  $sessions.set([{ cwd: '/elsewhere', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])
  finishMove?.({ branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' })
  await moving

  expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith(
    's-1',
    { project_id: 'p_app', state: 'assigned' },
    { connectionId: 'local', profile: 'default' }
  )
  expect($sessions.get()[0]).toMatchObject({ cwd: '/elsewhere', project_id: null })
})

it.each([
  [
    'machine',
    () => {
      activeConnection = 'remote-b'
    }
  ],
  ['profile', () => $activeGatewayProfile.set('research')]
])('runs no part of a Classic move when the %s switches while its gateway opens', async (_what, switchOwner) => {
  recordPortalBackendProjectSupport(owner, true)
  $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
  $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])
  gwRequest.mockResolvedValue({ branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' })
  onEnsureOpen = switchOwner

  await expect(moveSessionToProject('s-1', 'p_app')).rejects.toThrow()

  expect(gwRequest).not.toHaveBeenCalledWith('session.workspace.move', expect.anything())
  expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()
})

it("leaves a same-id copy tagged with another machine's connection alone", async () => {
  recordPortalBackendProjectSupport(owner, true)
  $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
  $sessions.set([
    { cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 },
    { connection_id: 'remote-b', cwd: '/b/old', id: 's-1', profile: 'default', project_id: 'p_b', started_at: 1 }
  ] as never)
  gwRequest.mockResolvedValue({ branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' })
  setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_app', revision: 2 })

  await moveSessionToProject('s-1', 'p_app', 'default')

  expect($sessions.get()[0]).toMatchObject({ cwd: '/work/app', project_id: 'p_app' })
  expect($sessions.get()[1]).toMatchObject({ cwd: '/b/old', project_id: 'p_b' })
})

it("patches only the moved chat's row, not a same-id copy in another profile", async () => {
  recordPortalBackendProjectSupport(owner, true)
  $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
  $sessions.set([
    { cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 },
    { cwd: '/research/old', id: 's-1', profile: 'research', project_id: 'p_research', started_at: 1 }
  ] as never)
  gwRequest.mockResolvedValue({ branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' })
  setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_app', revision: 2 })

  await moveSessionToProject('s-1', 'p_app', 'default')

  expect($sessions.get()[0]).toMatchObject({ cwd: '/work/app', project_id: 'p_app' })
  expect($sessions.get()[1]).toMatchObject({ cwd: '/research/old', project_id: 'p_research' })
})

// A null connection id is the window's own route, which the REST helper resolves when it sends.
it('refuses the membership write when the window leaves its unnamed route during the move', async () => {
  activeConnection = null
  recordPortalBackendProjectSupport({ connectionId: null, profile: 'default' }, true)
  $projectTree.set([{ id: 'p_app', isAuto: false, label: 'App', path: '/work/app', repos: [], sessionCount: 0 }])
  $sessions.set([{ cwd: '/work/old', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never])
  gwRequest.mockImplementation(async (method: string) => {
    if (method === 'session.workspace.move') {
      activeConnection = 'remote-b'

      return { branch: 'main', cwd: '/work/app', git_repo_root: '/work/app' }
    }

    return { projects: [] }
  })

  await expect(moveSessionToProject('s-1', 'p_app')).rejects.toThrow(/Moved chat folder/)

  expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()
})
