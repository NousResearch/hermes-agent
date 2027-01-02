import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { renameProfile } from '@/hermes'
import { marketSkipKey } from '@/lib/market-skip-prefs'
import { $hiddenSidebarAgents, agentSidebarKey, setSidebarAgentHidden } from '@/store/agent-sidebar-preferences'
import { openedOrigin, recentPagesOwner, recordRecentPage } from '@/store/browser-recents'
import { gatewayRouteState, requestGatewayForAgent, retireLocalProfileGateways } from '@/store/gateway'
import {
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  capturePortalSyncEpoch,
  isPortalSyncCurrent,
  portalProjectCacheKey,
  setPortalNonExplicitShelfSessions,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import { syncPortalAgentProjects } from '@/store/portal-projects-sync'
import { $profileColors, $profileOrder } from '@/store/profile'
import { migrateRemoteAgentTabs, migrateTilesForProfile } from '@/store/session-states'

import { RenameProfileDialog } from './rename-profile-dialog'

// Pins the rename half of the deleted-profile-resurrection class (#88638 fixed
// the delete half): a retained renderer socket for the OLD profile name must be
// retired BEFORE the rename PATCH tears down its backend, or the socket's
// reconnect loop respawns the old-name backend and recreates the directory the
// rename just moved.

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  setApiRequestConnection(null)
  window.localStorage.clear()
  $hiddenSidebarAgents.set([])
  $portalNonExplicitShelfSessions.set({})
  $portalProjectSessions.set({})
})

vi.mock('@/hermes', () => ({
  renameProfile: vi.fn(async () => ({ name: 'renamed', ok: true, path: '/x' })),
  setApiRequestProfile: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    activeGatewayConnectionId: vi.fn(() => 'local'),
    gatewayRouteState: vi.fn(() => ({
      gateway: { projectSessionsPaging: true, waitForCapabilities: async () => undefined },
      open: true
    })),
    requestGatewayForAgent: vi.fn(),
    retireLocalProfileGateways: vi.fn()
  }
})

vi.mock('@/store/session-states', () => ({
  migrateRemoteAgentTabs: vi.fn(),
  migrateTilesForProfile: vi.fn()
}))

it.each([undefined, { connectionId: 'local', profile: 'selena' }])(
  'retires old local gateways before renaming and migrates ownership (owner: %j)',
  async owner => {
    const order: string[] = []

    vi.mocked(retireLocalProfileGateways).mockImplementationOnce(() => {
      order.push('retire')
    })
    vi.mocked(renameProfile).mockImplementationOnce(async () => {
      order.push('rename')

      return { name: 'renamed', ok: true, path: '/x' }
    })

    render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open owner={owner} />)

    fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
    fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

    await waitFor(() => expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', ...(owner ? [owner] : [])))
    expect(retireLocalProfileGateways).toHaveBeenCalledWith('selena')
    expect(order).toEqual(['retire', 'rename'])
    expect(migrateTilesForProfile).toHaveBeenCalledWith('selena', 'renamed')
  }
)

it("moves a remote agent's visited pages and leaves the same-named local agent's", async () => {
  recordRecentPage(recentPagesOwner('selena', 'studio'), 'http://there/')
  recordRecentPage(recentPagesOwner('selena', 'local'), 'http://here/')

  render(
    <RenameProfileDialog
      currentName="selena"
      onClose={vi.fn()}
      open
      owner={{ connectionId: 'studio', profile: 'selena' }}
    />
  )
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /rename/i }))

  await waitFor(() => expect(openedOrigin(recentPagesOwner('renamed', 'studio'), 'there')).toBe('http://there'))
  expect(openedOrigin(recentPagesOwner('selena', 'studio'), 'there')).toBeNull()
  expect(openedOrigin(recentPagesOwner('selena', 'local'), 'here')).toBe('http://here')
})

it('does not retire gateways when validation rejects the submit', async () => {
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open />)

  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() => expect(screen.getByText('Name is required.')).toBeTruthy())
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(renameProfile).not.toHaveBeenCalled()
})

it('moves a remote hidden preference and rekeys Portal project/shelf state without changing the same-named local agent', async () => {
  const remote = { connectionId: 'remote', profile: 'selena' }
  const local = { connectionId: null, profile: 'selena' }
  const shelfRow = {
    cwd: '/repo',
    ended_at: null,
    id: 'remote-shelf-1',
    input_tokens: 0,
    is_active: true,
    last_active: 1_700_000_010,
    message_count: 1,
    model: 'test-model',
    output_tokens: 0,
    preview: 'preview',
    source: 'desktop',
    started_at: 1_700_000_010,
    title: 'Remote active chat',
    tool_call_count: 0
  }
  setSidebarAgentHidden(remote, true)
  setSidebarAgentHidden(local, true)
  setPortalNonExplicitShelfSessions(remote, [shelfRow])
  setPortalProjectSessionsLoaded(remote, 'p_r', [], [], 5, {
    hasMore: true,
    nextCursor: 'c-1',
    shelfSessions: [shelfRow]
  })
  const syncEpoch = capturePortalSyncEpoch(remote)

  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open owner={remote} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
  await waitFor(() =>
    expect($hiddenSidebarAgents.get()).toEqual([
      agentSidebarKey({ ...remote, profile: 'renamed' }),
      agentSidebarKey(local)
    ])
  )
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(remote)]).toBeUndefined()
  expect($portalProjectSessions.get()[portalProjectCacheKey(remote, 'p_r')]).toBeUndefined()
  expect($portalProjectSessions.get()[portalProjectCacheKey({ ...remote, profile: 'renamed' }, 'p_r')]).toBeUndefined()
  expect(isPortalSyncCurrent(remote, syncEpoch)).toBe(false)
})

it.each(['owner', 'scope'])(
  'moves optional plugin skips with a remote rename (%s), never the local ones',
  async kind => {
    const remote = { connectionId: 'remote', profile: 'selena' }
    const storage = window.localStorage
    storage.setItem(marketSkipKey('remote', 'selena'), '{"art":"skipped"}')
    storage.setItem(marketSkipKey('local', 'selena'), '{"art":"local"}')
    storage.setItem(marketSkipKey('local', 'renamed'), '{"art":"other local"}')

    const route = kind === 'owner' ? { owner: remote } : { scope: remote }
    render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open {...route} />)
    fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
    fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
    await waitFor(() => expect(storage.getItem(marketSkipKey('remote', 'renamed'))).toBe('{"art":"skipped"}'))
    expect(storage.getItem(marketSkipKey('remote', 'selena'))).toBeNull()
    expect(storage.getItem(marketSkipKey('local', 'selena'))).toBe('{"art":"local"}')
    expect(storage.getItem(marketSkipKey('local', 'renamed'))).toBe('{"art":"other local"}')
  }
)

const pick = (connectionId: string) => ({ connectionId, profile: 'selena' })

// The rail names no machine for the window's own agents, and names it for the fleet's; an agent page always does.
it.each([
  ['rail, on this device', 'local', {}, 'local'],
  ['rail, on Studio', 'studio', {}, 'studio'],
  ["fleet, this device's agent while on Studio", 'studio', { scope: pick('local') }, 'local'],
  ["fleet, Studio's agent while on this device", 'local', { scope: pick('studio') }, 'studio'],
  ["agent page, this device's agent while on Studio", 'studio', { owner: pick('local') }, 'local']
])('moves the state of the machine the rename runs on (%s)', async (_from, windowOn, target, machine) => {
  setApiRequestConnection(windowOn)
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open {...target} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() =>
    machine === 'local'
      ? expect(migrateTilesForProfile).toHaveBeenCalledWith('selena', 'renamed')
      : expect(migrateRemoteAgentTabs).toHaveBeenCalledWith({ connectionId: machine, from: 'selena', to: 'renamed' })
  )
  expect(machine === 'local' ? migrateRemoteAgentTabs : migrateTilesForProfile).not.toHaveBeenCalled()
  expect(vi.mocked(retireLocalProfileGateways).mock.calls).toEqual(machine === 'local' ? [['selena']] : [])
})

it('invalidates and rekeys remote Portal shelf/project state for scope-only callers (fleet profile switcher) and discards pending tree replies (A1)', async () => {
  const remoteScope = { connectionId: 'remote', profile: 'selena' }
  const shelfRow = {
    cwd: '/repo',
    ended_at: null,
    id: 'scope-shelf-1',
    input_tokens: 0,
    is_active: true,
    last_active: 1_700_000_010,
    message_count: 1,
    model: 'test-model',
    output_tokens: 0,
    preview: 'preview',
    source: 'desktop',
    started_at: 1_700_000_010,
    title: 'Remote scoped chat',
    tool_call_count: 0
  }
  setPortalNonExplicitShelfSessions(remoteScope, [shelfRow])
  setPortalProjectSessionsLoaded(remoteScope, 'p_scope', [shelfRow], ['scope-shelf-1'], 5, {
    hasMore: true,
    nextCursor: 'c-1',
    shelfSessions: [shelfRow]
  })

  let resolveList!: (v: unknown) => void
  let resolveTree!: (v: unknown) => void
  let markListCalled!: () => void
  let markTreeCalled!: () => void
  const listCalled = new Promise<void>(r => {
    markListCalled = r
  })
  const treeCalled = new Promise<void>(r => {
    markTreeCalled = r
  })

  vi.mocked(gatewayRouteState).mockReturnValue({
    gateway: { projectSessionsPaging: true, waitForCapabilities: async () => undefined } as never,
    key: 'remote::selena',
    open: true
  })
  vi.mocked(requestGatewayForAgent).mockImplementation((_conn, _prof, method) => {
    if (method === 'projects.list') {
      markListCalled()
      return new Promise(resolve => {
        resolveList = resolve
      })
    }
    markTreeCalled()
    return new Promise(resolve => {
      resolveTree = resolve
    })
  })

  const pendingSync = syncPortalAgentProjects(remoteScope)
  await Promise.all([listCalled, treeCalled])

  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open scope={remoteScope} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
  await waitFor(() => expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', remoteScope))

  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(remoteScope)]).toBeUndefined()
  expect($portalProjectSessions.get()[portalProjectCacheKey(remoteScope, 'p_scope')]).toBeUndefined()

  resolveList({ projects: [{ id: 'p_scope', name: 'Scoped' }] })
  resolveTree({
    projects: [
      {
        hasMore: true,
        id: '__no_project__',
        isNoProject: true,
        label: 'Home',
        nextCursor: 'c-late',
        previewSessions: [],
        repos: [],
        sessionCount: 5,
        sessionIds: ['scope-shelf-1'],
        shelfSessions: [shelfRow]
      }
    ]
  })
  await pendingSync

  // Late reply for the pre-rename remote scope must not repopulate the old profile's shelf cache.
  expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(remoteScope)]).toBeUndefined()
})

it('a remote rename moves its tabs and leaves the same-named local agent alone', async () => {
  const owner = { connectionId: 'studio', profile: 'selena' }
  $profileOrder.set(['selena'])
  $profileColors.set({ selena: 'coral' })
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open owner={owner} />)

  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() =>
    expect(migrateRemoteAgentTabs).toHaveBeenCalledWith({ connectionId: 'studio', from: 'selena', to: 'renamed' })
  )
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect($profileOrder.get()).toEqual(['selena'])
  expect($profileColors.get()).toEqual({ selena: 'coral' })
})

it.each([
  [
    `400: {"detail":"A profile named 'iris' already exists. Switch to it with \`hermes profile use iris\`, see all profiles with \`hermes profile list\`, or choose a different name."}`,
    'That name is already used.'
  ],
  ['500: {"detail":"a running gateway still owns this profile"}', 'a running gateway still owns this profile']
])('a refused rename says why in plain words and moves nothing', async (refusal, shown) => {
  vi.mocked(renameProfile).mockRejectedValueOnce(
    new Error(`Error invoking remote method 'hermes:api': Error: ${refusal}`)
  )
  render(
    <RenameProfileDialog
      currentName="selena"
      onClose={vi.fn()}
      open
      owner={{ connectionId: 'local', profile: 'selena' }}
    />
  )

  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'iris' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  expect(await screen.findByText(shown)).toBeTruthy()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
})
