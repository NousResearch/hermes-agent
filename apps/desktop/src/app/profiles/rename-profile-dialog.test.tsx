import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { renameProfile } from '@/hermes'
import { $hiddenSidebarAgents, agentSidebarKey, setSidebarAgentHidden } from '@/store/agent-sidebar-preferences'
import {
  activeGatewayConnectionId,
  gatewayRouteState,
  requestGatewayForAgent,
  retireLocalProfileGateways
} from '@/store/gateway'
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
import { readSavedMessages, setMessageSaved } from '@/store/saved-messages'
import { migrateTilesForProfile } from '@/store/session-states'

import { RenameProfileDialog } from './rename-profile-dialog'

// Pins the rename half of the deleted-profile-resurrection class (#88638 fixed
// the delete half): a retained renderer socket for the OLD profile name must be
// retired BEFORE the rename PATCH tears down its backend, or the socket's
// reconnect loop respawns the old-name backend and recreates the directory the
// rename just moved.

afterEach(() => {
  cleanup()
  localStorage.clear()
  vi.clearAllMocks()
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

it('moves only local bookmarks on a fleet rename while a remote gateway is active', async () => {
  const state = await vi.importActual<{ migrateTilesForProfile: typeof migrateTilesForProfile }>(
    '@/store/session-states'
  )
  vi.mocked(migrateTilesForProfile).mockImplementationOnce(state.migrateTilesForProfile)
  vi.mocked(activeGatewayConnectionId).mockReturnValue('studio')
  const scope = { connectionId: 'local', profile: 'selena' }
  const remote = { connectionId: 'studio', profile: 'selena' }
  const row = { sessionId: 'same', rowId: 1, role: 'user' as const, timestamp: 1, title: 'title', preview: 'local' }
  const other = { ...row, preview: 'remote' }
  setMessageSaved(scope, row, true)
  setMessageSaved(remote, other, true)
  try {
    render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open scope={scope} />)
    fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
    fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
    await waitFor(() => expect(readSavedMessages({ ...scope, profile: 'renamed' })).toEqual([row]))
    expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', scope)
    expect(retireLocalProfileGateways).toHaveBeenCalledWith('selena')
    expect(readSavedMessages(scope)).toEqual([])
    expect(readSavedMessages(remote)).toEqual([other])
    expect(readSavedMessages({ ...remote, profile: 'renamed' })).toEqual([])
  } finally {
    vi.mocked(activeGatewayConnectionId).mockReturnValue('local')
  }
})

it('keeps local state untouched when a fleet rename targets a remote gateway', async () => {
  const scope = { connectionId: 'studio', profile: 'selena' }
  const local = { connectionId: 'local', profile: 'selena' }
  const localShelf = {
    cwd: '/repo',
    ended_at: null,
    id: 'local-shelf-1',
    input_tokens: 0,
    is_active: true,
    last_active: 1_700_000_010,
    message_count: 1,
    model: 'test-model',
    output_tokens: 0,
    preview: 'preview',
    source: 'desktop',
    started_at: 1_700_000_010,
    title: 'Local shelf chat',
    tool_call_count: 0
  }
  setSidebarAgentHidden(local, true)
  setPortalNonExplicitShelfSessions(local, [localShelf])
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open scope={scope} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
  await waitFor(() => expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', scope))
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  expect($hiddenSidebarAgents.get()).toEqual([agentSidebarKey(local)])
  expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(local)]).toHaveLength(1)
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

it.each(['owner', 'scope', 'ambient'])('isolates remote bookmark rename on name reuse (%s)', async kind => {
  const remote = { connectionId: 'studio', profile: 'selena' }
  const local = { connectionId: 'local', profile: 'selena' }
  const row = { sessionId: 'same', rowId: 1, role: 'user' as const, timestamp: 1, title: 'title', preview: 'private' }
  setMessageSaved(local, row, true)
  setMessageSaved(remote, row, true)
  if (kind === 'ambient') {
    vi.mocked(activeGatewayConnectionId).mockReturnValueOnce(remote.connectionId)
  }
  const props = kind === 'owner' ? { owner: remote } : kind === 'scope' ? { scope: remote } : {}
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open {...props} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
  await waitFor(() =>
    expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', ...(kind === 'ambient' ? [] : [remote]))
  )
  expect(readSavedMessages({ ...remote, profile: 'renamed' })).toEqual([row])
  expect(readSavedMessages(remote)).toEqual([])
  expect(readSavedMessages(local)).toEqual([row])
})
