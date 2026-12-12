import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { renameProfile, setProfileDisplayName } from '@/hermes'
import { $hiddenSidebarAgents, agentSidebarKey, setSidebarAgentHidden } from '@/store/agent-sidebar-preferences'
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
import { migrateTilesForProfile } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { RenameProfileDialog } from './rename-profile-dialog'

// Pins the rename half of the deleted-profile-resurrection class (#88638 fixed
// the delete half): a retained renderer socket for the OLD profile name must be
// retired BEFORE the rename PATCH tears down its backend, or the socket's
// reconnect loop respawns the old-name backend and recreates the directory the
// rename just moved.

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $shellChoice.set(null)
  $hiddenSidebarAgents.set([])
  $portalNonExplicitShelfSessions.set({})
  $portalProjectSessions.set({})
})

vi.mock('@/hermes', () => ({
  renameProfile: vi.fn(async () => ({ name: 'renamed', ok: true, path: '/x' })),
  setApiRequestProfile: vi.fn(),
  setProfileDisplayName: vi.fn(async () => ({ display_name: 'Selena', name: 'selena', ok: true, path: '/x' }))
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

it('opens a named agent on the name people read in the redesign and saves only that label', async () => {
  $shellChoice.set(true)
  const owner = { connectionId: 'local', profile: 'giles' }
  const onRenamed = vi.fn()

  render(
    <RenameProfileDialog currentName="giles" displayName="Rupert Giles" onClose={vi.fn()} onRenamed={onRenamed} open owner={owner} />
  )

  const field = screen.getByLabelText(/display name/i) as HTMLInputElement
  expect(field.value).toBe('Rupert Giles')
  fireEvent.change(field, { target: { value: 'Giles' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() => expect(setProfileDisplayName).toHaveBeenCalledWith('giles', 'Giles', owner))
  // The id did not move: no teardown, no cache migration, and the caller keeps the same id.
  expect(renameProfile).not.toHaveBeenCalled()
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  await waitFor(() => expect(onRenamed).toHaveBeenCalledWith('giles'))
})

it('keeps the id rename one click away from the display-name mode', async () => {
  $shellChoice.set(true)

  render(<RenameProfileDialog currentName="giles" displayName="Rupert Giles" onClose={vi.fn()} open />)

  fireEvent.click(screen.getByRole('button', { name: /change the id instead/i }))
  const idField = screen.getByLabelText(/new name/i) as HTMLInputElement
  expect(idField.value).toBe('giles')
  fireEvent.change(idField, { target: { value: 'librarian' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() => expect(renameProfile).toHaveBeenCalledWith('giles', 'librarian'))
  expect(setProfileDisplayName).not.toHaveBeenCalled()
  expect(retireLocalProfileGateways).toHaveBeenCalledWith('giles')
})

it('lets an agent without a label switch to a display name without touching the id', async () => {
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open />)

  fireEvent.click(screen.getByRole('button', { name: /change the display name instead/i }))
  fireEvent.change(screen.getByLabelText(/display name/i), { target: { value: 'Sélena Kyle' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() => expect(setProfileDisplayName).toHaveBeenCalledWith('selena', 'Sélena Kyle'))
  expect(renameProfile).not.toHaveBeenCalled()
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
})

it('shows a failed display-name save in the dialog', async () => {
  $shellChoice.set(true)
  vi.mocked(setProfileDisplayName).mockRejectedValueOnce(new Error('Display name too long (65 chars, max 64).'))

  render(<RenameProfileDialog currentName="giles" displayName="Giles" onClose={vi.fn()} open />)

  fireEvent.change(screen.getByLabelText(/display name/i), { target: { value: 'x'.repeat(65) } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))

  await waitFor(() => expect(screen.getByText('Display name too long (65 chars, max 64).')).toBeTruthy())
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

it('treats any scope as another gateway: nothing local retired, migrated or moved', async () => {
  const scope = { connectionId: 'local', profile: 'selena' }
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
  setSidebarAgentHidden(scope, true)
  setPortalNonExplicitShelfSessions(scope, [localShelf])
  render(<RenameProfileDialog currentName="selena" onClose={vi.fn()} open scope={scope} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
  await waitFor(() => expect(renameProfile).toHaveBeenCalledWith('selena', 'renamed', scope))
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect(migrateTilesForProfile).not.toHaveBeenCalled()
  expect($hiddenSidebarAgents.get()).toEqual([agentSidebarKey(scope)])
  expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(scope)]).toHaveLength(1)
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
