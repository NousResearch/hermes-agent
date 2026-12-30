import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type * as HermesApi from '@/hermes'
import { deleteProfile } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import { activeGatewayConnectionId, retireLocalProfileGateways } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { readSavedMessages, setMessageSaved } from '@/store/saved-messages'
import { setConnection } from '@/store/session'
import { $sessionTiles, openSessionTile } from '@/store/session-states'

import { DeleteProfileDialog } from './delete-profile-dialog'

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), deleteProfile: vi.fn() }))
vi.mock('@/store/gateway', async importOriginal => {
  const original = await importOriginal<typeof GatewayStore>()

  return {
    ...original,
    activeGatewayConnectionId: vi.fn(original.activeGatewayConnectionId),
    retireLocalProfileGateways: vi.fn()
  }
})
vi.mock('@/components/ui/confirm-dialog', () => ({
  ConfirmDialog: ({ onConfirm }: { onConfirm: () => Promise<void> }) => (
    <button onClick={() => void onConfirm()}>Delete</button>
  )
}))
afterEach(() => {
  cleanup()
  localStorage.clear()
  vi.clearAllMocks()
})

const local = (profile: string) =>
  ({ baseUrl: 'http://localhost:8000', connectionId: 'local', mode: 'local', profile }) as HermesConnection

async function confirmDelete(element: React.ReactElement) {
  vi.mocked(deleteProfile).mockResolvedValueOnce({ ok: true, path: '/agent' })
  render(element)
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Delete' })))
}

it('drops a Bot tile that targets the deleted profile under another name when the delete has no owner', async () => {
  setConnection(local('default'))
  $sessionTiles.set([])
  openSessionTile('alias-bot', 'right', undefined, undefined, {
    workspaceMode: 'bots',
    ownerRoute: { connectionId: 'local', profile: 'alias', targetProfile: 'doomed' }
  })
  await confirmDelete(<DeleteProfileDialog onClose={() => {}} open profile={{ name: 'doomed', path: '/agent' }} />)
  expect(deleteProfile).toHaveBeenCalledWith('doomed')
  // Left behind, it restores on relaunch and dials the deleted profile's backend back to life.
  expect($sessionTiles.get()).toEqual([])
})

// HADESK-57: an unscoped delete goes to this window's gateway. While that is a remote machine, a
// same-named profile on this device keeps its gateways running.
it('retires no local gateway for an unscoped delete while a remote machine is active', async () => {
  setConnection({
    baseUrl: 'https://remote.example',
    connectionId: 'remote',
    mode: 'remote',
    profile: 'doomed'
  } as HermesConnection)
  $activeGatewayProfile.set('doomed')
  vi.mocked(activeGatewayConnectionId).mockReturnValueOnce('remote')

  try {
    await confirmDelete(<DeleteProfileDialog onClose={() => {}} open profile={{ name: 'doomed', path: '/agent' }} />)
    expect(deleteProfile).toHaveBeenCalledWith('doomed')
    expect(retireLocalProfileGateways).not.toHaveBeenCalled()
    // The window was on the deleted agent, so it still moves to the default one.
    expect($activeGatewayProfile.get()).toBe('default')
  } finally {
    setConnection(local('default'))
  }
})

it('drops only local bookmarks on a fleet delete while a remote gateway is active', async () => {
  const scope = { connectionId: 'local', profile: 'selena' }
  const remote = { connectionId: 'studio', profile: 'selena' }
  const row = { sessionId: 'same', rowId: 1, role: 'user' as const, timestamp: 1, title: 'title', preview: 'local' }
  const other = { ...row, preview: 'remote' }
  setMessageSaved(scope, row, true)
  setMessageSaved(remote, other, true)
  setConnection({
    connectionId: 'studio',
    mode: 'remote',
    profile: 'selena',
    baseUrl: 'https://remote.example'
  } as HermesConnection)
  $activeGatewayProfile.set('selena')
  try {
    await confirmDelete(
      <DeleteProfileDialog onClose={vi.fn()} open profile={{ name: 'selena', path: '/agent' }} scope={scope} />
    )
    expect(deleteProfile).toHaveBeenCalledWith('selena', scope)
    expect(readSavedMessages(scope)).toEqual([])
    expect(readSavedMessages(remote)).toEqual([other])
    expect($activeGatewayProfile.get()).toBe('selena')
  } finally {
    setConnection(local('default'))
    $activeGatewayProfile.set('default')
  }
})

it('treats any scope as another gateway: nothing local retired and the window keeps its agent', async () => {
  setConnection(local('doomed'))
  $activeGatewayProfile.set('doomed')
  await confirmDelete(
    <DeleteProfileDialog
      onClose={() => {}}
      open
      profile={{ name: 'doomed', path: '/agent' }}
      scope={{ connectionId: 'local', profile: 'doomed' }}
    />
  )
  expect(retireLocalProfileGateways).not.toHaveBeenCalled()
  expect($activeGatewayProfile.get()).toBe('doomed')
})

it('retires a local owner and moves the window off the agent it deleted', async () => {
  setConnection(local('doomed'))
  $activeGatewayProfile.set('doomed')
  await confirmDelete(
    <DeleteProfileDialog
      onClose={() => {}}
      open
      owner={{ connectionId: 'local', profile: 'doomed' }}
      profile={{ name: 'doomed', path: '/agent' }}
    />
  )
  expect(retireLocalProfileGateways).toHaveBeenCalledWith('doomed')
  expect(deleteProfile).toHaveBeenCalledWith('doomed', { connectionId: 'local', profile: 'doomed' })
  expect($activeGatewayProfile.get()).toBe('default')
})

it('deletes only the captured gateway owner when a same-named agent is foreground at completion', async () => {
  const profile = 'delete-owner-regression'
  const local = { baseUrl: 'http://localhost:8000', connectionId: 'local', mode: 'local', profile } as HermesConnection

  const remote = {
    baseUrl: 'https://remote.example',
    connectionId: 'remote',
    mode: 'remote',
    profile
  } as HermesConnection

  setConnection(local)
  $activeGatewayProfile.set(profile)
  $sessionTiles.set([])
  openSessionTile('keep-local', 'right', undefined, undefined, {
    workspaceMode: 'sessions',
    ownerRoute: { connectionId: 'local', profile }
  })
  setConnection(remote)
  openSessionTile('delete-remote', 'right', undefined, undefined, {
    workspaceMode: 'sessions',
    ownerRoute: { connectionId: 'remote', profile }
  })
  const { promise, resolve: finish } = Promise.withResolvers<{ ok: boolean; path: string }>()
  vi.mocked(deleteProfile).mockReturnValueOnce(promise)
  render(
    <DeleteProfileDialog
      onClose={() => {}}
      open
      profile={{ name: profile, path: '/remote/agent' }}
      scope={{ connectionId: 'remote', profile }}
    />
  )
  fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
  setConnection(local)
  await act(async () => finish({ ok: true, path: '/remote/agent' }))
  expect(deleteProfile).toHaveBeenCalledWith(profile, { connectionId: 'remote', profile })
  expect($activeGatewayProfile.get()).toBe(profile)
  expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['keep-local'])
  // The redesign's tabs belong to the window, so the kept one stays on either machine.
  setConnection(remote)
  expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['keep-local'])
})

it.each(['owner', 'scope', 'ambient'])('isolates remote bookmark delete on name reuse (%s)', async kind => {
  const remote = { connectionId: 'studio', profile: 'selena' }
  const local = { connectionId: 'local', profile: 'selena' }
  const row = { sessionId: 'same', rowId: 1, role: 'user' as const, timestamp: 1, title: 'title', preview: 'private' }
  setMessageSaved(local, row, true)
  setMessageSaved(remote, row, true)
  if (kind === 'ambient') {
    vi.mocked(activeGatewayConnectionId).mockReturnValueOnce(remote.connectionId)
  }
  const props = kind === 'owner' ? { owner: remote } : kind === 'scope' ? { scope: remote } : {}
  await confirmDelete(
    <DeleteProfileDialog onClose={vi.fn()} open profile={{ name: 'selena', path: '/agent' }} {...props} />
  )
  expect(readSavedMessages(remote)).toEqual([])
  expect(readSavedMessages(local)).toEqual([row])
})
