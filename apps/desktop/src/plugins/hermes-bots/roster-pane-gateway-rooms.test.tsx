/**
 * The Bots pane with only its gateway transport mocked. The bot list
 * (`profiles.list` / `host.agents`) failing must not hide gateway Group Chats
 * that `groups.list_all` returned: rooms are part of the list, so the pane shows
 * them instead of the bot-list error, with no Refresh button.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { translateBotsIn } from './i18n-test-helper'

const { request, requestProfile, shell } = vi.hoisted(() => ({ request: vi.fn(), requestProfile: vi.fn(), shell: { portal: true } }))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      agents: vi.fn(async () => { throw new Error('profiles.list exploded') }),
      request,
      requestProfile,
      state: { ...sdk.host.state, connectionId: atom<null | string>('local'), gateway: atom('open'), profile: atom('default') }
    },
    usePluginI18n: () => translateBotsIn('en'),
    usePortalShell: () => shell.portal
  }
})

import { BotsPane } from './roster-pane'

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  shell.portal = true
})

const renderPane = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <BotsPane />
    </QueryClientProvider>
  )

it("lists only the active profile's rooms in the classic shell (HADESK-777)", async () => {
  shell.portal = false
  request.mockRejectedValue(new Error('profiles.list exploded'))
  requestProfile.mockImplementation(async (_route: unknown, method: string) => {
    if (method === 'groups.list') {
      return { rooms: [{ room_id: 'room-1', name: 'Launch crew', members: [], updated_at: Date.now() / 1000 }], next_offset: null }
    }

    throw new Error(`unexpected ${method}`)
  })

  renderPane()

  expect(await screen.findByRole('button', { name: 'Launch crew' })).toBeTruthy()
  // Classic reads the one profile's list, as before the redesign's host-wide read existed.
  const methods = requestProfile.mock.calls.map(([, method]) => method)
  expect(methods).toContain('groups.list')
  expect(methods).not.toContain('groups.list_all')
})

it('shows gateway Group Chats when the bot list fails', async () => {
  request.mockRejectedValue(new Error('profiles.list exploded'))
  requestProfile.mockImplementation(async (_route: unknown, method: string) => {
    if (method === 'groups.list_all') {
      return { rooms: [{ room_id: 'room-1', name: 'Launch crew', members: [], updated_at: Date.now() / 1000 }], next_offset: null }
    }

    throw new Error(`unexpected ${method}`)
  })

  renderPane()

  expect(await screen.findByRole('button', { name: 'Launch crew' })).toBeTruthy()
  expect(screen.queryByText(/exploded/)).toBeNull()
  expect(screen.queryByRole('button', { name: /refresh/i })).toBeNull()
})

it('keeps a confirmed room through a transport failure and removes it on a successful empty read', async () => {
  const { refreshGatewayGroupRooms } = await import('./canonical-group-registry')
  const { act, waitFor } = await import('@testing-library/react')
  let reads = 0
  requestProfile.mockImplementation(async (_route: unknown, method: string) => {
    if (method === 'groups.list_all') {
      reads++
      if (reads === 2) {throw new Error('WebSocket disconnected')}
      if (reads === 1) {
        return { rooms: [{ room_id: 'r1', profile: 'default', name: 'Known room', members: [] }], next_offset: null }
      }
    }
    return { rooms: [], next_offset: null }
  })
  renderPane()
  expect(await screen.findByRole('button', { name: 'Known room' })).toBeTruthy()
  act(() => refreshGatewayGroupRooms())
  await waitFor(() => expect(reads).toBe(2))
  expect(requestProfile.mock.calls.map(([, method]) => method)).not.toContain('groups.list')
  expect(screen.getByRole('button', { name: 'Known room' })).toBeTruthy()
  act(() => refreshGatewayGroupRooms())
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Known room' })).toBeNull())
})
