/**
 * The Bots roster lists gateway Group Chats by itself: no Refresh button and
 * no raw transport text. Rooms appear once the socket opens; a failed read
 * keeps the last good list; a window whose connection has no registry id (a
 * legacy remote) lists none instead of "Canonical groups require an explicit
 * connection"; a backend without gateway Group Chats lists none.
 *
 * Real SDK components and stores; only the gateway transport is mocked.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { translateBotsIn } from './i18n-test-helper'

const { connection, gateway, requestProfile } = vi.hoisted(() => ({
  connection: { id: null as unknown },
  gateway: { state: null as unknown },
  requestProfile: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()
  const state = atom('connecting')
  const connectionId = atom<null | string>('local')
  gateway.state = state
  connection.id = connectionId

  return {
    ...sdk,
    host: {
      ...sdk.host,
      requestProfile,
      state: { ...sdk.host.state, connectionId, gateway: state, profile: atom('default') }
    },
    usePluginI18n: () => translateBotsIn('en')
  }
})

import {
  $canonicalGroupBindings,
  $disbandedGatewayRooms,
  forgetCanonicalGroup,
  refreshGatewayGroupRooms
} from './canonical-group-registry'
import { canonicalGroupRequest } from './canonical-groups'
import { renderGatewayRooms } from './gateway-group-rooms-test-harness'

const gatewayState = () => gateway.state as ReturnType<typeof atom<string>>
const connectionId = () => connection.id as ReturnType<typeof atom<null | string>>
const room = { room_id: 'room-1', name: 'Launch crew', members: [], updated_at: Date.now() / 1000 }

beforeEach(() => {
  requestProfile.mockImplementation(async () => {
    if (gatewayState().get() !== 'open') {
      throw new Error('Hermes gateway is not connected')
    }

    return { rooms: [room], next_offset: null }
  })
})

afterEach(() => {
  cleanup()
  $canonicalGroupBindings.set({})
  $disbandedGatewayRooms.set(new Set())
  vi.clearAllMocks()
  gatewayState().set('connecting')
  connectionId().set('local')
})

it('lists rooms once the socket opens, with no Refresh button and no error text', async () => {
  renderGatewayRooms()
  await act(async () => {
    await Promise.resolve()
  })
  expect(requestProfile).not.toHaveBeenCalled()

  await act(async () => {
    gatewayState().set('open')
  })

  expect(await screen.findByRole('button', { name: 'Launch crew' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /refresh/i })).toBeNull()
  expect(screen.queryByRole('alert')).toBeNull()
})

it('opens a host-listed room through its owning profile, not the active profile', async () => {
  gatewayState().set('open')
  requestProfile.mockImplementation(async (_route, method) => {
    if (method === 'groups.list_all') {
      return { rooms: [{ ...room, profile: ' writer ' }], next_offset: null, unread_profiles: ['ops'] }
    }

    if (method === 'groups.state') {
      return { room }
    }

    return { rooms: [], next_offset: null }
  })
  const onOpen = vi.fn(async (key: string) => {
    const binding = $canonicalGroupBindings.get()[key]
    await canonicalGroupRequest(binding, 'groups.state', { room_id: binding.roomId })
  })
  renderGatewayRooms(onOpen)
  const row = await screen.findByRole('button', { name: 'Launch crew' })
  fireEvent.click(row)

  expect(onOpen).toHaveBeenCalledWith('canonical:local:writer:room-1', 'key')
  expect(screen.getByRole('status', { name: 'unread profiles' }).dataset.unread).toBe('ops')
  expect(requestProfile.mock.calls).toEqual([
    [
      expect.objectContaining({ targetProfile: 'default' }),
      'groups.list_all',
      { profile: 'default', limit: 100, offset: 0 }
    ],
    [expect.objectContaining({ targetProfile: 'writer' }), 'groups.state', { profile: 'writer', room_id: 'room-1' }]
  ])
})

it('falls back to the active profile when the gateway does not know groups.list_all', async () => {
  gatewayState().set('open')
  requestProfile.mockImplementation(async (_route, method) => {
    if (method === 'groups.list_all') {
      throw Object.assign(new Error('unknown method: groups.list_all'), { code: -32601 })
    }

    return { rooms: [room], next_offset: null }
  })
  const onOpen = vi.fn()
  renderGatewayRooms(onOpen)
  fireEvent.click(await screen.findByRole('button', { name: 'Launch crew' }))

  expect(requestProfile.mock.calls.map(([, method]) => method)).toEqual(['groups.list_all', 'groups.list'])
  expect(onOpen).toHaveBeenCalledWith('canonical:local:default:room-1', 'key')
  // One profile's list: the sidebar must keep remembering rooms it saw under the others.
  expect(screen.getByRole('status', { name: 'unread profiles' }).dataset.unread).toBe('one profile')
})

it('keeps the last good list when a re-read fails', async () => {
  gatewayState().set('open')
  renderGatewayRooms()
  await screen.findByRole('button', { name: 'Launch crew' })

  requestProfile.mockRejectedValue(Object.assign(new Error('permission_denied'), { code: 4001 }))
  await act(async () => {
    refreshGatewayGroupRooms()
  })
  await waitFor(() => expect(requestProfile.mock.calls.length).toBe(3))

  expect(screen.getByRole('button', { name: 'Launch crew' })).toBeTruthy()
  expect(screen.queryByText('permission_denied')).toBeNull()
  // The re-read tried the host-wide list, then the active profile's; both failed, so the list stays.
  expect(requestProfile.mock.calls.map(([, method]) => method)).toEqual([
    'groups.list_all',
    'groups.list_all',
    'groups.list'
  ])
})

it("falls back to the active profile's list when the gateway refuses the host-wide read", async () => {
  gatewayState().set('open')
  requestProfile.mockImplementation(async (_route, method) => {
    // A profile-scoped connection: groups.list_all is host scope only.
    if (method === 'groups.list_all') {
      throw Object.assign(new Error('permission_denied'), { code: 4001 })
    }

    return { rooms: [room], next_offset: null }
  })
  const onOpen = vi.fn()
  renderGatewayRooms(onOpen)
  fireEvent.click(await screen.findByRole('button', { name: 'Launch crew' }))

  expect(onOpen).toHaveBeenCalledWith('canonical:local:default:room-1', 'key')
  expect(requestProfile.mock.calls.map(([, method]) => method)).toEqual(['groups.list_all', 'groups.list'])
  expect(screen.getByRole('status', { name: 'unread profiles' }).dataset.unread).toBe('one profile')
})

it('lists nothing, and says nothing, on a connection with no registry id or no gateway Group Chats', async () => {
  gatewayState().set('open')
  connectionId().set(null)
  const view = renderGatewayRooms()
  await act(async () => {
    await Promise.resolve()
  })

  expect(requestProfile).not.toHaveBeenCalled()
  expect(view.container.textContent).toBe('')

  view.unmount()
  connectionId().set('local')
  requestProfile.mockRejectedValue(Object.assign(new Error('unknown method: groups.list'), { code: -32601 }))
  const older = renderGatewayRooms()
  await waitFor(() => expect(requestProfile).toHaveBeenCalled())
  expect(older.container.textContent).toBe('')
})

it('a disbanded room never comes back: not from a slow read, a failed re-read or a bind', async () => {
  gatewayState().set('open')
  renderGatewayRooms()
  await screen.findByRole('button', { name: 'Launch crew' })
  expect($canonicalGroupBindings.get()).toEqual({})

  // The gateway still answers with the room (a read issued before the disband), then fails.
  forgetCanonicalGroup({ connectionId: 'local', profile: 'default', roomId: 'room-1', roomName: 'Launch crew' })
  requestProfile.mockResolvedValueOnce({ rooms: [room], next_offset: null }).mockRejectedValue(new Error('offline'))
  await act(async () => {
    refreshGatewayGroupRooms()
  })

  await waitFor(() => expect(screen.queryByRole('button', { name: 'Launch crew' })).toBeNull())
  expect($canonicalGroupBindings.get()).toEqual({})
})
