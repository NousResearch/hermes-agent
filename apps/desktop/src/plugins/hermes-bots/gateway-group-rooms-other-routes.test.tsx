/**
 * The Bots roster lists gateway Group Chats from every route this desktop
 * holds, not only the window's active connection: a room hosted on another
 * gateway is listed whichever connection is active, labelled with its
 * connection, and opens under its own (connection, profile) key. Two rooms
 * with one name on two gateways are two rows. An unreachable gateway keeps its
 * last good rooms and never hides another gateway's.
 *
 * Real SDK components and stores; only the gateway transport is mocked.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { cleanup, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { translateBotsIn } from './i18n-test-helper'

const { classic, connections, profileRoutes, requestProfile } = vi.hoisted(() => ({
  classic: { on: false },
  connections: vi.fn(),
  profileRoutes: vi.fn(),
  requestProfile: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    // The classic list reads one profile at a time; the redesign's reads the whole machine.
    usePortalShell: () => !classic.on,
    host: {
      ...sdk.host,
      connections,
      profileRoutes,
      requestProfile,
      state: {
        ...sdk.host.state,
        connectionId: atom<null | string>('local'),
        gateway: atom('open'),
        gatewayProfile: atom('default')
      }
    },
    usePluginI18n: () => translateBotsIn('en')
  }
})

import { $canonicalGroupBindings, refreshGatewayGroupRooms } from './canonical-group-registry'
import { renderAllGatewayRooms as renderGatewayRooms } from './gateway-group-rooms-test-harness'

const route = (connectionId: string, profile: string) => ({
  connectionId,
  profile,
  targetProfile: profile,
  mode: connectionId === 'local' ? 'local' : 'remote'
})

const room = (room_id: string, name: string) => ({ room_id, name, members: [], updated_at: Date.now() / 1000 })

let rooms: Record<string, (() => unknown) | undefined>

beforeEach(() => {
  rooms = {
    'local/default': () => ({ rooms: [room('room-mac', 'Launch')], next_offset: null }),
    'studio/default': () => ({
      rooms: [room('room-studio', 'Launch'), room('room-2', 'Studio, Garage')],
      next_offset: null
    })
  }
  connections.mockResolvedValue([
    { id: 'local', label: 'This Mac' },
    { id: 'studio', label: 'Studio' }
  ])
  profileRoutes.mockResolvedValue([route('local', 'default'), route('studio', 'default'), route('garage', 'default')])
  requestProfile.mockImplementation(async (target: { connectionId: string; profile: string }) => {
    const answer = rooms[`${target.connectionId}/${target.profile}`]

    if (!answer) {
      throw new Error('Hermes gateway is not connected')
    }

    return answer()
  })
})

afterEach(() => {
  cleanup()
  $canonicalGroupBindings.set({})
  classic.on = false
  vi.clearAllMocks()
})

it("lists another gateway's rooms beside the active one's, same-name rooms as separate rows", async () => {
  const opened: string[] = []
  renderGatewayRooms(key => opened.push(key))

  await screen.findByRole('button', { name: 'Studio, Garage' })
  const launch = screen.getAllByRole('button', { name: 'Launch' })
  expect(launch).toHaveLength(2)

  // The active connection's room carries no label; the other gateway's names its connection.
  expect(launch.filter(row => row.textContent?.includes('Studio'))).toHaveLength(1)

  launch.forEach(row => row.click())
  screen.getByRole('button', { name: 'Studio, Garage' }).click()

  // Each row opens on its own gateway: the key is its (connection, profile, room).
  expect(opened.sort()).toEqual([
    'canonical:local:default:room-mac',
    'canonical:studio:default:room-2',
    'canonical:studio:default:room-studio'
  ])
})

it('a relayed Webapp pop-out asks only its pinned gateway, never the hub it is served from', async () => {
  const { host } = await import('@hermes/plugin-sdk')
  const active = host.state.connectionId as ReturnType<typeof atom<null | string>>
  active.set('studio')
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  window.history.replaceState(null, '', '?win=secondary&connectionId=studio&profile=default')

  try {
    renderGatewayRooms(() => {})
    await screen.findByRole('button', { name: 'Studio, Garage' })
    expect(profileRoutes).not.toHaveBeenCalled()
    expect([...new Set(requestProfile.mock.calls.map(([target]) => target.connectionId))]).toEqual(['studio'])
  } finally {
    active.set('local')
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', window.location.pathname)
  }
})

it("an unreachable gateway hides no other gateway's rooms and keeps its own last good list", async () => {
  renderGatewayRooms()
  await screen.findByRole('button', { name: 'Studio, Garage' })

  // garage never answered (no route answer above) and studio now drops too.
  rooms['studio/default'] = undefined
  const before = requestProfile.mock.calls.length
  refreshGatewayGroupRooms()
  await waitFor(() => expect(requestProfile.mock.calls.length).toBeGreaterThan(before + 1))

  expect(screen.getAllByRole('button', { name: 'Launch' })).toHaveLength(2)
  expect(screen.getByRole('button', { name: 'Studio, Garage' })).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
  // The machine that stopped answering says so on its rows; the active one's do not.
  await waitFor(() =>
    expect(screen.getByRole('button', { name: 'Studio, Garage' }).textContent).toContain('Studio · offline')
  )
  expect(
    screen.getAllByRole('button', { name: 'Launch' }).filter(row => row.textContent?.includes('offline'))
  ).toHaveLength(1)

  rooms['studio/default'] = () => ({ rooms: [room('room-2', 'Studio, Garage')], next_offset: null })
  refreshGatewayGroupRooms()
  await waitFor(() =>
    expect(screen.getByRole('button', { name: 'Studio, Garage' }).textContent).not.toContain('offline')
  )
})

it('one gateway answering for a room under two profiles lists it once', async () => {
  classic.on = true
  profileRoutes.mockResolvedValue([route('local', 'default'), route('local', 'launch-ops')])
  rooms['local/launch-ops'] = () => ({
    rooms: [room('room-mac', 'Launch'), room('room-ops', 'Ops only')],
    next_offset: null
  })
  renderGatewayRooms()

  await screen.findByRole('button', { name: 'Ops only' })
  expect(screen.getAllByRole('button', { name: 'Launch' })).toHaveLength(1)
})

it('keeps the chats of a saved machine that is off when Desktop starts, and of a profile it cannot read', async () => {
  const stored: Record<string, unknown> = {}

  const start = async () => {
    vi.resetModules()
    const { setPluginCtx } = await import('./shared')
    setPluginCtx({
      storage: {
        get: (key: string, fallback: unknown) => stored[key] ?? fallback,
        set: (key: string, value: unknown) => {
          stored[key] = value
        }
      }
    } as never)

    return (await import('./gateway-group-rooms-test-harness')).renderAllGatewayRooms
  }

  const answer =
    (unreadable: string[], ...list: [string, string, string][]) =>
    () => ({
      rooms: list.map(([id, name, profile]) => ({ ...room(id, name), profile })),
      unread_profiles: unreadable,
      next_offset: null
    })

  rooms['studio/default'] = answer(
    [],
    ['room-2', 'Garage', 'default'],
    ['room-3', 'Work', 'work'],
    ['room-4', 'Ended', 'default']
  )
  ;(await start())()
  await screen.findByRole('button', { name: 'Ended' })
  cleanup()

  // One profile is unreadable: its chat stays, and the one that ended elsewhere goes.
  rooms['studio/default'] = answer(['work'], ['room-2', 'Garage', 'default'])
  ;(await start())()
  await screen.findByRole('button', { name: 'Garage' })
  expect(screen.getByRole('button', { name: 'Work' })).toBeTruthy()
  cleanup()

  // Off at start: the connection is saved, but nothing knows its profiles.
  profileRoutes.mockResolvedValue([route('local', 'default')])
  ;(await start())()
  expect((await screen.findByRole('button', { name: 'Garage' })).textContent).toContain('Studio · offline')
  expect(screen.getByRole('button', { name: 'Work' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Ended' })).toBeNull()
})
