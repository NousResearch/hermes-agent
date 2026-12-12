import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { DesktopAgentRoster } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster, _resetFleetRosterForTests, refreshFleetRoster } from '@/store/fleet-roster'
import { secondaryRouteOpened } from '@/store/gateway-kept-routes'
import { $portalAgentAvatars, $portalAgentPhotos } from '@/store/portal-agent-avatar'
import { persistPortalAgentAppearance } from '@/store/portal-agent-avatar-sync'

import { useFleetRoster } from './use-fleet-roster'
import { useSimplifiedAgents } from './use-simplified-agents'

const save = vi.fn()
const sockets = new Map<string, { request: ReturnType<typeof vi.fn> }>()
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: (...args: unknown[]) => save(...args),
  gatewayRouteState: (id: string, profile: string) => ({
    gateway: sockets.get(profile === 'default' ? id : `${id}:${profile}`) ?? null
  })
}))

function inventory(...ids: string[]): DesktopAgentRoster {
  return {
    primaryConnectionId: 'local',
    sources: ids.map(connectionId => ({
      connectionId,
      label: connectionId,
      kind: 'ssh',
      reachable: true,
      installId: connectionId
    })),
    agents: ids.map(connectionId => ({
      connectionId,
      connectionLabel: connectionId,
      connectionKind: 'ssh',
      profile: 'default',
      targetProfile: 'default',
      handle: `default-${connectionId}`
    }))
  }
}

function mount(roster: DesktopAgentRoster) {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  vi.stubGlobal('hermesDesktop', { getAgentRoster: async () => roster })
  return renderHook(() => {
    useFleetRoster(true)
    return useSimplifiedAgents([]).agents.filter(a => a.connectionKind === 'ssh')
  }).result
}

afterEach(() => {
  cleanup()
  sockets.clear()
  save.mockReset()
  $connectionsRegistry.set(null)
  _resetFleetRosterForTests()
  $portalAgentAvatars.set({})
  $portalAgentPhotos.set({})
  $apiRequestScope.set({ connectionId: null, profile: null })
  vi.unstubAllGlobals()
})

it('names and draws each SSH default whether the socket or the inventory arrives first', async () => {
  const east = vi.fn().mockResolvedValue({
    install_id: 'east',
    profiles: [
      {
        name: 'default',
        display_name: 'East',
        ui_meta: { 'hermes-bots': { title: 'Maple', shape: 'orb:0', color: '#c40d0d' } }
      }
    ]
  })
  sockets.set('east', { request: east })
  const result = mount(inventory('east', 'west'))
  await act(async () => undefined)
  const labels = () => Object.fromEntries(result.current.map(a => [a.connectionId, a.label]))
  expect(labels()).toEqual({ east: 'Maple', west: 'Hermes' })
  expect($portalAgentAvatars.get()['east:default']).toMatchObject({ index: 0, color: '#c40d0d' })

  const west = vi.fn().mockResolvedValue({
    install_id: 'west',
    profiles: [{ name: 'default', display_name: 'Cedar', ui_meta: { 'hermes-bots': { shape: 'orb:17:inv' } } }]
  })
  sockets.set('west', { request: west })
  await act(async () => secondaryRouteOpened('west'))
  expect(labels()).toEqual({ east: 'Maple', west: 'Cedar' })
  expect($portalAgentAvatars.get()['west:default']).toMatchObject({ index: 17, inverted: true })
  expect($portalAgentAvatars.get().default).toBeUndefined()
  for (const request of [east, west]) {
    expect(request.mock.calls).toEqual([['profiles.list', { include_sessions: false }]])
  }
  const avatars = $portalAgentAvatars.get()
  await act(async () => refreshFleetRoster({ force: true }))
  expect($portalAgentAvatars.get()).toBe(avatars)
})

it('uses the same open socket for the listed profile photo and coalesces simultaneous sidebar and directory mounts', async () => {
  const photo = `data:image/png;base64,${btoa('uploaded profile image')}`
  const request = vi.fn(async (method: string) =>
    method === 'profiles.list'
      ? {
          install_id: 'east',
          profiles: [
            { name: 'other', has_avatar: true },
            { name: 'writer', has_avatar: true, ui_meta: { 'hermes-bots': { title: 'Quill', imageKind: 'photo' } } }
          ]
        }
      : { found: true, data: photo }
  )
  sockets.set('east', { request })
  const roster = inventory('east')
  roster.agents[0]!.profile = 'writer'
  roster.agents[0]!.targetProfile = 'writer'
  const result = mount(roster)
  renderHook(() => useFleetRoster(true))
  await act(async () => undefined)
  expect(result.current[0]).toMatchObject({ label: 'Quill', profile: 'writer' })
  expect(request.mock.calls).toEqual([
    ['profiles.list', { include_sessions: false }],
    ['profiles.get_asset', { name: 'writer', asset: 'avatar' }]
  ])
  expect($portalAgentPhotos.get()).toEqual({ 'east:writer': photo })
})

it('keeps a settled name on a thin refresh but never carries it to another install or accepts a late reply', async () => {
  const request = vi
    .fn()
    .mockResolvedValue({ install_id: 'east', profiles: [{ name: 'default', display_name: 'Maple' }] })
  sockets.set('east', { request })
  const result = mount(inventory('east'))
  await act(async () => undefined)
  expect(result.current[0]?.label).toBe('Maple')
  const settled = $fleetRoster.get()
  await act(async () => {
    vi.stubGlobal('hermesDesktop', { getAgentRoster: async () => inventory('east') })
    await refreshFleetRoster({ force: true })
  })
  expect($fleetRoster.get()).toBe(settled)

  request.mockResolvedValueOnce({ install_id: 'east', profiles: [{ name: 'default', display_name: 'Aspen' }] })
  await act(async () => refreshFleetRoster({ force: true }))
  expect(result.current[0]?.label).toBe('Aspen')

  const late = Promise.withResolvers<unknown>()
  request.mockReturnValueOnce(late.promise)
  await act(async () => secondaryRouteOpened('east'))
  const replacement = inventory('east')
  replacement.sources[0]!.installId = 'replacement'
  await act(async () => {
    vi.stubGlobal('hermesDesktop', { getAgentRoster: async () => replacement })
    await refreshFleetRoster({ force: true })
    late.resolve({
      install_id: 'east',
      profiles: [{ name: 'default', display_name: 'Previous', ui_meta: { 'hermes-bots': { shape: 'orb:7' } } }]
    })
  })
  expect(result.current[0]?.label).toBe('Hermes')
  expect($portalAgentAvatars.get()).toEqual({})
})

it('waits for a managed SSH target and uses its open named socket, not the unscoped default', async () => {
  const request = vi.fn().mockResolvedValue({
    install_id: 'box',
    profiles: [
      { name: 'default', display_name: 'Wrong' },
      { name: 'writer', display_name: 'Quill' }
    ]
  })
  const roster = inventory('box')
  delete roster.agents[0]!.targetProfile
  roster.sources[0]!.reachable = false
  roster.sources[0]!.error = 'connect-on-demand'
  sockets.set('box:writer', { request })
  const result = mount(roster)
  await act(async () => undefined)
  expect(request).not.toHaveBeenCalled()
  await act(async () =>
    $connectionsRegistry.set({
      connections: [
        { id: 'box', kind: 'ssh', label: 'Box', remoteProfile: 'writer', tokenPreview: null, tokenSet: false }
      ],
      primary: 'box',
      secureTokenStorage: true,
      version: 2
    })
  )
  expect(result.current[0]).toMatchObject({ label: 'Quill', profile: 'default' })
  expect(request).toHaveBeenCalledTimes(1)
})

it('never replaces an optimistic appearance edit or duplicates an in-flight read on another open event', async () => {
  const pending = Promise.withResolvers<unknown>()
  save.mockReturnValueOnce(pending.promise)
  const edit = persistPortalAgentAppearance({ connectionId: 'box', profile: 'default' }, { index: 9 })
  const listing = Promise.withResolvers<unknown>()
  const request = vi.fn().mockReturnValue(listing.promise)
  sockets.set('box', { request })
  mount(inventory('box'))
  await act(async () => undefined)
  await act(async () => {
    secondaryRouteOpened('box')
    listing.resolve({
      install_id: 'box',
      profiles: [{ name: 'default', ui_meta: { 'hermes-bots': { shape: 'orb:3' } } }]
    })
  })
  pending.resolve({ profiles: [] })
  await edit
  expect($portalAgentAvatars.get()['box:default']?.index).toBe(9)
  expect(request).toHaveBeenCalledTimes(1)
})
