import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $portalAgentOrderByMachine, $portalMachineOrder } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { makeSessionInfo } from '@/test/session-info'

import { agentKey, useSimplifiedAgents } from './use-simplified-agents'

const unitalkAgentName = vi.hoisted(() => ({ value: null as null | string }))

vi.mock('@/hooks/use-unitalk-agent-name', () => ({ useUnitalkAgentName: () => unitalkAgentName.value }))

const roster = (sources: { connectionId: string; label: string }[]) =>
  ({
    primaryConnectionId: 'local',
    agents: [],
    sources: sources.map(source => ({ ...source, kind: 'local', reachable: true }))
  }) as unknown as NonNullable<typeof $fleetRoster.value>

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  unitalkAgentName.value = null
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
})

afterEach(() => {
  delete window.document.documentElement.dataset.hermesDesktopHost
  $botMeta.set({})
  $fleetRoster.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $portalMachineOrder.set([])
  $portalAgentOrderByMachine.set({})
})

it('keeps the serving machine label stable while the roster loads its raw address', () => {
  const { result } = renderHook(() => useSimplifiedAgents([]))
  const before = result.current.agents[0].gateway

  act(() => $fleetRoster.set(roster([{ connectionId: 'local', label: window.location.host }])))

  expect(result.current.agents[0].gateway).toBe(before)
  expect(before).not.toBe(window.location.host)
})

it('keeps a roster label that names the machine rather than its address', () => {
  const { result } = renderHook(() => useSimplifiedAgents([]))

  act(() => $fleetRoster.set(roster([{ connectionId: 'local', label: 'Studio Mac' }])))

  expect(result.current.agents[0].gateway).toBe('Studio Mac')
})

it('shows the untouched default agent as Unitalk without changing its id', () => {
  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].profile).toBe('default')
  expect(result.current.agents[0].label).toBe('Unitalk')
})

it('keeps a custom display_name for the default agent', () => {
  $profiles.set([{ name: 'default', is_default: true, display_name: 'Home' }] as typeof $profiles.value)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].label).toBe('Home')
})

it('shows a roster agent on the default profile as Unitalk', () => {
  $fleetRoster.set({
    ...roster([{ connectionId: 'remote-1', label: 'Homelab' }]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        profile: 'default'
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Unitalk')
})

it('labels a session-only default agent as Unitalk before the profile list loads', () => {
  $profiles.set([])

  const { result } = renderHook(() =>
    useSimplifiedAgents([makeSessionInfo({ connection_id: 'local', id: 'orphan', profile: 'default' })])
  )

  expect(result.current.agents[0].profile).toBe('default')
  expect(result.current.agents[0].label).toBe('Unitalk')
})

it('renders machines in the persisted custom order', () => {
  $fleetRoster.set({
    ...roster([
      { connectionId: 'local', label: 'This device' },
      { connectionId: 'remote-1', label: 'Homelab' }
    ]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        profile: 'default'
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)
  $portalMachineOrder.set(['remote-1', 'local'])

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.map(agent => agent.connectionId)).toEqual(['remote-1', 'local'])
})

it('renders one machine’s agents in the persisted custom order', () => {
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof $profiles.value)
  $portalAgentOrderByMachine.set({
    local: [
      agentKey({ connectionId: 'local', profile: 'research' }),
      agentKey({ connectionId: 'local', profile: 'default' })
    ]
  })

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.map(agent => agent.profile)).toEqual(['research', 'default'])
})

it('names another machine’s agent by the title that machine reports', () => {
  $fleetRoster.set({
    ...roster([{ connectionId: 'remote-1', label: 'Homelab' }]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        profile: 'ops',
        profileMetadata: { title: 'Night Shift' }
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Night Shift')
})

it('falls back to another machine’s display name, then the profile name', () => {
  $fleetRoster.set({
    ...roster([{ connectionId: 'remote-1', label: 'Homelab' }]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        profile: 'ops',
        profileMetadata: { display_name: 'Ops Buddy' }
      },
      { connectionId: 'remote-1', connectionKind: 'remote', connectionLabel: 'Homelab', profile: 'scout' }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  const labels = result.current.agents
    .filter(agent => agent.connectionId === 'remote-1')
    .map(agent => [agent.profile, agent.label])

  expect(labels).toEqual([
    ['ops', 'Ops Buddy'],
    ['scout', 'scout']
  ])
})

it('shows a rename saved in this window before the profile list catches up', () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  // Edit Profile writes the local record first; the sidebar must not wait for
  // a `/api/profiles` round trip (or a gateway that cannot store ui_meta).
  $botMeta.set({ 'local::default': { title: 'Nova' } })

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].label).toBe('Nova')
})

it('still shows the backend’s title when this window has no local record', () => {
  $profiles.set([{ bot_title: 'Concierge', is_default: true, name: 'default' }] as typeof $profiles.value)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].label).toBe('Concierge')
})

it('shows the Unitalk agent name for the default agent ahead of its title and display name', () => {
  unitalkAgentName.value = 'med-inc'
  $profiles.set([
    { bot_title: 'Concierge', display_name: 'Home', is_default: true, name: 'default' }
  ] as typeof $profiles.value)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].label).toBe('med-inc')
})

it('leaves a non-default agent named by its own label while the default uses the Unitalk agent name', () => {
  unitalkAgentName.value = 'med-inc'
  $profiles.set([{ is_default: true, name: 'default' }, { name: 'research' }] as typeof $profiles.value)

  const { result } = renderHook(() => useSimplifiedAgents([]))
  const labels = result.current.agents.map(agent => [agent.profile, agent.label])

  expect(labels).toEqual([
    ['default', 'med-inc'],
    ['research', 'research']
  ])
})
