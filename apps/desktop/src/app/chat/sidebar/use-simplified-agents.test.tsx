import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { HermesApiRequest } from '@/global'
import { createBrowserConnectionBridge } from '@/lib/browser-connection'
import { createBrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi } from '@/lib/browser-transport'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $portalAgentOrderByMachine, $portalMachineOrder } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { setConnection } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { agentKey, useSimplifiedAgents } from './use-simplified-agents'

const roster = (sources: { connectionId: string; label: string }[]) =>
  ({
    primaryConnectionId: 'local',
    agents: [],
    sources: sources.map(source => ({ ...source, kind: 'local', reachable: true }))
  }) as unknown as NonNullable<typeof $fleetRoster.value>

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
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
  setConnection(null)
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
  expect(result.current.agents[0].label).toBe('Studio Mac')
})

it('shows the untouched default agent as Hermes without changing its id', () => {
  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].profile).toBe('default')
  expect(result.current.agents[0].label).toBe('Hermes')
})

it('keeps a custom display_name for the default agent', () => {
  $profiles.set([{ name: 'default', is_default: true, display_name: 'Home' }] as typeof $profiles.value)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents[0].label).toBe('Home')
})

it.each(['remote', 'ssh'])('shows each gateway’s own agent names in the Webapp sidebar (%s)', async kind => {
  const responses: Record<string, unknown> = {
    '/api/gateway-connections': { primary: 'local', connections: [{ id: 'mini', kind, label: 'Mini' }] },
    '/api/profiles': { profiles: [{ name: 'default', display_name: 'Hub Helper' }] },
    '/api/relay/mini/api/profiles': {
      profiles: [
        { name: 'default', display_name: 'Mini Helper 🌱', bot_title: '' },
        { name: 'research', display_name: 'Research Helper', bot_title: 'Project Lead' }
      ]
    }
  }
  const bootstrap = { authRequired: true, basePath: '', privateSession: false, token: '' }
  const api = <T,>(request: HermesApiRequest) => browserApi<T>(bootstrap, request)
  const fetch = vi.spyOn(window, 'fetch').mockImplementation(async input => {
    const url = new URL(input instanceof Request ? input.url : input, window.location.origin)

    return Response.json(responses[url.pathname] ?? {})
  })

  try {
    const relays = createBrowserSavedConnections({ api, bootstrap })
    const bridge = createBrowserConnectionBridge({ api, bootstrap, relays })
    const roster = await bridge.getAgentRoster!()
    // The active gateway’s profile list would otherwise mask a missing name in the roster.
    act(() => {
      $profiles.set([])
      $fleetRoster.set(roster)
    })
    const { result, unmount } = renderHook(() => useSimplifiedAgents([]))
    const { agents } = result.current
    unmount()
    const label = (connectionId: string, profile: string) =>
      agents.find(agent => agent.connectionId === connectionId && agent.profile === profile)?.label

    expect(label('mini', 'default')).toBe('Mini Helper 🌱')
    expect(label('local', 'default')).toBe('Hub Helper')
    expect(label('mini', 'research')).toBe('Project Lead')
  } finally {
    fetch.mockRestore()
  }
})

it('names a default agent after the real machine it lives on', () => {
  $fleetRoster.set({
    ...roster([{ connectionId: 'remote-1', label: 'Spark' }]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Spark',
        profile: 'default'
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Spark')
})

it('keeps Hermes for a default agent on a generic or address machine label', () => {
  $fleetRoster.set({
    ...roster([
      { connectionId: 'local', label: 'This device' },
      { connectionId: 'remote-1', label: '10.0.0.5:9119' }
    ]),
    agents: [
      { connectionId: 'local', connectionKind: 'local', connectionLabel: 'This device', profile: 'default' },
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: '10.0.0.5:9119',
        profile: 'default'
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)

  const { result } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.find(agent => agent.connectionId === 'local')?.label).toBe('Hermes')
  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Hermes')
})

it('labels a session-only default agent as Hermes before the profile list loads', () => {
  $profiles.set([])

  const { result } = renderHook(() =>
    useSimplifiedAgents([makeSessionInfo({ connection_id: 'local', id: 'orphan', profile: 'default' })])
  )

  expect(result.current.agents[0].profile).toBe('default')
  expect(result.current.agents[0].label).toBe('Hermes')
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

it('does not bring back a title this window saw cleared from the roster’s older copy', () => {
  $fleetRoster.set({
    ...roster([{ connectionId: 'remote-1', label: 'Homelab' }]),
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        profile: 'ops',
        profileMetadata: { display_name: 'Ops Buddy', title: 'Night Shift' }
      }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)
  $botMeta.set({ 'remote-1::ops': { pinned: true } })
  const { result } = renderHook(() => useSimplifiedAgents([]))
  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Night Shift')
  act(() => {
    $botMeta.set({ 'remote-1::ops': { pinned: true, localClearedTitle: 'Night Shift' } })
  })

  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Ops Buddy')
  act(() => {
    $botMeta.set({ 'remote-1::ops': { pinned: true, localClearedTitle: 'Older' } })
  })
  expect(result.current.agents.find(agent => agent.connectionId === 'remote-1')?.label).toBe('Night Shift')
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

it('HADESK-439: keeps the active remote connection as owner when apiRequestScope transiently clears to null', () => {
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'remote-1', kind: 'remote', label: 'Homelab' }
    ],
    launchMode: 'last-used',
    primary: 'local',
    version: 2
  } as unknown as NonNullable<typeof $connectionsRegistry.value>)
  $fleetRoster.set({
    agents: [
      {
        connectionId: 'remote-1',
        connectionKind: 'remote',
        connectionLabel: 'Homelab',
        handle: 'default',
        profile: 'default'
      }
    ],
    primaryConnectionId: 'local',
    sources: [
      { connectionId: 'local', error: 'connect-on-demand', kind: 'local', label: 'This device', reachable: false },
      { connectionId: 'remote-1', kind: 'remote', label: 'Homelab', reachable: true }
    ]
  } as unknown as NonNullable<typeof $fleetRoster.value>)
  setConnection({
    baseUrl: 'https://homelab.example',
    connectionId: 'remote-1',
    isFullscreen: false,
    mode: 'remote'
  } as never)
  $apiRequestScope.set({ connectionId: 'remote-1', profile: 'default' })

  const { result, unmount } = renderHook(() => useSimplifiedAgents([]))
  expect(result.current.owner).toBe('remote-1')
  expect(result.current.agents.map(a => a.connectionId)).toEqual(['remote-1'])

  // A transient apiRequestScope reset must prefer $activeConnectionId ('remote-1') over
  // roster.primaryConnectionId ('local'), never popping a phantom "This device" group in.
  act(() => $apiRequestScope.set({ connectionId: null, profile: 'default' }))

  expect(result.current.owner).toBe('remote-1')
  expect(result.current.agents.map(a => a.connectionId)).toEqual(['remote-1'])
  unmount()
})

it('HADESK-439: merges local profiles with roster local agents even before owner resolves from null', () => {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $connectionsRegistry.set(null)
  $fleetRoster.set({
    agents: [
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        handle: 'default',
        profile: 'default'
      }
    ],
    sources: [{ connectionId: 'local', kind: 'local', label: 'This device', reachable: true }]
  } as unknown as NonNullable<typeof $fleetRoster.value>)
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)

  const { result, unmount } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents).toHaveLength(1)
  expect(result.current.agents[0].connectionId).toBe('local')
  unmount()
})

it('HADESK-439: preserves distinct listed rows when a roster alias targets the same backend profile', () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $fleetRoster.set({
    agents: [
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        handle: 'research',
        profile: 'research',
        targetProfile: 'default'
      }
    ],
    sources: [{ connectionId: 'local', kind: 'local', label: 'This device', reachable: true }]
  } as unknown as NonNullable<typeof $fleetRoster.value>)
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)

  const { result, unmount } = renderHook(() => useSimplifiedAgents([]))

  expect(result.current.agents.map(a => a.profile)).toEqual(['default', 'research'])
  unmount()
})

it('does not synthesize foreign-connection agents from sessions in a pinned relayed secondary window', () => {
  window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=default')

  try {
    $apiRequestScope.set({ connectionId: 'mini', profile: 'default' })
    $fleetRoster.set({
      primaryConnectionId: 'local',
      agents: [
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          handle: 'default',
          profile: 'default'
        },
        {
          connectionId: 'mini',
          connectionKind: 'remote',
          connectionLabel: 'Mini',
          handle: 'default',
          profile: 'default'
        }
      ],
      sources: [
        { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
        { connectionId: 'mini', kind: 'remote', label: 'Mini', reachable: true }
      ]
    } as unknown as NonNullable<typeof $fleetRoster.value>)

    const sessions = [
      makeSessionInfo({ id: 'mini-s1', connection_id: 'mini', profile: 'default' }),
      makeSessionInfo({ id: 'hub-s1', connection_id: 'local', profile: 'default' })
    ]

    const { result, unmount } = renderHook(() => useSimplifiedAgents(sessions))

    expect(result.current.agents.map(a => a.connectionId)).toEqual(['mini'])
    expect([...result.current.sessionsByAgent.values()].flat().map(s => s.id)).toEqual(['mini-s1'])
    unmount()
  } finally {
    window.history.replaceState(null, '', '/')
  }
})

it('shows one pinned SSH agent while the active inventory and fleet arrive in either order', () => {
  const id = 'studio'
  const pin = 'worker'
  const connection = { id, kind: 'ssh' as const, label: 'Studio', tokenSet: false, tokenPreview: null }
  $apiRequestScope.set({ connectionId: id, profile: pin })
  $connectionsRegistry.set({
    version: 2,
    primary: id,
    secureTokenStorage: false,
    connections: [
      { ...connection, remoteProfile: pin },
      { ...connection, id: 'other', label: 'Other' }
    ]
  })
  const inventory = [
    { name: 'default', is_default: true, display_name: 'Root' },
    { name: pin, is_default: false, bot_title: 'Work Desk' },
    { name: 'sibling', is_default: false }
  ] as typeof $profiles.value
  const chat = makeSessionInfo({ id: 'chat', connection_id: id, profile: pin })
  const stale = makeSessionInfo({ id: 'old', connection_id: id, profile: 'default' })
  const other = makeSessionInfo({ id: 'elsewhere', connection_id: 'other', profile: 'default' })
  $profiles.set(inventory)
  const { result, unmount } = renderHook(() => useSimplifiedAgents([chat, stale, other]))
  const here = () => result.current.agents.filter(agent => agent.connectionId === id)

  try {
    expect(here().map(agent => agent.label)).toEqual(['Work Desk'])
    act(() => {
      $fleetRoster.set({
        primaryConnectionId: id,
        sources: [{ connectionId: id, label: 'Studio', kind: 'ssh', reachable: true }],
        agents: [
          {
            connectionId: id,
            connectionKind: 'ssh',
            connectionLabel: 'Studio',
            handle: 'default',
            profile: 'default',
            targetProfile: pin,
            profileMetadata: { title: 'Work Desk' }
          }
        ]
      })
    })
    const checkAgent = () => {
      expect(here()).toEqual([expect.objectContaining({ profile: 'default', targetProfile: pin, label: 'Work Desk' })])
      expect(result.current.sessionsByAgent.get(agentKey(here()[0]))).toEqual([chat])
    }
    checkAgent()
    act(() => $profiles.set([]))
    checkAgent()
    act(() => $profiles.set(inventory))
    checkAgent()
    expect(result.current.agents.some(agent => agent.connectionId === 'other' && agent.profile === 'default')).toBe(
      true
    )
  } finally {
    unmount()
  }
})
