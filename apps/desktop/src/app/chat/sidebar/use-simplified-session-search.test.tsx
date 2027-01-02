import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as api from '@/api/client'
import {
  _resetConnectionSocketsForTests,
  reportConnectionSocket,
  retireConnectionSocket
} from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { setConnection, setGatewayState } from '@/store/session'

import { useSimplifiedSessionSearch } from './use-simplified-session-search'

const hit = { session_id: 'same', model: null, role: null, session_started: null, snippet: 'found', source: null }
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $fleetRoster.set(null)
  $profiles.set([])
  _resetConnectionSocketsForTests()
  setConnection(null)
  setGatewayState('idle')
})

it('searches the ambient local backend once, even when the roster spells the same owner `local`', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'local',
    sources: [{ connectionId: 'local', kind: 'local', label: 'This device', reachable: true }],
    agents: [
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        profile: 'default',
        handle: 'default'
      }
    ]
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({
    results: [{ ...hit, session_id: 'local-hit', profile: 'default' }]
  })
  const { result, rerender } = renderHook((newest: boolean) => useSimplifiedSessionSearch('found', newest), {
    initialProps: false
  })
  await waitFor(() => expect(result.current.rows).toHaveLength(1))

  // One answer for one backend: the ambient profile row and the roster agent are the same owner,
  // so a second search would only return the same chats under a conflicting owner tag (HADESK-608).
  expect(search).toHaveBeenCalledTimes(1)
  expect(search.mock.calls[0][0].path).not.toContain('sort=')
  rerender(true)
  await waitFor(() => expect(search).toHaveBeenCalledTimes(2))
  expect(search.mock.calls[1][0].path).toBe('/api/sessions/search?q=found&profile=default&sort=newest')
  // The hit keeps the ambient (bare) stamp the loaded list uses, so it collapses onto a loaded row.
  expect(result.current.rows[0]).toMatchObject({ connection_id: undefined, id: 'local-hit', profile: 'default' })
})

it('falls back to the requested scope profile when an older gateway omits hit.profile', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockImplementation(async request => ({
    results: [
      {
        ...hit,
        session_id: String(request.path).includes('profile=research') ? 'legacy-research' : 'legacy-default'
      }
    ]
  }))
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.rows).toHaveLength(2))

  // Each legacy hit is owned by the scope that served it; neither is mislabelled or duplicated.
  expect(result.current.rows).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ connection_id: undefined, id: 'legacy-default', profile: 'default' }),
      expect.objectContaining({ connection_id: undefined, id: 'legacy-research', profile: 'research' })
    ])
  )
})

it('searches every exact owner and keeps unloaded hits attached to their gateway and profile', async () => {
  $apiRequestScope.set({ connectionId: 'alpha', profile: 'default' })
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  $fleetRoster.set({
    sources: [],
    agents: [
      {
        connectionId: 'beta',
        profile: 'research',
        connectionLabel: 'Beta',
        connectionKind: 'remote',
        handle: 'research-beta'
      }
    ]
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({ results: [hit] })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.rows).toHaveLength(2))
  expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'alpha', profile: 'research' }))
  expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'beta', profile: 'research' }))
  expect(result.current.rows.map(row => [row.connection_id, row.profile])).toEqual([
    ['alpha', 'research'],
    ['beta', 'research']
  ])
  // The same query stays mounted past the short write guard. Only the saved hit changes.
  act(() => result.current.saveUnread(result.current.rows[1], true))
  expect(result.current.rows.map(row => row.unread === true)).toEqual([false, true])
})

it('reports a failed search instead of presenting it as an empty successful result', async () => {
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockRejectedValue(new Error('offline'))
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.failed).toBe(true))
  expect(result.current.pending).toBe(false)
})

it('finds text in each agent\'s own Bot Chat, marked as that agent\'s, and never an archived one (#175123)', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockImplementation(async request => {
    const profile = String(request.path).includes('profile=research') ? 'research' : 'default'

    return {
      results: [
        { ...hit, profile, session_id: `bot-${profile}`, title: 'Bot Chat' },
        { ...hit, archived: true, profile, session_id: `old-bot-${profile}`, title: 'Bot Chat' },
        { ...hit, profile, session_id: `notes-${profile}`, title: 'Bot Chat notes' }
      ]
    }
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))
  expect(result.current.rows.map(row => [row.id, row.profile, Boolean(row.bot_chat)])).toEqual([
    ['bot-default', 'default', true],
    ['notes-default', 'default', false],
    ['bot-research', 'research', true],
    ['notes-research', 'research', false]
  ])
})

it('skips unreachable roster agents and queries targetProfile instead of failing search', async () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'local',
    sources: [
      { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
      { connectionId: 'remote-up', kind: 'remote', label: 'Online', reachable: true },
      { connectionId: 'remote-down', kind: 'remote', label: 'Offline', reachable: false }
    ],
    agents: [
      {
        connectionId: 'remote-up',
        connectionKind: 'remote',
        connectionLabel: 'Online',
        profile: 'alias-name',
        targetProfile: 'actual-backend',
        handle: 'alias-name',
        reachable: true
      },
      {
        connectionId: 'remote-up',
        connectionKind: 'remote',
        connectionLabel: 'Online',
        profile: 'sleeping',
        handle: 'sleeping',
        reachable: false
      },
      {
        connectionId: 'remote-down',
        connectionKind: 'remote',
        connectionLabel: 'Offline',
        profile: 'default',
        handle: 'default'
      }
    ]
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({
    results: [{ ...hit, session_id: 'remote-hit', profile: 'actual-backend' }]
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))

  expect(result.current.failed).toBe(false)
  expect(search).toHaveBeenCalledTimes(2)
  expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'remote-up', profile: 'actual-backend' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'remote-down' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ profile: 'sleeping' }))
})

it('keeps search successful when one scope rejects while another returns hits', async () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'uninitialized', is_default: false }
  ] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockImplementation(async request => {
    if (String(request.path).includes('profile=uninitialized')) {
      throw new Error('503 Session store is not initialized')
    }

    return { results: [{ ...hit, session_id: 'ok-hit', profile: 'default' }] }
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))

  expect(result.current.failed).toBe(false)
  expect(result.current.rows.map(row => row.id)).toEqual(['ok-hit'])
})

it('skips connect-on-demand, needsSignIn, and unserved local profiles even when cached in $profiles', async () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'unserved-local', is_default: false },
    { name: 'local-alias', is_default: false }
  ] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'local',
    sources: [
      { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
      { connectionId: 'cloud-asleep', kind: 'cloud', label: 'Cloud', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'cloud-auth', kind: 'cloud', label: 'Cloud Auth', reachable: true, needsSignIn: true }
    ],
    agents: [
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        profile: 'unserved-local',
        handle: 'unserved-local',
        reachable: false
      },
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        profile: 'local-alias',
        targetProfile: 'default',
        handle: 'local-alias',
        reachable: true
      },
      {
        connectionId: 'cloud-asleep',
        connectionKind: 'cloud',
        connectionLabel: 'Cloud',
        profile: 'default',
        handle: 'default',
        reachable: true
      },
      {
        connectionId: 'cloud-auth',
        connectionKind: 'cloud',
        connectionLabel: 'Cloud Auth',
        profile: 'default',
        handle: 'default',
        reachable: true
      }
    ]
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({
    results: [{ ...hit, session_id: 'local-only', profile: 'default' }]
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))

  expect(result.current.failed).toBe(false)
  expect(search).toHaveBeenCalledTimes(1)
  expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', profile: 'default' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ profile: 'unserved-local' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ profile: 'local-alias' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'cloud-asleep' }))
  expect(search).not.toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'cloud-auth' }))
})

it('skips cached $profiles when the active owner connection is deferred or unreachable', async () => {
  $apiRequestScope.set({ connectionId: 'ssh-box', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'ssh-box',
    sources: [{ connectionId: 'ssh-box', kind: 'remote', label: 'SSH Box', reachable: true, error: 'connect-on-demand' }],
    agents: [
      {
        connectionId: 'ssh-box',
        connectionKind: 'remote',
        connectionLabel: 'SSH Box',
        profile: 'default',
        handle: 'default',
        reachable: true
      }
    ]
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({ results: [] })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))

  expect(result.current.failed).toBe(false)
  expect(search).not.toHaveBeenCalled()
})

it('searches a deferred SSH source this window holds an open socket to', async () => {
  $apiRequestScope.set({ connectionId: 'ssh-box', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'ssh-box',
    sources: [{ connectionId: 'ssh-box', kind: 'remote', label: 'SSH Box', reachable: true, error: 'connect-on-demand' }],
    agents: []
  })
  reportConnectionSocket({}, 'ssh-box', 'open')
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({ results: [] })
  renderHook(() => useSimplifiedSessionSearch('found'))

  await waitFor(() =>
    expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'ssh-box', profile: 'default' }))
  )
})

it('searches the SSH machine this window is connected to, with no pooled socket', async () => {
  $apiRequestScope.set({ connectionId: 'ssh-box', profile: 'default' })
  setConnection({ connectionId: 'ssh-box', mode: 'remote' } as never)
  setGatewayState('open')
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'ssh-box',
    sources: [{ connectionId: 'ssh-box', kind: 'remote', label: 'SSH Box', reachable: true, error: 'connect-on-demand' }],
    agents: []
  })
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({ results: [] })
  renderHook(() => useSimplifiedSessionSearch('found'))

  await waitFor(() =>
    expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'ssh-box', profile: 'default' }))
  )
})

it('skips a deferred SSH source whose open socket was torn down', async () => {
  $apiRequestScope.set({ connectionId: 'ssh-box', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'ssh-box',
    sources: [{ connectionId: 'ssh-box', kind: 'remote', label: 'SSH Box', reachable: true, error: 'connect-on-demand' }],
    agents: []
  })
  const socket = {}
  reportConnectionSocket(socket, 'ssh-box', 'open')
  retireConnectionSocket(socket)
  const search = vi.spyOn(api, 'hermesApi').mockResolvedValue({ results: [] })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))

  expect(search).not.toHaveBeenCalled()
})

it('searches once per agent when typing pauses, and a slow SSH machine holds back only its own hits', async () => {
  vi.useFakeTimers()
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'local',
    sources: [{ connectionId: 'ssh-box', kind: 'ssh', label: 'Box', reachable: true, error: 'connect-on-demand' }],
    agents: ['default', 'a', 'b', 'c'].map(profile => ({
      connectionId: 'ssh-box',
      connectionKind: 'ssh' as const,
      connectionLabel: 'Box',
      handle: profile,
      profile
    }))
  })
  reportConnectionSocket({}, 'ssh-box', 'open')
  const search = vi
    .spyOn(api, 'hermesApi')
    .mockImplementation(request =>
      request.connectionId === 'ssh-box' ? new Promise(() => {}) : Promise.resolve({ results: [hit] })
    )

  try {
    const { rerender, result } = renderHook(({ query }) => useSimplifiedSessionSearch(query), {
      initialProps: { query: '' }
    })

    for (let length = 1; length <= 10; length++) {
      rerender({ query: 'quokkafest'.slice(0, length) })
      await act(() => vi.advanceTimersByTimeAsync(250))
    }

    await act(() => vi.advanceTimersByTimeAsync(1_000))
    const paths = search.mock.calls.filter(([request]) => request.connectionId === 'ssh-box').map(([{ path }]) => path)
    expect(paths).toHaveLength(4)
    expect(paths.every(path => path.includes('q=quokkafest&'))).toBe(true)
    expect(result.current).toMatchObject({ pending: true, rows: [{ id: 'same' }] })
  } finally {
    vi.useRealTimers()
  }
})
