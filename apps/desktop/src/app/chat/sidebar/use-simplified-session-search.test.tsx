import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as api from '@/api/client'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'

import { useSimplifiedSessionSearch } from './use-simplified-session-search'

const hit = { session_id: 'same', model: null, role: null, session_started: null, snippet: 'found', source: null }
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $fleetRoster.set(null)
  $profiles.set([])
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
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.rows).toHaveLength(1))

  // One answer for one backend: the ambient profile row and the roster agent are the same owner,
  // so a second search would only return the same chats under a conflicting owner tag (HADESK-608).
  expect(search).toHaveBeenCalledTimes(1)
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
})

it('reports a failed search instead of presenting it as an empty successful result', async () => {
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockRejectedValue(new Error('offline'))
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.failed).toBe(true))
  expect(result.current.pending).toBe(false)
})

it('names the agent that failed and Retry asks only that agent, keeping the answers already shown', async () => {
  $apiRequestScope.set({ connectionId: 'alpha', profile: 'default' })
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  $fleetRoster.set({
    sources: [],
    agents: [{ connectionId: 'beta', profile: 'ops', connectionLabel: 'Beta', connectionKind: 'remote', handle: 'ops' }]
  })
  let betaUp = false
  const search = vi.spyOn(api, 'hermesApi').mockImplementation(async request => {
    if (request.connectionId === 'beta' && !betaUp) {
      throw new Error('offline')
    }

    return { results: [{ ...hit, session_id: `${request.connectionId}-hit` }] }
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.failed).toBe(true))
  expect(result.current.rows.map(row => row.id)).toEqual(['alpha-hit'])
  expect(result.current.failedScopes.map(scope => scope.label)).toEqual(['ops (Beta)'])

  betaUp = true
  search.mockClear()
  await act(() => result.current.retryFailed())
  await waitFor(() => expect(result.current.failed).toBe(false))
  expect(search).toHaveBeenCalledTimes(1)
  expect(search).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'beta', profile: 'ops' }))
  expect(result.current.rows.map(row => row.id)).toEqual(['alpha-hit', 'beta-hit'])
})

it('keeps ordinary search matches but routes the reserved canonical chat through its dedicated row', async () => {
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  vi.spyOn(api, 'hermesApi').mockResolvedValue({
    results: [
      { ...hit, session_id: 'canonical-tip', title: 'Bot Chat' },
      { ...hit, session_id: 'ordinary', title: 'Bot Chat notes' },
      { ...hit, session_id: 'untitled', title: null }
    ]
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.pending).toBe(false))
  expect(result.current.rows.map(row => row.id)).toEqual(['ordinary', 'untitled'])
})

it("an agent switch while a Retry is in flight never shows the previous agent's answer as a new hit", async () => {
  $apiRequestScope.set({ connectionId: 'alpha', profile: 'default' })
  $profiles.set([{ name: 'research', is_default: false }] as typeof $profiles.value)
  $fleetRoster.set({
    sources: [],
    agents: [{ connectionId: 'beta', profile: 'ops', connectionLabel: 'Beta', connectionKind: 'remote', handle: 'ops' }]
  })
  let release: (value: unknown) => void = () => undefined
  let betaCalls = 0
  vi.spyOn(api, 'hermesApi').mockImplementation(async request => {
    if (request.connectionId === 'beta') {
      betaCalls += 1

      if (betaCalls === 1) {
        throw new Error('offline')
      }

      // The retry hangs until after the agent switch.
      await new Promise(resolve => (release = resolve))
    }

    return { results: [{ ...hit, session_id: `${request.connectionId}-${request.profile}-hit` }] }
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.failed).toBe(true))

  let retry: Promise<void> = Promise.resolve()
  act(() => {
    retry = result.current.retryFailed()
  })
  await waitFor(() => expect(result.current.pending).toBe(true))
  // Switch agents: beta leaves the roster, so the search starts over against alpha alone.
  act(() => $fleetRoster.set({ sources: [], agents: [] }))
  await waitFor(() => expect(result.current.pending).toBe(false))
  await act(async () => {
    release(undefined)
    await retry
  })

  expect(result.current.failed).toBe(false)
  expect(result.current.rows.map(row => row.id)).toEqual(['alpha-research-hit'])
})
