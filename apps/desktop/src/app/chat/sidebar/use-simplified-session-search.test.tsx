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

// The redesigned sidebar lists one row per matching MESSAGE under the search field; the mapper into
// SessionInfo drops them, so the hook has to hand the raw results back or there is nothing to list.
it('carries per-message hits through to the caller, once per owner', async () => {
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    primaryConnectionId: 'local',
    sources: [{ connectionId: 'local', kind: 'local', label: 'This device', reachable: true }],
    agents: [
      { connectionId: 'local', connectionKind: 'local', connectionLabel: 'This device', profile: 'default', handle: 'default' }
    ]
  })
  vi.spyOn(api, 'hermesApi').mockResolvedValue({
    results: [
      { ...hit, session_id: 'with-hits', hits: [{ message_id: 42, role: 'assistant', snippet: 'found', timestamp: 1 }] },
      { ...hit, session_id: 'no-hits' }
    ]
  })
  const { result } = renderHook(() => useSimplifiedSessionSearch('found'))
  await waitFor(() => expect(result.current.rows).toHaveLength(2))

  // Only the session that reported hits is listed, and it keeps the stored id the jump targets.
  expect(result.current.hitResults).toHaveLength(1)
  expect(result.current.hitResults[0]).toMatchObject({ session_id: 'with-hits' })
  expect(result.current.hitResults[0].hits?.[0].message_id).toBe(42)
})
