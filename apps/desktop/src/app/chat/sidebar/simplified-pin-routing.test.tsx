import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $sessionPinWriteIntent } from '@/store/session-pin-sync'
import { deferred } from '@/test/deferred'
import { installRestBridge } from '@/test/rest-bridge'
import { makeSessionInfo } from '@/test/session-info'

import { $simplifiedPinnedRows, useSimplifiedPinWrites } from './use-simplified-pin-writes'

afterEach(() => {
  cleanup()
  $simplifiedPinnedRows.set(new Map())
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  $sessionPinWriteIntent.set(null)
  $connectionsRegistry.set(null)
})

it.each([
  { profile: 'default', lostOwner: false },
  { profile: 'default', lostOwner: true },
  { profile: 'vps-only', lostOwner: true }
])('unpins the VPS chat in $profile from This device (lost owner: $lostOwner)', async ({ profile, lostOwner }) => {
  const remote = makeSessionInfo({ id: 'vps-chat', profile, connection_id: 'vps', pinned: true, started_at: 42 })
  const row = lostOwner ? { ...remote, connection_id: undefined } : remote
  setApiRequestConnection('local')
  setApiRequestProfile('default')
  const snapshot = deferred<object>()
  const snapshotStarted = deferred<void>()
  const mutations: unknown[] = []

  const api = installRestBridge(request => {
    if (request.path.startsWith('/api/profiles/sessions?')) {
      return { sessions: [remote] }
    }

    mutations.push(request)

    if (request.path.includes('/mutation-snapshot')) {
      snapshotStarted.resolve()

      return snapshot.promise
    }

    return { ok: true }
  })

  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    const write = result.current.setPinned(row, false)
    await snapshotStarted.promise
    setApiRequestConnection('other')
    snapshot.resolve({ exists: true, runtime_revision: 7, runtime_generation: 3 })
    await write
  })

  expect(api.mock.calls.filter(([r]) => r.path.startsWith('/api/profiles/sessions?'))).toHaveLength(lostOwner ? 1 : 0)
  expect(mutations).toEqual([
    expect.objectContaining({
      connectionId: 'vps',
      profile,
      path: `/api/sessions/vps-chat/mutation-snapshot?profile=${profile}`
    }),
    expect.objectContaining({
      connectionId: 'vps',
      profile,
      path: '/api/sessions/vps-chat',
      method: 'PATCH',
      body: expect.objectContaining({ pinned: false, profile, expected_revision: 7, expected_generation: 3 })
    })
  ])
  expect(result.current.value(remote)).toBe(false)
  expect(result.current.value(row)).toBe(false)
})

const stale = makeSessionInfo({ id: 'stale', profile: 'default', pinned: true, started_at: 42 })

it.each([
  { reason: 'missing row', sessions: [] },
  { reason: 'two sources', sessions: ['local', 'vps'].map(connection_id => ({ ...stale, connection_id })) },
  { reason: 'collapsed twin', sessions: [{ ...stale, connection_id: 'vps', _multiple_connection_sources: true }] },
  { reason: 'different creation time', sessions: [{ ...stale, connection_id: 'local', started_at: 1 }] }
])('sends no snapshot or write for an unresolved owner ($reason)', async ({ sessions }) => {
  setApiRequestConnection('local')
  const api = installRestBridge(() => ({ sessions }))
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))
  await act(async () => {
    await expect(result.current.setPinned(stale, false)).rejects.toThrow(/owner/i)
  })
  expect(api.mock.calls.map(([request]) => request.path)).toEqual([expect.stringContaining('/api/profiles/sessions?')])
  expect(result.current.value(stale)).toBeUndefined()
})

it('lets a newer pin on the recovered owner supersede an unpin waiting for its row', async () => {
  setApiRequestConnection('local')
  const page = deferred<object>()
  const api = installRestBridge(() => page.promise)
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(stale, false)
  })
  expect(result.current.pending(stale)).toBe(true)
  await act(async () => {
    await result.current.setPinned(stale, false)
    $sessionPinWriteIntent.set({ id: stale.id, connectionId: 'vps', profile: 'default', value: true })
    page.resolve({ sessions: [{ ...stale, connection_id: 'vps' }] })
    await request
  })
  expect(api).toHaveBeenCalledTimes(1)
  expect(result.current.pending(stale)).toBe(false)
  expect(result.current.value(stale)).toBeUndefined()
})

it('does not send a mutation to This device when the refreshed index still lacks the VPS owner', async () => {
  setApiRequestConnection('local')

  const api = installRestBridge(request => {
    if (request.path.startsWith('/api/profiles/sessions?')) {
      return { sessions: [stale] }
    }

    throw new Error('404: session not found')
  })

  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))
  await act(async () => {
    await expect(result.current.setPinned(stale, false)).rejects.toThrow(/session not found/)
  })
  expect(api.mock.calls.map(([request]) => request.path)).toEqual([
    expect.stringContaining('/api/profiles/sessions?'), '/api/sessions/stale?profile=default'
  ])
})

it('keeps a verified legacy profile override on its original route through the snapshot and PATCH', async () => {
  $connectionsRegistry.set({ version: 2, primary: 'local', secureTokenStorage: true, connections: [] })
  setApiRequestConnection(null)
  const row = { ...stale, profile: 'legacy' }

  const api = installRestBridge(request => {
    if (request.path.startsWith('/api/profiles/sessions?')) {
      return { sessions: [row] }
    }

    if (request.path.includes('/mutation-snapshot')) {
      setApiRequestConnection('other')

      return { exists: true, runtime_revision: 4, runtime_generation: 1 }
    }

    return request.method === 'PATCH' ? { ok: true } : row
  })

  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))
  await act(async () => { await result.current.setPinned(row, false) })
  expect(api.mock.calls.slice(1).map(([r]) => [r.method ?? 'GET', r.path, r.connectionId, r.profile])).toEqual([
    ['GET', '/api/sessions/stale?profile=legacy', null, 'legacy'],
    ['GET', '/api/sessions/stale/mutation-snapshot?profile=legacy', null, 'legacy'],
    ['PATCH', '/api/sessions/stale', null, 'legacy']
  ])
})
