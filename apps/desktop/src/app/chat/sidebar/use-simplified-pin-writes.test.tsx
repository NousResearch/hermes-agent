import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import * as apiClient from '@/api/client'
import { $apiRequestScope, setApiRequestLocalMode } from '@/api/client'
import * as sessionsApi from '@/api/sessions'
import * as iaMetrics from '@/store/ia-metrics'
import { $pinnedSessionIds } from '@/store/layout'
import { $portalProjectSessions } from '@/store/portal-projects'
import { $sessions } from '@/store/session'
import { $sessionPinWriteIntent, resetSessionPinMirror } from '@/store/session-pin-sync'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { $sessionTiles, knownOwnerForSession } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

const retryArgs = [undefined, undefined, undefined, { shouldRetry: expect.any(Function) }] as const

import { simplifiedPins } from './simplified-session-model'
import { $simplifiedPinnedRows, useSimplifiedPinWrites } from './use-simplified-pin-writes'

const row = makeSessionInfo({ id: 'chat', connection_id: 'gateway-a', profile: 'research', pinned: false })

afterEach(() => {
  cleanup()
  $apiRequestScope.set({ connectionId: null, profile: null })
  setApiRequestLocalMode(false)
  $simplifiedPinnedRows.set(new Map())
  $portalProjectSessions.set({})
  $sessions.set([])
  $sessionTiles.set([])
  // A settled write records module-global pin-sync state.
  $pinnedSessionIds.set([])
  resetSessionPinMirror()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

it('shows a pin immediately, ignores repeat clicks during the write, and fences stale refreshes', async () => {
  const record = vi.fn()
  vi.spyOn(iaMetrics, 'captureIaRecorder').mockReturnValue(record)
  let resolve!: (value: unknown) => void

  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
    () =>
      new Promise(done => {
        resolve = done
      })
  )

  const refresh = vi.fn()
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', refresh))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(row, true)
  })
  expect(simplifiedPins([row], [], new Set(), result.current.value)).toEqual([row])
  expect(result.current.pending(row)).toBe(true)
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  expect(record).not.toHaveBeenCalled()
  expect(write).toHaveBeenCalledTimes(1)
  expect(write).toHaveBeenCalledWith(
    'chat',
    'PATCH',
    { pinned: true },
    { connectionId: 'gateway-a', profile: 'research' },
    ...retryArgs
  )
  await act(async () => {
    resolve({ ok: true })
    await request
  })
  expect(record.mock.calls).toEqual([['ia.pin.pinned']])
  expect(refresh).toHaveBeenCalledOnce()
  expect(result.current.pending(row)).toBe(false)
  expect(simplifiedPins([{ ...row }], [], new Set(), result.current.value)).toHaveLength(1)
})

it('keeps a rapid unpin from being undone by a late pin page and expires the write guard', async () => {
  vi.useFakeTimers()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  await act(async () => {
    await result.current.setPinned(row, false)
  })
  expect(simplifiedPins([{ ...row, pinned: true }], ['chat'], new Set(['chat']), result.current.value)).toEqual([])
  // act() returns a thenable; the assertions below are synchronous.
  void act(() => vi.advanceTimersByTime(10_000))
  expect(result.current.value(row)).toBeUndefined()
})

it('drops the local pin id of a chat it unpins, but keeps it when the write fails', async () => {
  const local = makeSessionInfo({ id: 'older', pinned: true })
  const write = vi
    .spyOn(sessionsApi, 'mutateSessionHttp')
    .mockRejectedValueOnce(new Error('write failed'))
    .mockResolvedValue({ ok: true })
  $pinnedSessionIds.set(['older'])
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))

  await act(async () => {
    await expect(result.current.setPinned(local, false)).rejects.toThrow('write failed')
  })
  expect($pinnedSessionIds.get()).toEqual(['older'])

  await act(async () => {
    await result.current.setPinned(local, false)
  })
  expect(write).toHaveBeenCalledTimes(2)
  expect($pinnedSessionIds.get()).toEqual([])
})

it('rolls back a rejected write and permits retry', async () => {
  const failure = new Error('write failed')

  const write = vi
    .spyOn(sessionsApi, 'mutateSessionHttp')
    .mockRejectedValueOnce(failure)
    .mockResolvedValue({ ok: true })

  const refresh = vi.fn()
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', refresh))
  await act(async () => {
    await expect(result.current.setPinned(row, true)).rejects.toThrow('write failed')
  })
  expect(result.current.value(row)).toBeUndefined()
  expect(result.current.pending(row)).toBe(false)
  expect(refresh).not.toHaveBeenCalled()
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  expect(write).toHaveBeenCalledTimes(2)
  expect(result.current.value(row)).toBe(true)
})

it('keeps owner identity across gateway changes and does not roll back an acknowledged write on refresh failure', async () => {
  const record = vi.fn()
  vi.spyOn(iaMetrics, 'captureIaRecorder').mockReturnValue(record)
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const refresh = vi.fn().mockRejectedValue(new Error('refresh failed'))

  const { result, rerender } = renderHook(({ owner }) => useSimplifiedPinWrites(owner, refresh), {
    initialProps: { owner: 'gateway-a' }
  })

  await act(async () => {
    await expect(result.current.setPinned(row, true)).rejects.toThrow('refresh failed')
  })
  expect(record.mock.calls).toEqual([['ia.pin.pinned']])
  expect(result.current.value(row)).toBe(true)
  expect(result.current.value({ ...row, profile: 'other' })).toBeUndefined()
  rerender({ owner: 'gateway-b' })
  expect(result.current.value(row)).toBe(true)
  expect(result.current.value({ ...row, connection_id: 'gateway-b' })).toBeUndefined()
})

it('does not assign the foreground registry owner to a legacy untagged row', async () => {
  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const legacy = { ...row, connection_id: undefined }
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-b', vi.fn()))
  await act(async () => {
    await result.current.setPinned(legacy, true)
  })
  expect(write).toHaveBeenCalledWith(
    'chat',
    'PATCH',
    { pinned: true },
    {
      connectionId: null,
      pinnedRoute: true,
      profile: 'research'
    },
    ...retryArgs
  )
  expect(result.current.value({ ...legacy, connection_id: 'gateway-b' })).toBeUndefined()
})

it.each([
  [
    'local mode',
    () => {
      setApiRequestLocalMode(true)
    }
  ],
  [
    'a remote registry scope',
    () => {
      $apiRequestScope.set({ connectionId: 'remote-b', profile: 'default' })
    }
  ]
])('never pins an untagged row through the ambient scope (%s)', async (_label, arrange) => {
  arrange()
  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  // No tag: the write must keep the primary route, not borrow `local` or the window's remote tag.
  const bare = makeSessionInfo({ id: 'bare-local', profile: 'default' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(bare, true)
  })

  expect(write).toHaveBeenCalledWith(
    'bare-local',
    'PATCH',
    { pinned: true },
    {
      connectionId: null,
      pinnedRoute: true,
      profile: 'default'
    },
    ...retryArgs
  )
})

it('drops a search pin kept under its pre-roster connection once installIdOf folds it', async () => {
  vi.useFakeTimers()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  let folded = false
  const installIdOf = (connectionId: string) =>
    folded && (connectionId === 'ssh-box' || connectionId === 'local') ? 'gw-shared' : undefined
  const hit = makeSessionInfo({ id: 'search-only', connection_id: 'ssh-box', profile: 'default', pinned: true })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn(), installIdOf))

  // The fleet roster has not landed yet, so the guard is kept under `connection:ssh-box`.
  await act(async () => {
    await result.current.setPinned(hit, true)
  })
  expect([...$simplifiedPinnedRows.get().keys()]).toEqual(['["connection:ssh-box","default","search-only"]'])

  // The roster lands: the same chat now folds onto its install id.
  folded = true
  expect(result.current.value(hit)).toBe(true)

  await act(async () => {
    await result.current.setPinned(hit, false)
  })
  expect($simplifiedPinnedRows.get().size).toBe(0)
  expect(result.current.value(hit)).toBe(false)

  // Expiring the guard must not resurrect the stale pre-roster entry.
  await act(async () => {
    vi.advanceTimersByTime(10_001)
  })
  expect($simplifiedPinnedRows.get().size).toBe(0)
  expect(result.current.value(hit)).toBeUndefined()
  expect(result.current.rows).toEqual([])
})

it('unpins an untagged primary row instead of its remote same-ID twin open in a tile', async () => {
  const requests: Array<{ connectionId?: null | string; method?: string; path: string }> = []
  vi.spyOn(apiClient, 'hermesApi').mockImplementation(async request => {
    requests.push({ connectionId: request.connectionId, method: request.method, path: request.path })

    return (
      request.method === 'PATCH' ? { ok: true } : { exists: true, runtime_generation: 1, runtime_revision: 1 }
    ) as never
  })
  // The twin is open in a tile on the remote machine, so the real owner lookup
  // resolves that route first. The clicked sidebar row, however, is the
  // untagged primary row: its unpin must never travel to the tile's machine.
  $sessionTiles.set([{ storedSessionId: 'twin', ownerRoute: { connectionId: 'remote-b', profile: 'default' } }])
  expect(knownOwnerForSession('twin')).toMatchObject({ connectionId: 'remote-b' })

  const primary = makeSessionInfo({ id: 'twin', profile: 'default', pinned: true, title: 'Home plan' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))
  await act(async () => {
    await result.current.setPinned(primary, false)
  })

  expect(requests.map(request => request.path)).toContain('/api/sessions/twin')
  expect(requests.some(request => request.connectionId === 'remote-b')).toBe(false)
  expect(requests.find(request => request.method === 'PATCH')).toMatchObject({
    connectionId: null,
    path: '/api/sessions/twin'
  })
})

it('clears every connection to one gateway when one route unpins the shared pin', async () => {
  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const installIdOf = (connectionId: string) =>
    connectionId === 'direct' || connectionId === 'ssh' ? 'gw-shared' : undefined
  const direct = makeSessionInfo({ connection_id: 'direct', id: 'chat', profile: 'default', pinned: true })
  const ssh = makeSessionInfo({ connection_id: 'ssh', id: 'chat', profile: 'default', pinned: true })
  $sessions.set([direct, ssh])

  const { result: hook } = renderHook(() => useSimplifiedPinWrites('direct', vi.fn(), installIdOf))
  await act(async () => {
    await hook.current.setPinned(direct, false)
  })

  // Both routes reach ONE gateway, so the write and its paint cover the chat, not just `direct`.
  expect(write).toHaveBeenCalledWith(
    'chat',
    'PATCH',
    { pinned: false },
    {
      connectionId: 'direct',
      profile: 'default'
    },
    ...retryArgs
  )
  expect($sessions.get().every(row => row.pinned === false)).toBe(true)
  expect(hook.current.value(ssh)).toBe(false)
  expect(simplifiedPins($sessions.get(), ['chat'], new Set(), hook.current.value, 'direct', installIdOf)).toEqual([])
})

it('restores the last acknowledged pin if a quick unpin fails before the list catches up', async () => {
  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  write.mockRejectedValueOnce(new Error('unpin failed'))
  await act(async () => {
    await expect(result.current.setPinned(row, false)).rejects.toThrow('unpin failed')
  })
  expect(result.current.value(row)).toBe(true)
  expect(simplifiedPins([row], [], new Set(), result.current.value)).toHaveLength(1)
})

it('keeps a pin attached to the same conversation after compression replaces its session id', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  const compressed = { ...row, id: 'new-tip', _lineage_root_id: row.id }
  expect(result.current.value(compressed)).toBe(true)
  expect(result.current.value({ ...compressed, profile: 'other' })).toBeUndefined()
  expect(result.current.rows[0].connection_id).toBe('gateway-a')
})

it('retains a confirmed remote search pin after the guard expires and the sidebar remounts', async () => {
  vi.useFakeTimers()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const first = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  const remote = { ...row, connection_id: 'gateway-b' }
  await act(async () => {
    await first.result.current.setPinned(remote, true)
  })
  void act(() => vi.advanceTimersByTime(10_001))
  expect(first.result.current.value(remote)).toBeUndefined()
  expect(first.result.current.rows).toContainEqual(
    expect.objectContaining({ connection_id: 'gateway-b', pinned: true })
  )
  first.unmount()
  const second = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  expect(simplifiedPins(second.result.current.rows, [], new Set())).toContainEqual(
    expect.objectContaining({ id: row.id, pinned: true })
  )
})

it('lets a newer header intent supersede a sidebar guard only for the same owner', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  await act(async () => {
    await result.current.setPinned(row, true)
  })
  act(() => $sessionPinWriteIntent.set({ id: row.id, profile: 'research', connectionId: 'gateway-b', value: false }))
  expect(result.current.value(row)).toBe(true)
  act(() => $sessionPinWriteIntent.set({ id: row.id, profile: 'research', connectionId: 'gateway-a', value: false }))
  expect(result.current.value(row)).toBeUndefined()
  expect(result.current.rows).toEqual([])
})

it('supersedes a bare local write with an intent stamped for the ambient local owner', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const bare = makeSessionInfo({ id: 'older-local', profile: 'default', title: 'Older local' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(bare, true)
  })
  expect($simplifiedPinnedRows.get().size).toBe(1)

  // A tab menu / tile header / Command Center unpin stamps the ambient tag
  // (`local`) while the sidebar's untagged row keyed itself with `""`. The
  // newer intent must supersede the retained row and its optimistic value.
  act(() => $sessionPinWriteIntent.set({ connectionId: 'local', id: bare.id, profile: 'default', value: false }))

  expect(result.current.value(bare)).toBeUndefined()
  expect(result.current.rows).toEqual([])
  expect($simplifiedPinnedRows.get().size).toBe(0)
})

it('keeps retained pins out of removed rows while allowing a failed removal to roll back', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const remote = { ...row, id: 'removed-remote-pin', connection_id: 'gateway-b' }
  const { result } = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  await act(async () => {
    await result.current.setPinned(remote, true)
  })
  act(() => tombstoneSessions([remote.id]))
  expect(result.current.rows).toEqual([])
  act(() => untombstoneSessions([remote.id]))
  expect(result.current.rows.length).toBeGreaterThan(0)
  act(() => tombstoneSessions([remote.id]))
  // The project tree prunes its membership after the server has confirmed removal.
  act(() => $removedSessionIds.set(new Set()))
  expect(result.current.rows).toEqual([])
})

it('does not resurrect an old pin when a newer shared write occurs after sidebar unmount', async () => {
  let resolve!: (value: unknown) => void
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
    () =>
      new Promise(done => {
        resolve = done
      })
  )
  const mounted = renderHook(() => useSimplifiedPinWrites('gateway-a', vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = mounted.result.current.setPinned(row, true)
  })
  mounted.unmount()
  $sessionPinWriteIntent.set({ id: row.id, connectionId: 'gateway-a', profile: 'research', value: false })
  await act(async () => {
    resolve({ ok: true })
    await request
  })
  expect($simplifiedPinnedRows.get().size).toBe(0)
})

it('keeps an untagged local FTS-only hit in Pinned while the window is local', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const hit = makeSessionInfo({ id: 'older-local', profile: 'default', title: 'Older local' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(hit, true)
  })

  // The ambient request is local, so the bare hit is this machine and must survive clearing search.
  expect(result.current.rows).toContainEqual(expect.objectContaining({ id: 'older-local', pinned: true }))
})

it('pins an untagged research FTS hit through the research profile scope', async () => {
  const mutate = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const hit = makeSessionInfo({ id: 'older-research', profile: 'research', title: 'Older research' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(hit, true)
  })

  expect(mutate).toHaveBeenCalledWith(
    'older-research',
    'PATCH',
    { pinned: true },
    {
      connectionId: null,
      pinnedRoute: true,
      profile: 'research'
    },
    ...retryArgs
  )
})

it('re-filters a bare search-only pin when the ambient request switches to another machine', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  const hit = makeSessionInfo({ id: 'older-bare', profile: 'default', title: 'Older bare' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(hit, true)
  })

  expect(result.current.rows).toContainEqual(expect.objectContaining({ id: 'older-bare' }))

  // The window's ambient request now lands on a remote backend: the bare row answers THAT machine,
  // so it must not linger as this local owner's pin (a stale memo kept it until now).
  act(() => $apiRequestScope.set({ connectionId: 'remote-a', profile: 'default' }))

  expect(result.current.rows).not.toContainEqual(expect.objectContaining({ id: 'older-bare' }))
})

it('repaints a secondary-gateway Portal cache on a direct unpin so it stays unpinned', async () => {
  vi.useFakeTimers()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const cached = makeSessionInfo({
    id: 'portal-secondary',
    pinned: true,
    profile: 'research',
    connection_id: 'gateway-b'
  })
  $portalProjectSessions.set({
    '["gateway-b","research"]::project': {
      failed: false,
      loading: false,
      sessionCount: 1,
      sessionIds: [cached.id],
      sessions: [cached]
    }
  })

  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(cached, false)
  })

  // The direct sidebar write settled for another machine: paint its cache, leave this window's
  // pin set alone.
  expect($portalProjectSessions.get()['["gateway-b","research"]::project'].sessions?.[0].pinned).toBe(false)
  expect($pinnedSessionIds.get()).toEqual([])

  // The 10 s guard lapses; without the repaint the stale `pinned: true` copy re-listed the chat.
  await act(async () => {
    vi.advanceTimersByTime(10_000)
  })
  expect(result.current.value(cached)).toBeUndefined()
  expect(
    simplifiedPins(
      $portalProjectSessions.get()['["gateway-b","research"]::project'].sessions ?? [],
      $pinnedSessionIds.get(),
      new Set(),
      result.current.value
    )
  ).toEqual([])
})

it('never keys an untagged local row under the ambient remote gateway', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  // A kept remote gateway is the window's ambient request scope while the local pool serves the
  // primary: an untagged row is local, never that gateway's.
  $apiRequestScope.set({ connectionId: 'gateway-b', profile: 'default' })
  const local = makeSessionInfo({ id: 'twin', profile: 'default', pinned: false, title: 'Local' })
  const remote = makeSessionInfo({
    id: 'twin',
    profile: 'default',
    pinned: false,
    title: 'Remote',
    connection_id: 'gateway-b'
  })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(remote, true)
  })

  expect(result.current.value(remote)).toBe(true)
  expect(result.current.value(local)).toBeUndefined()

  // Retention cleanup sees the unpinned local copy under the same (profile, id); it must not evict
  // the retained remote pin.
  act(() => $sessions.set([local]))
  expect($simplifiedPinnedRows.get().size).toBe(1)
  expect(result.current.rows).toContainEqual(expect.objectContaining({ connection_id: 'gateway-b', pinned: true }))
})

it('supersedes a bare local write with a local intent while a remote gateway is ambient', async () => {
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $apiRequestScope.set({ connectionId: 'gateway-b', profile: 'default' })
  const bare = makeSessionInfo({ id: 'local-open', profile: 'default', title: 'Local' })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn()))

  await act(async () => {
    await result.current.setPinned(bare, true)
  })
  expect($simplifiedPinnedRows.get().size).toBe(1)

  act(() => $sessionPinWriteIntent.set({ connectionId: 'local', id: bare.id, profile: 'default', value: false }))

  expect(result.current.value(bare)).toBeUndefined()
  expect(result.current.rows).toEqual([])
  expect($simplifiedPinnedRows.get().size).toBe(0)
})

it('keeps a pre-roster ssh write from settling over a newer local pin once the roster folds it', async () => {
  let resolve!: (value: unknown) => void
  const write = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
    () =>
      new Promise(done => {
        resolve = done
      })
  )
  let folded = false
  const installIdOf = (connectionId: string) =>
    folded && (connectionId === 'ssh-box' || connectionId === 'local') ? 'gw-shared' : undefined
  // `ssh-box` is this window's own gateway; the roster that folds the local route onto it has not landed.
  $apiRequestScope.set({ connectionId: 'ssh-box', profile: 'default' })
  const sshHit = makeSessionInfo({ id: 'shared-chat', connection_id: 'ssh-box', profile: 'default', pinned: false })
  const { result } = renderHook(() => useSimplifiedPinWrites('local', vi.fn(), installIdOf))

  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(sshHit, true)
  })
  expect(write).toHaveBeenCalledTimes(1)

  // The roster lands: both routes now name one install, so the newer local intent names this chat.
  folded = true
  act(() => $sessionPinWriteIntent.set({ connectionId: 'local', id: sshHit.id, profile: 'default', value: false }))

  await act(async () => {
    resolve({ ok: true })
    await request
  })

  // The superseded ssh write must settle nothing: no retained pin, no optimistic value.
  expect($simplifiedPinnedRows.get().size).toBe(0)
  expect(result.current.value(sshHit)).toBeUndefined()
})

it('settles an ssh unpin against the local copy once the roster folds the routes mid-PATCH', async () => {
  vi.useFakeTimers()
  const refresh = vi.fn()
  let resolve!: (value: unknown) => void
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
    () =>
      new Promise(done => {
        resolve = done
      })
  )
  const ssh = makeSessionInfo({ id: 'chat', connection_id: 'ssh', profile: 'default', pinned: true })
  const local = makeSessionInfo({ id: 'chat', profile: 'default', pinned: true })
  $sessions.set([ssh, local])
  $pinnedSessionIds.set(['chat'])
  const { result, rerender } = renderHook(
    ({ resolveInstall }: { resolveInstall: (connectionId: string) => string | undefined }) =>
      useSimplifiedPinWrites('local', refresh, resolveInstall),
    { initialProps: { resolveInstall: (_connectionId: string) => undefined as string | undefined } }
  )

  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(ssh, false)
  })

  // The fleet roster lands while the PATCH is still out: `ssh` and `local` are one gateway.
  rerender({
    resolveInstall: (connectionId: string) =>
      connectionId === 'ssh' || connectionId === 'local' ? 'gw-shared' : undefined
  })

  await act(async () => {
    resolve({ ok: true })
    await request
  })
  await act(async () => {
    vi.advanceTimersByTime(11_000)
  })

  // The unpin settled the chat, not just the route it travelled: neither copy comes back pinned.
  expect($sessions.get().map(session => session.pinned)).toEqual([false, false])
  expect($pinnedSessionIds.get()).toEqual([])
  expect(result.current.rows).toEqual([])
})

it('clears a retained search pin once installIdOf resolves after guard expiry with no other store changes', async () => {
  vi.useFakeTimers()
  const refresh = vi.fn()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const sshHit = makeSessionInfo({ id: 'older-pin', connection_id: 'ssh', profile: 'default', pinned: false })
  const localUnpinned = makeSessionInfo({ id: 'older-pin', profile: 'default', pinned: false })
  $sessions.set([localUnpinned])

  const { result, rerender } = renderHook(
    ({ resolveInstall }: { resolveInstall: (connectionId: string) => string | undefined }) =>
      useSimplifiedPinWrites('local', refresh, resolveInstall),
    { initialProps: { resolveInstall: (_connectionId: string) => undefined as string | undefined } }
  )

  await act(() => result.current.setPinned(sshHit, true))
  await act(async () => {
    vi.advanceTimersByTime(11_000)
  })
  expect($simplifiedPinnedRows.get().size).toBe(1)

  // Only the roster resolver updates: now `ssh` and `local` share one install, so the loaded
  // unpinned local row must immediately clear the stale retained ssh search pin.
  rerender({
    resolveInstall: (connectionId: string) =>
      connectionId === 'ssh' || connectionId === 'local' ? 'gw-shared' : undefined
  })

  expect($simplifiedPinnedRows.get().size).toBe(0)
})
