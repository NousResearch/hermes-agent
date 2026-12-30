import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import * as client from '@/api/client'
import { setApiRequestConnection, setSessionOwnerResolver } from '@/api/client'
import * as sessionsApi from '@/api/sessions'
import type * as Hermes from '@/hermes'
import type { SessionInfo } from '@/types/hermes'

const remotePinWrite = vi.hoisted(() => vi.fn(() => Promise.resolve({ ok: true })))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  setSessionPinnedRemote: () => remotePinWrite()
}))

import { $pinnedSessionIds } from '@/store/layout'
import { readPinIntents, updatePinIntent } from '@/store/pinned-sessions'
import { $sessions, sessionPinId, setConnection } from '@/store/session'
import { $unconfirmedPinWrites, resetSessionPinMirror, watchSessionPins } from '@/store/session-pin-sync'
import { tombstoneSessions, untombstoneSessions } from '@/store/session-removal'

import { $simplifiedPinnedRows, useSimplifiedPinWrites } from './use-simplified-pin-writes'

// The sidebar's pin writes against the real pin sync: which local pin-set changes count as newer intent.

const row = (id: string, pinned: boolean, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, pinned, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const flush = () => Promise.resolve()

beforeAll(() => {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
  // Module state is process-global: attach the listeners once.
  watchSessionPins()
})

beforeEach(() => {
  $sessions.set([])
  $pinnedSessionIds.set([])
  // Pin sync only reconciles for a published connection whose scope the
  // connection-scoped stores are on; the local connection is the bare key.
  setConnection({ mode: 'local' } as never)
  resetSessionPinMirror()
})

afterEach(() => {
  cleanup()
  $simplifiedPinnedRows.set(new Map())
  remotePinWrite.mockReset()
  remotePinWrite.mockResolvedValue({ ok: true })
  vi.restoreAllMocks()
})

it('does not replay a sidebar unpin after a newer app pin wins the fence', async () => {
  const chat = row('sidebar-race', true)
  const writes: boolean[] = []
  let revision = 1

  // The real mutation client, fenced on the gateway: the older Unpin's stale-precondition retry is
  // what must not replay its payload over the Pin another window committed first.
  vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
    if (request.method !== 'PATCH') {
      return { exists: true, runtime_revision: revision, runtime_generation: 1 } as never
    }

    const body = request.body as { pinned: boolean; expected_revision: number }

    if (revision === 1 && !body.pinned) {
      // The other window journals and completes its pin before this unpin reaches the server.
      updatePinIntent(chat.id, { connectionId: null, profile: 'default', pinned: true, rev: 42 })
      await sessionsApi.setSessionPinnedRemote(chat.id, true, {
        connectionId: null,
        pinnedRoute: true,
        profile: 'default'
      })
    }

    if (body.expected_revision !== revision) {
      throw new Error('409: {"detail":"revision_conflict"}')
    }

    writes.push(body.pinned)
    revision += 1

    return { ok: true } as never
  })

  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))

  try {
    await act(async () => {
      await result.current.setPinned(chat, false)
    })

    // Only the newer Pin was written: the older Unpin settled as superseded instead of replaying.
    expect(writes).toEqual([true])
  } finally {
    updatePinIntent(chat.id, null)
  }
})

function deferWrites() {
  const pending: ((value: unknown) => void)[] = []
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(() => new Promise(done => pending.push(done)))

  return () => pending.shift()?.({ ok: true })
}

it('does not replay a pin after the chat is archived during the fence round trip', async () => {
  const chat = row('archived-pin', false, { profile: 'default' })
  $sessions.set([chat])
  let patches = 0

  vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
    if (request.method !== 'PATCH') {
      return { exists: true, runtime_generation: 1, runtime_revision: 1 } as never
    }

    patches += 1
    // The Archive commits before this Pin's stale fence can be re-read; replaying the Pin would
    // pin a chat the user just archived.
    tombstoneSessions([chat.id, sessionPinId(chat)])
    throw new Error('409: {"detail":"revision_conflict"}')
  })

  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))

  try {
    await act(async () => {
      await result.current.setPinned(chat, true)
    })

    // The retry was aborted instead of re-sending `pinned: true`, and the cancelled pin's overlay
    // is gone, so the chat does not look pinned.
    expect(patches).toBe(1)
    expect(result.current.value(chat)).toBeUndefined()
    expect($simplifiedPinnedRows.get().size).toBe(0)
  } finally {
    untombstoneSessions([chat.id, sessionPinId(chat)])
  }
})

it('lets a pin made in the app while a sidebar unpin is out win over it', async () => {
  const ack = deferWrites()
  const chat = row('older', true)
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(chat, false)
  })

  // Elsewhere in the app, before the sidebar's PATCH returns: pin the chat. It is not loaded, so the pin
  // waits, pending, and announces no write.
  $pinnedSessionIds.set(['older'])
  await flush()
  await act(async () => {
    ack()
    await request
  })

  expect($pinnedSessionIds.get()).toEqual(['older'])
  expect(result.current.value(chat)).toBeUndefined()
  expect(result.current.pending(chat)).toBe(false)
})

it('does not settle over a newer offline re-pin from another window', async () => {
  const chat = row('tip', true, { _lineage_root_id: 'root', profile: 'work' })
  $sessions.set([chat])
  const ack = deferWrites()
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(chat, false)
  })

  // The second window sees the committed unpin before this window receives its response.
  const newer = { connectionId: null, pinned: true, profile: 'work', rev: 42 }
  updatePinIntent('root', newer)
  try {
    await act(async () => {
      ack()
      await request
    })
    expect(readPinIntents().root).toEqual(newer)
    expect(result.current.value(chat)).toBeUndefined()
  } finally {
    updatePinIntent('root', null)
  }
})

it('does not overwrite a newer offline re-pin under an aliased owner targetProfile', async () => {
  remotePinWrite.mockRejectedValue(new Error('offline'))
  const chat = row('tip', true, { _lineage_root_id: 'root', profile: 'default' })
  $sessions.set([chat])
  setApiRequestConnection(null)
  setSessionOwnerResolver(id =>
    id === 'tip' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
  )
  const ack = deferWrites()
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  const older = {
    connectionId: 'remote-box',
    pinned: true,
    profile: 'remote-work',
    rev: 10,
    routeLocked: true as const
  }
  const newer = {
    connectionId: 'remote-box',
    pinned: true,
    profile: 'remote-work',
    rev: 42,
    routeLocked: true as const
  }
  updatePinIntent('root', older)
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(chat, false)
  })

  setSessionOwnerResolver(null)
  updatePinIntent('root', newer)
  try {
    await act(async () => {
      ack()
      await request
    })
    expect(result.current.value(chat)).toBeUndefined()
    expect($unconfirmedPinWrites.get().has('root')).toBe(false)
    expect(readPinIntents().root).toEqual(newer)
  } finally {
    setSessionOwnerResolver(null)
    updatePinIntent('root', null)
  }
})

it('clears an older aliased-owner journal entry after a sidebar unpin even if the hint disappears, without clearing a local primary entry', async () => {
  remotePinWrite.mockRejectedValue(new Error('offline'))
  const chat = row('tip', true, { _lineage_root_id: 'root', profile: 'default' })
  $sessions.set([chat])
  setApiRequestConnection(null)
  setSessionOwnerResolver(id =>
    id === 'tip' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
  )
  const older = {
    connectionId: 'remote-box',
    pinned: true,
    profile: 'remote-work',
    rev: 10,
    routeLocked: true as const
  }
  updatePinIntent('root', older)
  const ack = deferWrites()
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(chat, false)
  })

  setSessionOwnerResolver(null)
  try {
    await act(async () => {
      ack()
      await request
    })
    expect(readPinIntents().root).toBeUndefined()

    setSessionOwnerResolver(id =>
      id === 'tip' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
    )
    const localPrimary = { connectionId: null, pinned: true, profile: 'default', rev: 11, routeLocked: true as const }
    updatePinIntent('root', localPrimary)
    const ack2 = deferWrites()
    let request2!: Promise<void>
    act(() => {
      request2 = result.current.setPinned(chat, false)
    })
    await act(async () => {
      ack2()
      await request2
    })
    expect(readPinIntents().root).toEqual(localPrimary)
  } finally {
    setSessionOwnerResolver(null)
    updatePinIntent('root', null)
  }
})

it('still settles a sidebar unpin when a page, not the user, dropped the pin meanwhile', async () => {
  const ack = deferWrites()
  $sessions.set([row('paged', true)])
  await flush()
  expect($pinnedSessionIds.get()).toEqual(['paged'])
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(row('paged', true), false)
  })

  // A page already showing the unpin: the pin sync adopts it.
  $sessions.set([row('paged', false)])
  await flush()
  expect($pinnedSessionIds.get()).toEqual([])
  await act(async () => {
    ack()
    await request
  })

  // Settled: the guard fences a later page from before the write.
  expect($unconfirmedPinWrites.get().has('paged')).toBe(true)
  $sessions.set([row('paged', true)])
  await flush()
  expect($pinnedSessionIds.get()).toEqual([])
})

it('keeps a sidebar pin on another gateway when a same-id chat here is toggled meanwhile', async () => {
  const ack = deferWrites()
  const remote = row('twin', false, { connection_id: 'other-gateway' })
  const { result } = renderHook(() => useSimplifiedPinWrites(null, vi.fn()))
  let request!: Promise<void>
  act(() => {
    request = result.current.setPinned(remote, true)
  })

  // The local pin set covers this gateway only: pinning its same-id chat is not about the remote one.
  $pinnedSessionIds.set(['twin'])
  await flush()
  await act(async () => {
    ack()
    await request
  })

  expect(result.current.value(remote)).toBe(true)
  expect(result.current.pending(remote)).toBe(false)
})
