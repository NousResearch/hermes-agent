import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import * as sessionsApi from '@/api/sessions'
import type * as Hermes from '@/hermes'
import type { SessionInfo } from '@/types/hermes'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  setSessionPinnedRemote: () => Promise.resolve({ ok: true })
}))

import { $pinnedSessionIds } from '@/store/layout'
import { $sessions, setConnection } from '@/store/session'
import { $unconfirmedPinWrites, resetSessionPinMirror, watchSessionPins } from '@/store/session-pin-sync'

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
  vi.restoreAllMocks()
})

function deferWrites() {
  const pending: ((value: unknown) => void)[] = []
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(() => new Promise(done => pending.push(done)))

  return () => pending.shift()?.({ ok: true })
}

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
