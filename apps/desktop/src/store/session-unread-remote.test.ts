import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

type Owner = null | string | { connectionId?: null | string; profile?: null | string }

const patch = vi.fn<(id: string, unread: boolean, profile?: Owner) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

vi.mock('@/hermes', () => ({
  // The store only needs the REST mutation; keep the mock minimal.
  setApiRequestProfile: () => {},
  setSessionUnreadRemote: (id: string, unread: boolean, profile?: Owner) => patch(id, unread, profile)
}))

import { nextDeltaFenceTick } from '@/store/delta-refresh-watermarks'
import { $messagingSessions, $sessions } from '@/store/session'

import {
  $unreadWriteGuard,
  clearUnreadOnOpen,
  confirmUnreadWrites,
  isSessionInUnreadSlices,
  markSessionUnread
} from './session-unread-remote'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

beforeEach(() => {
  $sessions.set([])
  $unreadWriteGuard.set(new Map())
  patch.mockClear()
})

afterEach(() => {
  $sessions.set([])
  $unreadWriteGuard.set(new Map())
})

describe('markSessionUnread', () => {
  it('optimistically paints the row, then PATCHes with the owning profile', async () => {
    $sessions.set([row('a', { profile: 'work', unread: false })])

    await markSessionUnread('a', true)

    expect(patch).toHaveBeenCalledWith('a', true, 'work')
    expect($sessions.get().find(s => s.id === 'a')?.unread).toBe(true)
  })

  it('keeps the write guarded through unrelated slice updates until a new row confirms it', async () => {
    $sessions.set([row('a')])
    const stale = nextDeltaFenceTick()
    await markSessionUnread('a', true)
    $sessions.set($sessions.get().map(r => ({ ...r, pinned: true })))
    $messagingSessions.set([])
    $sessions.set([...$sessions.get(), row('b')])
    $sessions.set([row('a', { unread: false })])
    expect($unreadWriteGuard.get().get('a')?.value).toBe(true)
    confirmUnreadWrites([row('a', { unread: true })], stale)
    expect($unreadWriteGuard.get().has('a')).toBe(true)
    confirmUnreadWrites([row('a', { unread: true })], nextDeltaFenceTick())
    expect($unreadWriteGuard.get().has('a')).toBe(false)
  })

  it('restores the last saved state when two quick opposite changes both fail', async () => {
    $sessions.set([row('a', { unread: false })])
    patch.mockRejectedValueOnce(new Error('offline')).mockRejectedValueOnce(new Error('offline'))
    const first = markSessionUnread('a', true)
    const second = markSessionUnread('a', false)

    expect($sessions.get()[0].unread).toBe(false)
    expect((await Promise.allSettled([first, second])).map(r => r.status)).toEqual(['rejected', 'rejected'])
    expect($sessions.get()[0].unread).toBe(false)
  })

  it('no-ops for a runtime-only session with no persisted row', async () => {
    await markSessionUnread('ghost', true)

    expect(patch).not.toHaveBeenCalled()
  })

  it('rolls back the row and rethrows when the PATCH fails', async () => {
    $sessions.set([row('a', { unread: false })])
    patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))

    await expect(markSessionUnread('a', true)).rejects.toThrow('offline')

    // The backend kept the old value, so the optimistic flip is undone and
    // the guard is released (nothing to fence a page about).
    expect($sessions.get().find(s => s.id === 'a')?.unread).toBe(false)
    expect($unreadWriteGuard.get().has('a')).toBe(false)
  })
})

describe('clearUnreadOnOpen', () => {
  it('no-ops for a session that is already read', async () => {
    $sessions.set([row('a', { unread: false })])

    await clearUnreadOnOpen('a')

    expect(patch).not.toHaveBeenCalled()
  })

  it('PATCHes read for an unread session, using its owning profile', async () => {
    $sessions.set([row('a', { profile: 'p2', unread: true })])

    await clearUnreadOnOpen('a')

    expect(patch).toHaveBeenCalledWith('a', false, 'p2')
    expect($sessions.get().find(s => s.id === 'a')?.unread).toBe(false)
  })

  it("routes the read to the gateway that listed the row, not the window's own", async () => {
    // A remote-only profile listed from another gateway: this window's backend
    // has no such profile and refuses the write.
    $sessions.set([row('a', { connection_id: 'machine-b', profile: 'agent-a', unread: true })])

    await clearUnreadOnOpen('a')

    expect(patch).toHaveBeenCalledWith('a', false, { connectionId: 'machine-b', profile: 'agent-a' })
  })

  it('swallows a failed PATCH (the next honest refresh heals the dot)', async () => {
    $sessions.set([row('a', { unread: true })])
    patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))

    await expect(clearUnreadOnOpen('a')).resolves.toBeUndefined()
  })
})

describe('confirmUnreadWrites', () => {
  it('keeps the guard while a page contradicts a write still in flight', () => {
    const guard = new Map<string, { at: number; value: boolean }>()
    guard.set('a', { at: Date.now(), value: true })
    $unreadWriteGuard.set(guard)

    // A list request issued before the PATCH still says read. Honouring it
    // would silently undo the mark the user just made.
    confirmUnreadWrites([row('a', { unread: false })], nextDeltaFenceTick())

    expect($unreadWriteGuard.get().has('a')).toBe(true)
  })
})

describe('isSessionInUnreadSlices', () => {
  it('detects rows held in loaded recents/messaging slices and ignores missing or other-owner rows', () => {
    const local = row('a', { profile: 'default' })
    const msg = row('m', { profile: 'default', source: 'telegram' })
    const remote = row('a', { connection_id: 'machine-b', profile: 'default' })
    $sessions.set([local])
    $messagingSessions.set([msg])

    expect(isSessionInUnreadSlices(local)).toBe(true)
    expect(isSessionInUnreadSlices(msg)).toBe(true)
    expect(isSessionInUnreadSlices(remote)).toBe(false)
    expect(isSessionInUnreadSlices(row('missing'))).toBe(false)
  })
})