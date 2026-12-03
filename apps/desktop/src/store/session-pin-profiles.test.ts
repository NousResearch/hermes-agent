import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { resolvePinnedSessions } from '@/app/chat/sidebar/session-index'
import type { SessionInfo } from '@/types/hermes'

const patch = vi.fn<(id: string, pinned: boolean, profile?: null | string) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

vi.mock('@/hermes', () => ({
  // The layout store reaches the profile store, which sets the request profile
  // at import time; this suite only cares about the pin calls.
  setApiRequestProfile: () => {},
  setSessionPinnedRemote: (id: string, pinned: boolean, profile?: null | string) => patch(id, pinned, profile)
}))

import { $pinnedSessionIds, clearPinOwnership, pinSession, unpinSession } from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'
import { $cronSessions, $messagingSessions, $sessions } from '@/store/session'

import { resetSessionPinMirror, watchSessionPins } from './session-pin-sync'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const flush = () => Promise.resolve()

/** The Pinned section of a sidebar showing exactly these rows. */
const pinnedSection = (rows: SessionInfo[]) => {
  const byAnyId = new Map(rows.map(session => [session.id, session]))

  return resolvePinnedSessions($pinnedSessionIds.get(), byAnyId, rows, new Set())
}

beforeAll(() => {
  ;(globalThis as { window?: unknown }).window ??= {}
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
  watchSessionPins()
})

beforeEach(() => {
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $pinnedSessionIds.set([])
  // The owner map and the tombstone map are per-connection and PERSISTED, so
  // one test's pin ownership would otherwise decide the next test's outcome.
  clearPinOwnership()
  resetSessionPinMirror()
  patch.mockClear()
})

afterEach(() => {
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $pinnedSessionIds.set([])
  clearPinOwnership()
  resetSessionPinMirror()
})

describe('per-profile pinned session lists', () => {
  it('does not list a pin made in profile A among profile B\'s rows', async () => {
    // The conversation lives in profile "work"; the user pins it there.
    $sessions.set([row('chat', { profile: 'work', pinned: false })])
    pinSession('chat')
    await flush()

    // Profile B's page: the same id, a different conversation.
    const inB = row('chat', { profile: 'other' })

    expect(pinnedSection([inB])).toEqual([])
  })

  it('still lists the pin in the profile that owns it', async () => {
    $sessions.set([row('chat', { profile: 'work', pinned: false })])
    pinSession('chat')
    await flush()

    const owned = row('chat', { profile: 'work' })

    expect(pinnedSection([owned]).map(session => session.id)).toEqual(['chat'])
  })

  it('does not leak a pin made in profile A into profile B while B is active', async () => {
    $activeGatewayProfile.set('other')

    try {
      // The window shows "other", but the chat belongs to "work".
      $sessions.set([row('chat', { profile: 'work', pinned: false })])
      pinSession('chat')
      await flush()

      // The durable write goes to the profile that OWNS the pin.
      expect(patch).toHaveBeenCalledWith('chat', true, 'work')
      expect(patch).not.toHaveBeenCalledWith('chat', true, 'other')

      const inB = row('chat', { profile: 'other' })

      expect(pinnedSection([inB])).toEqual([])
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('routes an unpin to the profile that owns the pin, not the active one', async () => {
    $sessions.set([row('chat', { profile: 'work', pinned: false })])
    pinSession('chat')
    await flush()
    patch.mockClear()

    // The window rescopes to another profile: the pinned row is no longer
    // loaded, so only the recorded owner can say where the flag lives.
    $activeGatewayProfile.set('other')

    try {
      $sessions.set([row('unrelated', { profile: 'other' })])
      await flush()
      patch.mockClear()

      unpinSession('chat')
      await flush()

      expect(patch).toHaveBeenCalledWith('chat', false, 'work')
      expect(patch).not.toHaveBeenCalledWith('chat', false, 'other')
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('keeps an unpin in profile A unpinned in A after a refresh', async () => {
    $sessions.set([row('chat', { profile: 'work', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('chat')

    // The user unpins in "work"; the durable write is still in flight, so the
    // row keeps saying pinned.
    unpinSession('chat')
    await flush()

    // A refresh arrives with the stale flag. The chat must not come back.
    $sessions.set([row('chat', { profile: 'work', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('chat')
    expect(pinnedSection([row('chat', { profile: 'work', pinned: true })])).toEqual([])
  })

  it('does not resurrect an unpinned chat in the profile that unpinned it', async () => {
    $sessions.set([row('chat', { profile: 'work', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('chat')

    unpinSession('chat')
    await flush()
    patch.mockClear()

    // Another profile's page arrives — the same id, a different conversation.
    $sessions.set([row('chat', { profile: 'other', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('chat')
    expect(patch).not.toHaveBeenCalledWith('chat', true, 'other')
  })

  it('adopts a pin the server reports for the profile that owns it', async () => {
    $sessions.set([row('chat', { profile: 'work', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('chat')
    expect(pinnedSection([row('chat', { profile: 'work', pinned: true })]).map(session => session.id)).toEqual([
      'chat'
    ])
  })
})
