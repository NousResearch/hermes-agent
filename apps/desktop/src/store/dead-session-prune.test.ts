// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

type ProbeScope = null | string | { connectionId?: null | string; profile?: null | string }

const getSessionMock = vi.fn<(id: string, profile?: ProbeScope) => Promise<SessionInfo>>()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesModule>()

  return {
    ...actual,
    getSession: (id: string, profile?: ProbeScope) => getSessionMock(id, profile)
  }
})

import { clearSessionDraft, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $pinnedSessionIds } from '@/store/layout'
import { journaledPendingSessions, readPendingSubmissions, trackPendingSubmission } from '@/store/pending-submissions'
import { readPinIntents, updatePinIntent } from '@/store/pinned-sessions'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $sessions, forgetSessionOwnerHintsForConnection, setSessionOwnerHint } from '@/store/session'
import { $unreadFinishedMarkers } from '@/store/session-unread'

import { __runDeadSessionPrunePass, resetDeadSessionPrune, watchDeadSessionPrune } from './dead-session-prune'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const profile = (name: string): ProfileInfo =>
  ({
    has_env: false,
    is_default: name === 'default',
    model: null,
    name,
    path: name,
    provider: null,
    skill_count: 0
  }) as ProfileInfo

const notFound = () => new Error('404: {"detail":"Session not found"}')

beforeAll(() => {
  ;(globalThis as { window?: unknown }).window ??= {}
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
})

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $pinnedSessionIds.set([])
  $queuedPromptsBySession.set({})
  $unreadFinishedMarkers.set({})
  $profiles.set([profile('default'), profile('work')])
  $activeGatewayProfile.set('default')
  getSessionMock.mockReset()
  resetDeadSessionPrune()
})

afterEach(() => {
  forgetSessionOwnerHintsForConnection('local')
  forgetSessionOwnerHintsForConnection('remote-a')
  clearSessionDraft('dead-draft-session')
  clearSessionDraft('__new__')
  clearSessionDraft('__new__:fresh-chat-1')
  $sessions.set([])
  $pinnedSessionIds.set([])
  $queuedPromptsBySession.set({})
  $unreadFinishedMarkers.set({})
})

describe('__runDeadSessionPrunePass', () => {
  it('unpins a pin whose session 404s on every profile', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['dead-pin'])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
    // Active-scope probe first, then each other profile.
    expect(getSessionMock).toHaveBeenCalledWith('dead-pin', undefined)
    expect(getSessionMock).toHaveBeenCalledWith('dead-pin', 'work')
  })

it('drops unread markers for a dead session from every bucket and keeps live ones', async () => {
    $sessions.set([row('unrelated')])
    $unreadFinishedMarkers.set({ default: ['dead-unread', 'hidden-live'], work: ['dead-unread'] })
    // `hidden-live` 404s on the active profile and exists only on `work`: a miss
    // in one profile must not erase a marker for a session alive in another.
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (id === 'hidden-live' && profileName === 'work') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect(getSessionMock).toHaveBeenCalledWith('hidden-live', undefined)
    expect(getSessionMock).toHaveBeenCalledWith('hidden-live', 'work')
    expect($unreadFinishedMarkers.get()).toEqual({ default: ['hidden-live'] })
  })

  it('keeps an unread marker on an inconclusive probe, then drops it once the session is gone', async () => {
    $sessions.set([row('unrelated')])
    $unreadFinishedMarkers.set({ work: ['flaky-unread'] })
    getSessionMock.mockRejectedValue(new Error('gateway restarting'))

    await __runDeadSessionPrunePass()

    expect($unreadFinishedMarkers.get()).toEqual({ work: ['flaky-unread'] })

    getSessionMock.mockRejectedValue(notFound())
    await __runDeadSessionPrunePass()

    expect($unreadFinishedMarkers.get()).toEqual({})
  })

  it('never probes an unread marker that a loaded row covers', async () => {
    $sessions.set([row('loaded-unread')])
    $unreadFinishedMarkers.set({ default: ['loaded-unread'] })
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect(getSessionMock).not.toHaveBeenCalled()
    expect($unreadFinishedMarkers.get()).toEqual({ default: ['loaded-unread'] })
  })

  it('clears an unpin waiting for its owner only once the chat 404s on every profile', async () => {
    // #155582: an unpin whose owning profile never loaded waits for its row instead of being sent to
    // the ambient profile. A chat deleted meanwhile never gets one; only the all-profile proof settles it.
    const waiting = { connectionId: null, pinned: false, profile: null, rev: 1 }
    updatePinIntent('gone-unpin', waiting)
    updatePinIntent('elsewhere-unpin', { ...waiting, rev: 2 })
    updatePinIntent('known-owner-unpin', { ...waiting, profile: 'work', rev: 3 })
    $sessions.set([row('unrelated')])
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (id === 'elsewhere-unpin' && profileName === 'work') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect(Object.keys(readPinIntents()).sort()).toEqual(['elsewhere-unpin', 'known-owner-unpin'])
    // The known owner's unpin is its own write's to settle: the prune never probes it.
    expect(getSessionMock.mock.calls.some(([id]) => id === 'known-owner-unpin')).toBe(false)
    updatePinIntent('elsewhere-unpin', null)
    updatePinIntent('known-owner-unpin', null)
  })

  it('prunes on a structured not_found refusal and defers on any other 4001 reason', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['refused-pin'])
    getSessionMock.mockRejectedValue(
      new JsonRpcGatewayError('session not found', { code: 4001, data: { reason: 'permission_denied' } })
    )

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['refused-pin'])

    getSessionMock.mockRejectedValue(new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } }))
    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('prunes a purged session whose local receipt is missing, and never a storage_unavailable probe', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['purged-pin', 'outage-pin'])
    getSessionMock.mockImplementation(async id => {
      if (id === 'purged-pin') {
        throw new JsonRpcGatewayError('receipt_missing', { code: 4001, data: { reason: 'receipt_missing' } })
      }

      throw new JsonRpcGatewayError('storage_unavailable', { code: 5001, data: { reason: 'storage_unavailable' } })
    })

    await __runDeadSessionPrunePass()

    // The missing receipt is terminal, so the stale reference goes; the outage is transient, so it waits.
    expect($pinnedSessionIds.get()).toEqual(['outage-pin'])
  })

  it('keeps a pin whose session lives on another profile, and caches it as alive', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['other-pin'])
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (profileName === 'work') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['other-pin'])

    // Alive verdict is cached — a second pass must not re-probe.
    getSessionMock.mockClear()
    await __runDeadSessionPrunePass()
    expect(getSessionMock).not.toHaveBeenCalled()
  })

  it('keeps what the active profile owns when the gateway launched on another profile', async () => {
    $activeGatewayProfile.set('work')
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['work-chat'])
    stashSessionDraft('work-chat', 'half a thought', [])
    // An unscoped lookup reads the launch profile, not the active one.
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (profileName === 'work') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['work-chat'])
    expect(takeSessionDraft('work-chat').text).toBe('half a thought')
    clearSessionDraft('work-chat')
  })

  it('defers on non-404 probe failures instead of dropping, and retries later', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['flaky-pin'])
    getSessionMock.mockRejectedValue(new Error('gateway restarting'))

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['flaky-pin'])

    // Not cached — the next pass probes again, and a definitive 404 prunes.
    getSessionMock.mockRejectedValue(notFound())
    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('discards drafts for dead sessions but never legacy or scoped new-chat drafts (HADESK-214)', async () => {
    $sessions.set([row('unrelated')])
    stashSessionDraft('dead-draft-session', 'stale text', [])
    stashSessionDraft('__new__', 'brand new', [])
    stashSessionDraft('__new__:fresh-chat-1', 'typed into new chat', [])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect(takeSessionDraft('dead-draft-session').text).toBe('')
    expect(takeSessionDraft('__new__').text).toBe('brand new')
    expect(takeSessionDraft('__new__:fresh-chat-1').text).toBe('typed into new chat')
    expect(getSessionMock).not.toHaveBeenCalledWith('__new__:fresh-chat-1', expect.anything())
  })

  it('drops queued prompts for dead sessions and keeps live ones', async () => {
    $sessions.set([row('unrelated')])
    enqueueQueuedPrompt('dead-queue-session', { text: 'go', attachments: [] })
    enqueueQueuedPrompt('live-queue-session', { text: 'stay', attachments: [] })
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (id === 'live-queue-session') {
        return row(id, { profile: typeof profileName === 'string' ? profileName : 'default' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect(getQueuedPrompts('dead-queue-session')).toEqual([])
    expect(getQueuedPrompts('live-queue-session')).toHaveLength(1)
  })

  it("never prunes a new chat's queue: its first message waits there while the profile's backend restarts", async () => {
    // A new chat's queue is keyed by its fresh draft scope, not by a session id: probed by id, every backend
    // that answers says "session not found". A first message held for a restart (use-composer-submit) waits
    // under that key until the backend is back and the message has been sent.
    $sessions.set([row('unrelated')])
    enqueueQueuedPrompt('__new__:7759f487', { text: 'a first message', attachments: [] })
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect(getQueuedPrompts('__new__:7759f487').map(entry => entry.text)).toEqual(['a first message'])
    expect(getSessionMock).not.toHaveBeenCalledWith('__new__:7759f487', undefined)
  })

  it('forgets the pending submissions of a dead session and keeps live ones', async () => {
    // #155582: a send journaled for a chat deleted elsewhere stayed unsettled for good, so every gateway
    // open re-read that chat from its owner, across restarts.
    $sessions.set([row('unrelated')])
    setSessionOwnerHint('dead-sent-session', { connectionId: 'local', profile: 'default' })
    setSessionOwnerHint('live-sent-session', { connectionId: 'local', profile: 'default' })
    trackPendingSubmission('dead-sent-session', { id: 'sub-dead', status: 'queued', text: 'go' })
    trackPendingSubmission('live-sent-session', { id: 'sub-live', status: 'queued', text: 'stay' })
    getSessionMock.mockImplementation(async id => {
      if (id === 'live-sent-session') {
        return row(id, { profile: 'default' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect(journaledPendingSessions()).toEqual(['live-sent-session'])
    expect(readPendingSubmissions('dead-sent-session')).toEqual({})
    // The erasing 404 came from the record's own owner route, not only the active gateway.
    expect(getSessionMock).toHaveBeenCalledWith('dead-sent-session', { connectionId: 'local', profile: 'default' })
  })

  it('keeps a pending send whose owner is another connection or unknown when the active gateway 404s', async () => {
    // Pending-send records are shared by every window and connection. A 404 from this window's active
    // gateway says nothing about a chat another gateway owns, and without an owner route here nothing can
    // prove the chat gone: either record must survive.
    $sessions.set([row('unrelated')])
    setSessionOwnerHint('remote-sent-session', { connectionId: 'remote-a', profile: 'work' })
    trackPendingSubmission('remote-sent-session', { id: 'sub-remote', status: 'queued', text: 'remote' })
    trackPendingSubmission('ownerless-sent-session', { id: 'sub-ownerless', status: 'queued', text: 'orphan' })
    getSessionMock.mockImplementation(async (id, scope) => {
      if (id === 'remote-sent-session' && typeof scope === 'object' && scope?.connectionId === 'remote-a') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect(journaledPendingSessions().sort()).toEqual(['ownerless-sent-session', 'remote-sent-session'])
    expect(readPendingSubmissions('remote-sent-session')['sub-remote']?.text).toBe('remote')
    expect(readPendingSubmissions('ownerless-sent-session')['sub-ownerless']?.text).toBe('orphan')
    expect(getSessionMock).toHaveBeenCalledWith('remote-sent-session', { connectionId: 'remote-a', profile: 'work' })
  })

  it('skips ids already covered by loaded sidebar rows', async () => {
    $sessions.set([row('covered', { _lineage_root_id: 'root-covered' })])
    $pinnedSessionIds.set(['covered', 'root-covered', 'rowless-pin'])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect(getSessionMock).not.toHaveBeenCalledWith('covered', expect.anything())
    expect(getSessionMock).not.toHaveBeenCalledWith('root-covered', expect.anything())
    expect(getSessionMock).toHaveBeenCalledWith('rowless-pin', undefined)
    // Covered pins are alive (their rows exist) — only the rowless pin dies.
    expect($pinnedSessionIds.get()).toEqual(['covered', 'root-covered'])
  })

  it.each([undefined, 'work'])('defers when the profile list empties during the %s lookup', async during => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['kept-pin'])
    // A connection change without a cached list clears it and does not reset the sweep.
    getSessionMock.mockImplementation(async (_id, profileName) => {
      if (profileName === during) {
        $profiles.set([])
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['kept-pin'])
  })

  it('defers when the profile list is not loaded yet', async () => {
    $sessions.set([row('unrelated')])
    $profiles.set([])
    $pinnedSessionIds.set(['mystery-pin'])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    // Can't rule out another profile we don't know about — keep the pin.
    expect($pinnedSessionIds.get()).toEqual(['mystery-pin'])
  })

  it('prunes on a genuinely empty backend (all sessions purged)', async () => {
    // An empty list is a real answer here — the wipe path is handled by the
    // gateway-switch reset cancelling the wipe-scheduled sweep, not by the
    // sweep refusing to run. A backend with zero sessions has no rows to
    // cover stored ids, so probes decide.
    $sessions.set([])
    $pinnedSessionIds.set(['orphan-pin'])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(getSessionMock).toHaveBeenCalledWith('orphan-pin', undefined)
  })

  it('re-probes an alive id once its verdict TTL expires', async () => {
    vi.useFakeTimers()

    try {
      $sessions.set([row('unrelated')])
      $pinnedSessionIds.set(['ttl-pin'])
      getSessionMock.mockImplementation(async (id, profileName) => {
        if (profileName === 'work') {
          return row(id, { profile: 'work' })
        }

        throw notFound()
      })

      // Alive on another profile — cached, not pruned, not re-probed.
      await __runDeadSessionPrunePass()
      expect($pinnedSessionIds.get()).toEqual(['ttl-pin'])
      getSessionMock.mockClear()
      await __runDeadSessionPrunePass()
      expect(getSessionMock).not.toHaveBeenCalled()

      // Session deleted mid-session; after the TTL the next pass re-probes
      // and a definitive all-profile 404 prunes.
      vi.setSystemTime(Date.now() + 10 * 60_000 + 1_000)
      getSessionMock.mockRejectedValue(notFound())
      await __runDeadSessionPrunePass()

      expect($pinnedSessionIds.get()).toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })

  it('discards in-flight verdicts when a gateway reset happens mid-sweep', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['race-pin'])
    let resolveProbe!: (value: SessionInfo) => void
    getSessionMock.mockImplementation(
      () =>
        new Promise(resolve => {
          resolveProbe = resolve
        })
    )

    const pass = __runDeadSessionPrunePass()
    // Gateway switch while the probe is in flight.
    resetDeadSessionPrune()
    resolveProbe(row('race-pin', { profile: 'default' }))
    await pass

    // The pre-reset verdict must not be applied: the pin survives, and the
    // discarded 'alive' verdict must not poison the cache (next pass re-probes).
    expect($pinnedSessionIds.get()).toEqual(['race-pin'])
    getSessionMock.mockClear()
    getSessionMock.mockRejectedValue(notFound())
    $sessions.set([row('unrelated')])

    await __runDeadSessionPrunePass()

    expect(getSessionMock).toHaveBeenCalledWith('race-pin', undefined)
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('resetDeadSessionPrune drops the alive cache so a switched gateway is re-probed', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['switched-pin'])
    getSessionMock.mockImplementation(async id => row(id, { profile: 'default' }))

    await __runDeadSessionPrunePass()
    expect($pinnedSessionIds.get()).toEqual(['switched-pin'])

    // The gateway switched; the new backend no longer has the session. Without
    // the reset the alive verdict would keep the dead pin forever.
    resetDeadSessionPrune()
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
  })
})

describe('watchDeadSessionPrune', () => {
  it('clamps the debounce so list churn cannot starve the sweep', async () => {
    vi.useFakeTimers()
    const unsubscribe = watchDeadSessionPrune()

    try {
      $pinnedSessionIds.set(['churn-pin'])
      getSessionMock.mockRejectedValue(notFound())

      // First payload schedules the pass at +2s; a change 1s later would
      // naively re-schedule to +6s. The clamp keeps the earlier deadline —
      // and must not stack a second timer for it.
      $sessions.set([row('a')])
      vi.advanceTimersByTime(1_000)
      $sessions.set([row('a'), row('b')])
      expect(vi.getTimerCount()).toBe(1)

      vi.advanceTimersByTime(1_000)
      await vi.runOnlyPendingTimersAsync()

      expect($pinnedSessionIds.get()).toEqual([])
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      unsubscribe()
      vi.useRealTimers()
    }
  })

  it('re-opens a fresh debounce window after a sweep fires', async () => {
    vi.useFakeTimers()
    const unsubscribe = watchDeadSessionPrune()

    try {
      // First sweep fires at +2s and prunes the boot dead pin.
      $pinnedSessionIds.set(['first-pin'])
      getSessionMock.mockRejectedValue(notFound())
      $sessions.set([row('a')])
      vi.advanceTimersByTime(2_000)
      await vi.runOnlyPendingTimersAsync()
      expect($pinnedSessionIds.get()).toEqual([])

      // A change right after the sweep must NOT fire an immediate pass — the
      // next pass waits out a fresh RERUN_DELAY window.
      $pinnedSessionIds.set(['second-pin'])
      $sessions.set([row('a'), row('c')])

      vi.advanceTimersByTime(1_000)
      expect($pinnedSessionIds.get()).toEqual(['second-pin'])

      vi.advanceTimersByTime(4_000)
      await vi.runOnlyPendingTimersAsync()
      expect($pinnedSessionIds.get()).toEqual([])
    } finally {
      unsubscribe()
      vi.useRealTimers()
    }
  })
})
