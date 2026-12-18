// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

const getSessionMock = vi.fn<(id: string, profile?: null | string) => Promise<SessionInfo>>()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesModule>()

  return {
    ...actual,
    getSession: (id: string, profile?: null | string) => getSessionMock(id, profile)
  }
})

import { clearSessionDraft, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $pinnedSessionIds } from '@/store/layout'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'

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
  $profiles.set([profile('default'), profile('work')])
  $activeGatewayProfile.set('default')
  getSessionMock.mockReset()
  resetDeadSessionPrune()
})

afterEach(() => {
  clearSessionDraft('dead-draft-session')
  clearSessionDraft('__new__')
  clearSessionDraft('__new__:fresh-chat-1')
  $sessions.set([])
  $pinnedSessionIds.set([])
  $queuedPromptsBySession.set({})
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

  it('keeps an active-profile pin when the unscoped probe hits a different serving profile', async () => {
    $sessions.set([row('unrelated')])
    $activeGatewayProfile.set('work')
    $pinnedSessionIds.set(['active-pin'])
    // The desktop main backend serves the default profile, so the unscoped
    // lookup 404s for a session that lives on the sidebar's active profile
    // (#132868) — the active-profile probe must keep the pin.
    getSessionMock.mockImplementation(async (id, profileName) => {
      if (profileName === 'work') {
        return row(id, { profile: 'work' })
      }

      throw notFound()
    })

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual(['active-pin'])
    expect(getSessionMock).toHaveBeenCalledWith('active-pin', 'work')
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
        return row(id, { profile: profileName ?? 'default' })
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

  it('skips a pin whose durable root only appears in a loaded row\'s lineage list', async () => {
    // Pin ids are durable lineage roots; for deep compression chains the row's
    // _lineage_root_id is a display root that differs from the pin id, and only
    // _lineage_ids carries both (#132868).
    $sessions.set([
      row('tip', { _lineage_root_id: 'display-root', _lineage_ids: ['pin-root', 'display-root', 'tip'] })
    ])
    $pinnedSessionIds.set(['pin-root'])
    getSessionMock.mockRejectedValue(notFound())

    await __runDeadSessionPrunePass()

    expect(getSessionMock).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).toEqual(['pin-root'])
  })

  it('keeps a pin whose lineage row lands while the probe is in flight', async () => {
    $sessions.set([row('unrelated')])
    $pinnedSessionIds.set(['pin-root'])
    let firstProbe = true
    let rejectProbe!: (reason: Error) => void
    getSessionMock.mockImplementation(() => {
      if (!firstProbe) {
        return Promise.reject(notFound())
      }

      firstProbe = false

      return new Promise((_, reject) => {
        rejectProbe = reject
      })
    })

    const pass = __runDeadSessionPrunePass()

    // The sidebar row covering the durable pin root lands mid-probe (a slow
    // first page) — the 404 verdict must not drop the pin (#132868).
    $sessions.set([
      row('tip', { _lineage_root_id: 'display-root', _lineage_ids: ['pin-root', 'display-root', 'tip'] })
    ])
    rejectProbe(notFound())
    await pass

    expect($pinnedSessionIds.get()).toEqual(['pin-root'])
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
  it('sweeps once after the first list payload', async () => {
    vi.useFakeTimers()
    const unsubscribe = watchDeadSessionPrune()

    try {
      $pinnedSessionIds.set(['timed-pin'])
      getSessionMock.mockRejectedValue(notFound())

      $sessions.set([row('boot-row')])

      vi.advanceTimersByTime(2_000)
      await vi.runOnlyPendingTimersAsync()

      expect($pinnedSessionIds.get()).toEqual([])
    } finally {
      unsubscribe()
      vi.useRealTimers()
    }
  })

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
