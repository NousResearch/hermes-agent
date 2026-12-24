/**
 * Bot Mode sessions are ALWAYS hidden from the global Sessions sidebar.
 *
 * Canonical Bot Chats and group-chat member sessions alike ride the core
 * generic `hidden` session flag. There is no user pref: `session.create`
 * passes `hidden: true` unconditionally (pinned in
 * canonical-chat-creation.test.ts), and this reconciliation sweep pushes rows
 * born visible under the old pref — or minted outside the plugin entirely —
 * back to hidden on load and on every reconnect.
 *
 * The sweep has two halves and runs BOTH, id-based first:
 *   1. by id — every group room's member sessions, which the plugin recorded;
 *   2. by title — each roster bot's own profile listing, which is the only
 *      thing that reaches CLI-born "Agent Inbox" / extra "Bot Chat" rows AND
 *      the only thing that hides a canonical Bot Chat. Canonical chats are
 *      identified by NAME; no stored id pointer is consulted anywhere here.
 *
 * Ported from tests/hide-bot-chats.test.mjs, which sliced the sweep out of
 * the old plugin.js bundle and ran it under `vm`. The functions are module-
 * private, so this drives them through the scheduler the plugin actually
 * starts.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { GroupMember, ProfileRoute, RosterRow } from './types'

interface SweepRow {
  id: string
  started_at?: number
  title?: string
}

const { groupChats, hostMock, lastRoster, requestForBotMock } = vi.hoisted(() => ({
  groupChats: { value: {} as Record<string, unknown> },
  hostMock: {
    listPersistedSessions: vi.fn(),
    request: vi.fn(),
    setPersistedSessionHidden: vi.fn(),
    state: {
      gateway: { listen: vi.fn(() => () => undefined) },
      profile: { get: () => 'default' }
    }
  },
  lastRoster: { value: [] as RosterRow[] },
  requestForBotMock: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', () => ({ host: hostMock }))

vi.mock('./canonical-chat', () => ({ PROFILE_SESSION_LIST_LIMIT: 200 }))

vi.mock('./data', () => ({ $lastRoster: { get: () => lastRoster.value } }))

vi.mock('./group-chat', () => ({
  $groupChats: { get: () => groupChats.value },
  updateGroupChat: (group: string, mutate: (room: any) => unknown) => {
    groupChats.value = {
      ...groupChats.value,
      [group]: mutate(groupChats.value[group] || {})
    }
  }
}))

vi.mock('./group-membership', () => ({
  groupMemberKey: (member: GroupMember) =>
    member?.route?.connectionId ? `${member.route.connectionId}::${member.name}` : member?.name,
  groupSessionMemberKey: (key: string) =>
    key.startsWith('thread:') ? key.slice(key.indexOf('::', 'thread:'.length) + 2) : key
}))

vi.mock('./routing', () => ({
  backendTargetProfile: (route: null | ProfileRoute, fallback: string) => route?.targetProfile || fallback,
  botConnectionRoute: (bot: RosterRow) =>
    bot?.route ||
    (bot?.remoteSource
      ? { connectionId: bot.connectionId, mode: 'remote', profile: bot.name, targetProfile: bot.name }
      : null),
  requestForBot: requestForBotMock
}))

/** Every (route, options) pair the sweep pushed through the REST setter. */
function hiddenCalls() {
  return hostMock.setPersistedSessionHidden.mock.calls as Array<
    [null | ProfileRoute, { hidden: boolean; profile: string; sessionId: string }]
  >
}

const disposers: Array<() => void> = []

/** Start the scheduler the plugin starts and let its first pass settle.
 *  Pass `includeTitleSweep: true` (default) to also advance past the 60 s quiet
 *  window so the one-time legacy title sweep runs. */
async function runSweep(includeTitleSweep = true) {
  const { startHideSweepScheduler, TITLE_SWEEP_QUIET_MS } = await import('./session-sweep')

  startHideSweepScheduler({ onDispose: fn => disposers.push(fn) })
  await vi.advanceTimersByTimeAsync(0)

  if (includeTitleSweep) {
    // Advance clock to fire the 60 s quiet sweep while restoring Date back to 1_000_000
    // so the age fixtures below (written against 1000 s) stay exact.
    await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
  }

  await Promise.resolve()
}

beforeEach(() => {
  vi.resetModules()
  vi.clearAllMocks()
  disposers.length = 0
  // Subtract TITLE_SWEEP_QUIET_MS so after advancing 60 s for the quiet title sweep,
  // `Date.now() / 1000` equals 1000 s (what the age fixtures below are written against).
  vi.useFakeTimers()
  vi.setSystemTime(1_000_000 - 60_000)
  groupChats.value = {}
  lastRoster.value = []
  hostMock.listPersistedSessions.mockResolvedValue({ sessions: [] })
  hostMock.setPersistedSessionHidden.mockResolvedValue(undefined)
  hostMock.request.mockResolvedValue({})
  requestForBotMock.mockResolvedValue({})
})

afterEach(() => {
  while (disposers.length) {
    disposers.pop()?.()
  }

  vi.useRealTimers()
})

describe('the id half: group room member sessions', () => {
  it('hides every room member session exactly once', async () => {
    groupChats.value = {
      Core: { sessions: { alpha: 'room-core-a', beta: 'room-core-b' } },
      // Duplicate id under the same key — must dedupe.
      Quiet: { sessions: { alpha: 'room-core-a' } },
      // Pre-sessions room shape.
      Legacy: {}
    }
    lastRoster.value = [{ name: 'alpha' } as RosterRow]

    await runSweep()

    expect(
      hiddenCalls()
        .map(([, options]) => options.sessionId)
        .sort()
    ).toEqual(['room-core-a', 'room-core-b'])
    expect(hiddenCalls().every(([, options]) => options.hidden)).toBe(true)
  })

  it('routes a remote member session through its immutable persisted owner', async () => {
    const owner = {
      name: 'worker',
      route: { connectionId: 'source-a', mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
      sourceScoped: true
    }

    groupChats.value = {
      Core: { members: [owner], sessions: { 'source-a::worker': 'remote-room-1' } }
    }
    requestForBotMock.mockRejectedValue(new Error('gateway RPC must not be used'))

    await runSweep()

    expect(hiddenCalls()).toHaveLength(1)

    const [route, options] = hiddenCalls()[0]

    expect(route).toMatchObject({ connectionId: 'source-a', targetProfile: 'backend-worker' })
    expect(options.sessionId).toBe('remote-room-1')
  })

  it('keeps two remote owners of the same session id on their own routes', async () => {
    const owner = (connectionId: string) => ({
      name: 'worker',
      route: { connectionId, mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
      sourceScoped: true
    })

    groupChats.value = {
      A: { sessionOwners: { 'source-a::worker': owner('source-a') }, sessions: { 'source-a::worker': 'same-id' } },
      B: { sessionOwners: { 'source-b::worker': owner('source-b') }, sessions: { 'source-b::worker': 'same-id' } }
    }
    requestForBotMock.mockRejectedValue(new Error('gateway RPC must not be used'))

    await runSweep()

    expect(
      hiddenCalls()
        .map(([route]) => route?.connectionId)
        .sort()
    ).toEqual(['source-a', 'source-b'])
    expect(hiddenCalls().every(([, options]) => options.sessionId === 'same-id')).toBe(true)
  })

  it('prunes a missing persisted room session so later startups do not resend it', async () => {
    groupChats.value = {
      Core: {
        sessionOwners: { alpha: { name: 'alpha' } },
        sessions: { alpha: 'deleted-session' }
      }
    }
    lastRoster.value = [{ name: 'alpha' } as RosterRow]
    hostMock.setPersistedSessionHidden.mockRejectedValue(new Error('404: {"detail":"Session not found"}'))

    await runSweep()

    expect(hiddenCalls().map(([, options]) => options.sessionId)).toEqual(['deleted-session'])
    expect((groupChats.value.Core as { sessions: Record<string, string> }).sessions).toEqual({})
    expect((groupChats.value.Core as { sessionOwners: Record<string, unknown> }).sessionOwners).toEqual({})

    await runSweep()

    expect(hiddenCalls().map(([, options]) => options.sessionId)).toEqual(['deleted-session'])
  })

  it('fails closed on a source-qualified session whose persisted owner is malformed', async () => {
    // A source-qualified key without its immutable owner must never fall
    // through to ambient routing — that hides whichever session happens to
    // carry that id on the active connection.
    groupChats.value = {
      LegacyRemote: {
        sessionOwners: { 'source-a::worker': { name: 'worker' } },
        sessions: { 'source-a::worker': 'same-id' }
      }
    }
    lastRoster.value = [{ name: 'worker' } as RosterRow]

    await runSweep()

    expect(hiddenCalls()).toHaveLength(0)
    expect(requestForBotMock).not.toHaveBeenCalled()
  })
})

describe('the title half: each roster bot’s own profile listing', () => {
  const rowsByProfile: Record<string, SweepRow[]> = {
    alpha: [
      { id: 'a-1', started_at: 1, title: 'Bot Chat' },
      { id: 'a-2', started_at: 1, title: 'Agent Inbox' },
      { id: 'a-3', started_at: 1, title: 'Group: Core' },
      { id: 'a-4', started_at: 1, title: 'My real conversation' },
      // Not an exact title — kept.
      { id: 'a-5', started_at: 1, title: 'Bot Chat notes' },
      // Live draft inside the grace period — kept.
      { id: 'a-6', started_at: 701, title: 'Bot Chat' },
      // Missing age metadata — kept, fail closed.
      { id: 'a-7', title: 'Agent Inbox' },
      // Grace boundary reached — hidden.
      { id: 'a-8', started_at: 700, title: 'Bot Chat' }
    ],
    remy: [{ id: 'r-1', started_at: 1, title: 'Agent Inbox' }]
  }

  beforeEach(() => {
    lastRoster.value = [{ name: 'alpha' }, { connectionId: 'mini', name: 'remy', remoteSource: true }] as RosterRow[]
    hostMock.listPersistedSessions.mockImplementation(async (_route: unknown, options: { profile: string }) => ({
      sessions: rowsByProfile[options.profile] || []
    }))
  })

  it('hides Bot-Mode plumbing titles per roster bot, and only those', async () => {
    await runSweep()

    const lists = hostMock.listPersistedSessions.mock.calls as Array<
      [null | ProfileRoute, { include_hidden?: boolean; profile: string }]
    >

    expect(lists.map(([, options]) => options.profile).sort()).toEqual(['alpha', 'remy'])
    // Visible-rows-only listing keeps the sweep idempotent.
    expect(lists.every(([, options]) => !options.include_hidden)).toBe(true)

    // Exact plumbing titles only — user-titled and brand-new rows stay visible.
    expect(
      hiddenCalls()
        .map(([, options]) => options.sessionId)
        .sort()
    ).toEqual(['a-1', 'a-2', 'a-3', 'a-8', 'r-1'])
    expect(hiddenCalls().every(([, options]) => options.hidden)).toBe(true)
    // Remote-source rows keep their immutable source owner on the REST route.
    expect(hiddenCalls().find(([, options]) => options.sessionId === 'r-1')?.[0]?.connectionId).toBe('mini')
  })

  it('runs beside the id half, and a throwing title sweep never breaks it', async () => {
    // The load/reconnect entrypoint runs BOTH halves; the title sweep is
    // best-effort, so an unreachable source must not cost the known ids.
    groupChats.value = { Core: { sessions: { alpha: 'room-core-a' } } }
    hostMock.listPersistedSessions.mockRejectedValue(new Error('gateway not ready'))

    await runSweep()

    expect(hiddenCalls().map(([, options]) => options.sessionId)).toEqual(['room-core-a'])
    expect(hiddenCalls()[0]?.[0]).toMatchObject({ connectionId: 'local', mode: 'local', profile: 'alpha' })
  })

  it('keeps a remote connectionId even when sourceScoped/remoteSource flags are absent and skips unreachable or ownerless remote rows', async () => {
    lastRoster.value = [
      { connectionId: 'remote-b', name: 'agent-a' },
      { connectionId: '', name: 'ghost-remote', remoteSource: true },
      { connectionId: 'remote-c', name: 'offline-agent', remoteSource: true, sourceReachable: false },
      { connectionId: 'ssh-box', name: 'cold-ssh', remoteSource: true, sourceError: 'connect-on-demand' },
      { connectionId: 'removed-box', name: 'missing-agent', remoteSource: true, sourceMissing: true }
    ]

    hostMock.listPersistedSessions.mockResolvedValue({ sessions: [] })

    await runSweep()

    const lists = hostMock.listPersistedSessions.mock.calls as Array<
      [null | ProfileRoute, { profile: string }]
    >

    expect(lists).toHaveLength(1)
    expect(lists[0]?.[0]?.connectionId).toBe('remote-b')
    expect(lists[0]?.[1]?.profile).toBe('agent-a')
  })

  it('pins the owning connectionId from profiles.list fallback even if the window switches to local before listing sessions', async () => {
    let activeConn = 'remote-b'
    ;(hostMock.state as { connectionId?: { get: () => string } }).connectionId = { get: () => activeConn }
    lastRoster.value = []

    requestForBotMock.mockImplementationOnce(async () => {
      // Simulate the window switching back to local while profiles.list was in flight.
      activeConn = 'local'

      return { profiles: [{ name: 'agent-a' }, { name: 'agent-b' }] }
    })

    hostMock.listPersistedSessions.mockResolvedValue({ sessions: [] })

    try {
      await runSweep()

      const lists = hostMock.listPersistedSessions.mock.calls as Array<
        [null | ProfileRoute, { profile: string }]
      >

      expect(lists.map(([route, options]) => `${route?.connectionId ?? 'ambient'}:${options.profile}`).sort()).toEqual([
        'remote-b:agent-a',
        'remote-b:agent-b'
      ])
    } finally {
      delete (hostMock.state as { connectionId?: { get: () => string } }).connectionId
    }
  })

  it('defers the title sweep until 60 s quiet, runs profiles sequentially, remembers each (connection, profile), and skips during replies or switches', async () => {
    const { startHideSweepScheduler, TITLE_SWEEP_QUIET_MS } = await import('./session-sweep')
    const store = new Map<string, unknown>()
    const storage = { get: <T,>(k: string, fallback: T) => (store.has(k) ? (store.get(k) as T) : fallback), set: (k: string, v: unknown) => store.set(k, v) }
    const makeAtom = <T,>(initial: T) => {
      let value = initial
      const listeners = new Set<(next: T) => void>()

      return {
        get: () => value,
        listen: (fn: (next: T) => void) => {
          listeners.add(fn)

          return () => listeners.delete(fn)
        },
        set: (next: T) => {
          value = next
          for (const fn of listeners) {
            fn(value)
          }
        }
      }
    }
    const busy = makeAtom(false)
    const activeSessionId = makeAtom<null | string>('rt-1')
    const gateway = makeAtom('open')
    const extraState = hostMock.state as Record<string, unknown>
    extraState.busy = busy
    extraState.activeSessionId = activeSessionId
    extraState.gateway = gateway

    groupChats.value = { Core: { sessions: { alpha: 'room-known' } } }
    lastRoster.value = [{ name: 'alpha' }, { name: 'beta' }] as RosterRow[]

    let releaseAlpha!: () => void
    const alphaStarted = new Promise<void>(resolve => {
      hostMock.listPersistedSessions.mockImplementationOnce(async () => {
        resolve()
        await new Promise<void>(done => { releaseAlpha = done })

        return { sessions: [] }
      })
    })
    hostMock.listPersistedSessions.mockResolvedValue({ sessions: [] })

    try {
      startHideSweepScheduler({ onDispose: fn => disposers.push(fn), storage })
      await vi.advanceTimersByTimeAsync(0)
      // Known-id hides run immediately; title sweep has not started.
      expect(hiddenCalls().map(([, o]) => o.sessionId)).toEqual(['room-known'])
      expect(hostMock.listPersistedSessions).not.toHaveBeenCalled()

      // A chat switch at 30 s resets the 60 s quiet window.
      await vi.advanceTimersByTimeAsync(30_000)
      activeSessionId.set('rt-2')
      await vi.advanceTimersByTimeAsync(59_000)
      expect(hostMock.listPersistedSessions).not.toHaveBeenCalled()

      // Wait the final second -> only the first profile starts (sequential, not parallel).
      await vi.advanceTimersByTimeAsync(1_000)
      await alphaStarted
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(1)

      // Start a reply while alpha is in flight -> beta must wait until 60 s quiet after the reply ends.
      busy.set(true)
      releaseAlpha()
      await vi.advanceTimersByTimeAsync(0)
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(1)

      await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(1)

      busy.set(false)
      await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(2)

      // Activity on the same connection does not re-list already-swept profiles.
      hostMock.listPersistedSessions.mockClear()
      activeSessionId.set('rt-3')
      await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
      expect(hostMock.listPersistedSessions).not.toHaveBeenCalled()

      // Gateway reconnect clears scheduler-local swept keys so newly created Bot Chats are discovered.
      gateway.set('closed')
      gateway.set('open')
      await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(2)

      // Fresh scheduler start (plugin reload) starts with an empty swept set even with the same storage.
      hostMock.listPersistedSessions.mockClear()
      disposers.forEach(dispose => dispose())
      disposers.length = 0
      vi.resetModules()
      const fresh = await import('./session-sweep')
      fresh.startHideSweepScheduler({ onDispose: fn => disposers.push(fn), storage })
      await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
      expect(hostMock.listPersistedSessions).toHaveBeenCalledTimes(2)
    } finally {
      delete extraState.busy
      delete extraState.activeSessionId
      extraState.gateway = { listen: vi.fn(() => () => undefined) }
    }
  })
})
