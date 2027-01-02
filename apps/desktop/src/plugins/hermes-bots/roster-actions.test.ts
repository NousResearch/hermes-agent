/**
 * The unread/toast poll every roster refresh feeds.
 *
 * This poll is the ONLY unread signal a canonical Bot Chat can have: Bot Chats
 * are unconditionally hidden, so they never reach the session list the
 * backend's own watermark iterates, and a delivery from the CLI, cron, another
 * bot, or another machine never touches this window's live turn edge either.
 * Hence the local watermark per source-qualified bot.
 *
 * The toasts themselves are opt-in and default OFF — a busy roster (cron runs,
 * bot-to-bot chatter) turns them into a firehose, and the dot already carries
 * the signal. The unread MARK is recorded either way, and it goes through
 * core's store (`markSessionUnreadFinished`) rather than a plugin-local map,
 * so the roster row's `SessionStatusDot` and the badge can never drift apart.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const {
  ackMock,
  hiddenMock,
  hostMock,
  markUnreadMock,
  osNotifyMock,
  ownersMock,
  storageMock,
  takeAnnouncedTurnMock,
  viewMock
} = vi.hoisted(() => {
  let focused = ''
  let focusedOwner: { connectionId: string; profile: string } | null = null

  return {
    ackMock: vi.fn(),
    hiddenMock: vi.fn(),
    hostMock: {
      notify: vi.fn(),
      request: vi.fn(),
      setFocused: (id: string, owner: { connectionId: string; profile: string } | null = null) => {
        focused = id
        focusedOwner = owner
      },
      state: {
        busy: { get: () => false },
        connectionId: { get: () => 'local', listen: () => () => {} },
        focusedSessionOwner: { get: () => focusedOwner },
        focusedStoredSessionId: { get: () => focused },
        profile: { get: () => 'default' }
      }
    },
    markUnreadMock: vi.fn(),
    osNotifyMock: vi.fn(),
    ownersMock: vi.fn(),
    storageMock: { get: vi.fn(), set: vi.fn() },
    takeAnnouncedTurnMock: vi.fn(() => false),
    viewMock: vi.fn((_id: null | string) => true)
  }
})

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return {
    ackStoredSessionId: ackMock,
    atom,
    chatInView: viewMock,
    DEFAULT_SESSION_HYDRATION_TIMEOUT_MS: 1000,
    haptic: vi.fn(),
    host: hostMock,
    listenChatInView: () => () => {},
    markSessionUnreadFinished: markUnreadMock,
    noteUnseenBotReply: vi.fn(),
    queryClient: { invalidateQueries: vi.fn() },
    setBotChatUnreadOwners: ownersMock,
    setHiddenChatReadRows: hiddenMock,
    takeAnnouncedTurn: takeAnnouncedTurnMock,
    useQuery: vi.fn(),
    useValue: vi.fn(),
    waitForBotChatReply: vi.fn(async () => true)
  }
})

vi.mock('./shared', () => ({
  bumpBotOpenGeneration: vi.fn(),
  getBotOpenGeneration: vi.fn(),
  getPluginCtx: () => ({ os: { notify: osNotifyMock }, storage: storageMock }),
  ID: 'hermes-bots'
}))

// The open path drags the whole group-chat surface in; the poll under test
// touches none of it.
vi.mock('./canonical-chat', () => ({
  CANONICAL_CHAT_TITLE: 'Bot Chat',
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat: vi.fn(async () => undefined),
  prepareBotSource: vi.fn()
}))
vi.mock('./group-chat', async () => {
  const { atom } = await import('nanostores')

  return { $groupChats: atom({}), $groupChatWorkspace: atom<null | string>(null) }
})
vi.mock('./group-chat-view', () => ({ openGroupChat: vi.fn() }))
vi.mock('./group-membership', () => ({ liveGroupChatNames: () => [] }))
vi.mock('./group-panes', () => ({ closeGroupChatMainTab: vi.fn() }))

/** A bot whose canonical Bot Chat carries the activity — the only shape that
 *  can be marked unread, since the marker is keyed by canonical session id. */
const chatting = (name: string, lastActive: number, preview = 'hello'): RosterRow =>
  ({ canonical_session: { id: `${name}-chat`, last_active: lastActive, preview }, name }) as RosterRow

async function loadActions() {
  vi.resetModules()

  const [actions, botState, data] = await Promise.all([
    import('./roster-actions'),
    import('./bot-state'),
    import('./data')
  ])

  return { ...actions, ...botState, $botMeta: data.$botMeta }
}

beforeEach(() => {
  vi.clearAllMocks()
  viewMock.mockReturnValue(true)
  hostMock.setFocused('')
})

describe('backend read state shared across devices', () => {
  const hub = (canonical: Record<string, unknown>) =>
    ({ canonical_session: { id: 'hub-chat', ...canonical }, name: 'hub' }) as RosterRow

  it('retires the local dot when the gateway says another device read the chat', async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')
    const stop = bindRosterReads()
    $lastRoster.set([hub({ last_active: 100, last_read_at: 120, message_count: 2, unread: false })])

    expect(ackMock).toHaveBeenCalledWith('hub-chat', 'hub')
    expect(markUnreadMock).not.toHaveBeenCalled()
    stop()
  })

  it('marks a background reply unread on the first snapshot without replaying a notification', async () => {
    const { $activityToasts, bindRosterReads, trackInboundActivity } = await loadActions()
    const { $lastRoster } = await import('./data')

    $activityToasts.set(true)
    const stop = bindRosterReads()
    const lastActive = Math.floor(Date.now() / 1000) - 120
    const lastReadAt = lastActive - 60
    const unread = hub({
      last_active: lastActive,
      last_read_at: lastReadAt,
      message_count: 4,
      preview: 'Message from another bot',
      unread: true
    })
    $lastRoster.set([unread])
    trackInboundActivity([unread])
    expect(markUnreadMock).toHaveBeenCalledWith('hub-chat', 'hub')
    expect(hostMock.notify).not.toHaveBeenCalled()
    expect(osNotifyMock).not.toHaveBeenCalled()

    // Re-publishing the same backend state must not light the dot again.
    $lastRoster.set([{ ...unread }])
    expect(markUnreadMock).toHaveBeenCalledTimes(1)

    $lastRoster.set([hub({ last_active: lastActive + 60, last_read_at: lastReadAt, message_count: 6, unread: true })])
    expect(markUnreadMock).toHaveBeenCalledTimes(2)
    stop()
  })

  it('does not light the chat on screen, nor one marked by an older gateway without a watermark', async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')

    hostMock.setFocused('hub-chat', { connectionId: 'local', profile: 'hub' })
    const stop = bindRosterReads()
    $lastRoster.set([
      { ...hub({ last_active: 200, last_read_at: 120, message_count: 4, unread: true }), connectionId: 'local' } as RosterRow
    ])
    hostMock.setFocused('')
    $lastRoster.set([hub({ last_active: 300, message_count: 8 })])

    expect(markUnreadMock).not.toHaveBeenCalled()
    stop()
  })
})

describe('one rule for what this window has seen', () => {
  const page = (canonical: Record<string, unknown>, row: Partial<RosterRow> = {}) =>
    ({ canonical_session: { id: 'hub-chat', ...canonical }, name: 'hub', ...row }) as RosterRow

  it.each([{}, { connectionId: 'remote-a' }])(
    'a reply read on another device before the next page lights nothing here (%o)',
    async row => {
      const { bindRosterReads, trackInboundActivity } = await loadActions()
      const { $lastRoster } = await import('./data')
      const stop = bindRosterReads()
      const publish = (bot: RosterRow) => {
        $lastRoster.set([bot])
        trackInboundActivity([bot])
      }

      publish(page({ last_active: 100, last_read_at: 110, message_count: 2, unread: false }, row))
      // The window was away: one page brings the reply and the read made on the phone.
      publish(page({ last_active: 200, last_read_at: 210, message_count: 4, unread: false }, row))
      publish(page({ last_active: 200, last_read_at: 210, message_count: 4, unread: false }, row))
      expect(markUnreadMock).not.toHaveBeenCalled()
      expect(hostMock.notify).not.toHaveBeenCalled()

      // A later reply nobody has read still lights it.
      publish(page({ last_active: 300, last_read_at: 210, message_count: 6, unread: true }, row))
      expect(markUnreadMock).toHaveBeenCalled()
      stop()
    }
  )

  it('lights a reply to the focused Bot Chat while a page covers it, and keeps it lit', async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')

    hostMock.setFocused('hub-chat', { connectionId: 'local', profile: 'hub' })
    viewMock.mockReturnValue(false)
    const stop = bindRosterReads()
    $lastRoster.set([page({ last_active: 200, last_read_at: 120, message_count: 4, unread: true }, { connectionId: 'local' })])

    expect(markUnreadMock).toHaveBeenCalledWith('hub-chat', 'hub', 'local')
    expect(ackMock).not.toHaveBeenCalled()
    expect(ownersMock).toHaveBeenLastCalledWith([expect.objectContaining({ focused: false, id: 'hub-chat' })])
    stop()
  })

  it('never applies a page older than the one applied, and keeps its read row', async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')

    const stop = bindRosterReads()
    $lastRoster.set([page({ last_read_at: 120, message_count: 4, unread: true }, { rosterRevision: 5 })])
    expect(markUnreadMock).toHaveBeenCalledTimes(1)

    $lastRoster.set([page({ last_read_at: 130, message_count: 4, unread: false }, { rosterRevision: 3 })])
    expect(ackMock).not.toHaveBeenCalled()
    expect(hiddenMock).toHaveBeenLastCalledWith('hermes-bots', [expect.objectContaining({ lastReadAt: 120, unread: true })])

    $lastRoster.set([page({ last_read_at: 130, message_count: 4, unread: false }, { rosterRevision: 6 })])
    expect(ackMock).toHaveBeenCalledWith('hub-chat', 'hub')
    stop()
  })

  it('never applies a page issued before a live turn edge here', async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')

    const stop = bindRosterReads()
    $lastRoster.set([page({ last_read_at: 120, message_count: 4, unread: true }, { connectionId: 'local', rosterRevision: 0 })])
    const [owner] = ownersMock.mock.lastCall![0]
    owner.onStart()
    owner.consumePolledFinish()

    // In flight since before the turn: its read predates the reply this window just saw finish.
    $lastRoster.set([page({ last_read_at: 130, message_count: 4, unread: false }, { connectionId: 'local', rosterRevision: 0 })])
    expect(ackMock).not.toHaveBeenCalled()
    stop()
  })
})

describe('a Bot Chat is read through core, like a listed chat', () => {
  it("publishes each chat's backend read state under the id it opens as, and forgets them on stop", async () => {
    const { bindRosterReads } = await loadActions()
    const { $lastRoster } = await import('./data')

    const stop = bindRosterReads()
    $lastRoster.set([
      {
        canonical_session: { earlier_ids: ['old'], id: 'reg', last_read_at: 120, message_count: 4, resolved_id: 'tip', unread: true },
        connectionId: 'remote-a',
        name: 'ops',
        targetProfile: 'backend-ops'
      } as RosterRow,
      // An older gateway sends no watermark: nothing to record.
      { canonical_session: { id: 'legacy-chat', message_count: 2 }, name: 'legacy' } as RosterRow
    ])

    expect(hiddenMock).toHaveBeenLastCalledWith('hermes-bots', [
      {
        connectionId: 'remote-a',
        id: 'tip',
        lastReadAt: 120,
        messageCount: 4,
        otherIds: ['reg', 'old'],
        profile: 'backend-ops',
        unread: true
      }
    ])
    stop()
    expect(hiddenMock).toHaveBeenLastCalledWith('hermes-bots', [])
  })
})

describe('the first poll only seeds watermarks', () => {
  it('marks nothing unread for history that predates the mount', async () => {
    const { trackInboundActivity } = await loadActions()

    trackInboundActivity([chatting('researcher', 5000)])

    expect(markUnreadMock).not.toHaveBeenCalled()
    expect(hostMock.notify).not.toHaveBeenCalled()
  })
})

describe('new activity after the seed', () => {
  it('seeds late gateway history, then tracks its canonical chat independently of newer side chats', async () => {
    const { trackInboundActivity } = await loadActions()
    const remote = (lastActive: number): RosterRow => ({
      name: 'research',
      connectionId: 'studio',
      remoteSource: true,
      sourceScoped: true,
      canonical_session: { id: 'remote-root', resolved_id: 'remote-tip', last_active: lastActive },
      last_session: { id: 'side', last_active: 300 }
    })

    trackInboundActivity([chatting('research', 100)])
    trackInboundActivity([{ ...remote(100), remoteTurn: 'unknown' }])
    trackInboundActivity([remote(100)])
    trackInboundActivity([{ ...remote(200), remoteTurn: 'working' }])
    trackInboundActivity([{ ...remote(200), remoteTurn: 'unknown' }])
    trackInboundActivity([{ ...remote(200), retained: true, sourceReachable: false }])
    expect(markUnreadMock).not.toHaveBeenCalled()
    trackInboundActivity([remote(200)])
    trackInboundActivity([remote(200)])
    expect(markUnreadMock.mock.calls).toEqual([['remote-root', 'research', 'studio']])
  })

  it('detects a whole remote turn between polls without replaying stale snapshots', async () => {
    const { trackInboundActivity } = await loadActions()
    const remote = (message_count: number): RosterRow => ({
      name: 'research',
      connectionId: 'studio',
      remoteSource: true,
      canonical_session: { id: 'root', resolved_id: 'tip', last_active: 100, message_count }
    })
    for (const count of [2, 4, 2, 4]) {
      trackInboundActivity([remote(count)])
    }
    expect(markUnreadMock.mock.calls).toEqual([['root', 'research', 'studio']])
  })

  const bot = (message_count: number, remoteSource: boolean, sideAt = 200) => ({
    name: 'research',
    connectionId: 'studio',
    sourceScoped: true,
    remoteSource,
    canonical_session: { id: 'chat', last_active: 100, message_count },
    last_session: { id: 'side', last_active: sideAt }
  })

  it('does not replay activity observed on the active gateway after a switch', async () => {
    const { trackInboundActivity } = await loadActions()
    trackInboundActivity([bot(2, true)])
    hostMock.setFocused('chat', { connectionId: 'studio', profile: 'research' })
    trackInboundActivity([bot(4, false)])
    expect(markUnreadMock).not.toHaveBeenCalled()
    trackInboundActivity([bot(4, false, 201)])
    expect(markUnreadMock.mock.calls).toEqual([['side', 'research']])
    hostMock.setFocused('')
    markUnreadMock.mockClear()
    trackInboundActivity([bot(4, true)])
    expect(markUnreadMock).not.toHaveBeenCalled()
    trackInboundActivity([bot(6, true)])
    expect(markUnreadMock.mock.calls).toEqual([['chat', 'research', 'studio']])
  })

  it.each([100, 300])('seeds history without live status before activating a gateway (side: %i)', async side => {
    const { trackInboundActivity } = await loadActions()
    const bot = {
      ...chatting('research', 200),
      connectionId: 'studio',
      sourceScoped: true,
      last_session: { id: 'side', last_active: side }
    }
    trackInboundActivity([{ ...bot, remoteSource: true, remoteTurn: 'unknown' }])
    trackInboundActivity([bot])
    expect(markUnreadMock).not.toHaveBeenCalled()
    trackInboundActivity([{ ...bot, last_session: { id: 'side', last_active: 400 } }])
    expect(markUnreadMock.mock.calls).toEqual([['side', 'research']])
  })

  it.each(['background', 'focused', 'prompt', 'both'])('keeps a pending reply across gateway activation (%s)', async via => {
    const { trackInboundActivity } = await loadActions()
    trackInboundActivity([bot(2, true)])
    trackInboundActivity([{ ...bot(3, true), remoteTurn: 'working' }])
    if (via === 'focused') {
      hostMock.setFocused('chat', { connectionId: 'studio', profile: 'research' })
    } else if (via === 'prompt') {
      trackInboundActivity([bot(3, false)])
      expect(markUnreadMock).not.toHaveBeenCalled()
    }
    trackInboundActivity([bot(4, false, via === 'both' ? 300 : 200)])
    hostMock.setFocused('')
    trackInboundActivity([bot(4, true)])
    const expected = via === 'focused' ? [] : [['chat', 'research', 'studio']]
    if (via === 'both') {
      expected.unshift(['side', 'research'])
    }
    expect(markUnreadMock.mock.calls).toEqual(expected)
  })

  it('uses the observed turn edge on peers without a message count', async () => {
    const { trackInboundActivity } = await loadActions()
    const remote = { ...chatting('research', 100), connectionId: 'studio', remoteSource: true }
    trackInboundActivity([remote])
    trackInboundActivity([{ ...remote, remoteTurn: 'working' }])
    expect(markUnreadMock).not.toHaveBeenCalled()
    trackInboundActivity([remote])
    trackInboundActivity([remote])
    expect(markUnreadMock.mock.calls).toEqual([['research-chat', 'research', 'studio']])
  })

  it('stays silent unless the user opted into toasts', async () => {
    const { $activityToasts, trackInboundActivity } = await loadActions()

    trackInboundActivity([chatting('researcher', 5000)])
    trackInboundActivity([chatting('researcher', 6000)])
    expect(hostMock.notify).not.toHaveBeenCalled()

    $activityToasts.set(true)
    trackInboundActivity([chatting('researcher', 7000, 'a plain update')])

    expect(hostMock.notify).toHaveBeenCalledTimes(1)
    expect(hostMock.notify.mock.calls[0][0]).toMatchObject({ kind: 'info', message: 'a plain update' })
  })

  const counted = (message_count: number, last_active: number, preview = 'All checks passed') =>
    ({
      canonical_session: { id: 'scout-chat', last_active, message_count, preview },
      last_session: { id: 'side', last_active: last_active - 1 },
      name: 'scout'
    }) as RosterRow

  it('opted in, sends one OS notification per Bot Chat message, also for the selected chat', async () => {
    const { $activityToasts, trackInboundActivity } = await loadActions()
    const sent = () => osNotifyMock.mock.calls.length

    trackInboundActivity([counted(2, 5000)])
    trackInboundActivity([counted(4, 6000)])
    expect(sent()).toBe(0)

    $activityToasts.set(true)
    trackInboundActivity([counted(6, 7000)])
    // The same text again is a new message; a later time alone is not.
    trackInboundActivity([counted(8, 7500)])
    trackInboundActivity([counted(8, 8000)])
    expect(sent()).toBe(2)
    expect(osNotifyMock.mock.calls[0][0]).toMatchObject({ body: 'All checks passed', title: expect.stringMatching(/scout/i) })

    hostMock.setFocused('scout-chat', { connectionId: 'local', profile: 'scout' })
    trackInboundActivity([counted(10, 9000)])
    expect(sent()).toBe(3)

    // The finished turn sent its own.
    takeAnnouncedTurnMock.mockReturnValueOnce(true)
    trackInboundActivity([counted(12, 10_000)])
    expect(sent()).toBe(3)

    // Read on the phone before this page arrived.
    hostMock.setFocused('')
    const read = counted(14, 11_000)
    Object.assign(read.canonical_session!, { last_read_at: 11_500, unread: false })
    trackInboundActivity([read])
    expect(sent()).toBe(3)
  })

  it('announces a remote Bot Chat that stays selected once, and never a side chat', async () => {
    const { $activityToasts, trackInboundActivity } = await loadActions()
    const route = { connectionId: 'studio', mode: 'remote', profile: 'scout', targetProfile: 'scout' }
    const remote = (count: number) =>
      ({ ...counted(count, 5000), connectionId: 'studio', remoteSource: true, route, sourceScoped: true }) as RosterRow

    $activityToasts.set(true)
    hostMock.setFocused('scout-chat', { connectionId: 'studio', profile: 'scout' })
    trackInboundActivity([remote(2)])
    trackInboundActivity([remote(4)])
    trackInboundActivity([remote(4)])
    expect(osNotifyMock).toHaveBeenCalledTimes(1)

    // Another reply in the same second is another notification.
    hostMock.setFocused('')
    trackInboundActivity([remote(6)])
    expect(osNotifyMock).toHaveBeenCalledTimes(2)
    expect(new Set(osNotifyMock.mock.calls.map(([sent]) => sent.tag)).size).toBe(2)
    hostMock.notify.mockClear()

    const side = (last_active: number) =>
      ({ last_session: { id: 'side', last_active, preview: `run ${last_active}` }, name: 'worker' }) as RosterRow

    trackInboundActivity([side(5000)])
    trackInboundActivity([side(6000)])
    expect(hostMock.notify).toHaveBeenCalledTimes(1)
    expect(osNotifyMock).toHaveBeenCalledTimes(2)
  })

  it('titles a bot-to-bot delivery differently from ordinary activity', async () => {
    const { $activityToasts, trackInboundActivity } = await loadActions()

    $activityToasts.set(true)
    trackInboundActivity([chatting('researcher', 5000)])
    trackInboundActivity([chatting('researcher', 6000, 'Message from 🤖 manager (@manager): ship it')])

    expect(hostMock.notify.mock.calls[0][0].title).toMatch(/New message for/)

    trackInboundActivity([chatting('researcher', 7000, 'finished the run')])
    expect(hostMock.notify.mock.calls[1][0].title).toMatch(/has new activity/)
  })

  it('never badges the bot the user is currently looking at', async () => {
    const { $selectedBot, trackInboundActivity } = await loadActions()

    trackInboundActivity([chatting('researcher', 5000)])
    $selectedBot.set('researcher')
    hostMock.setFocused('researcher-chat', { connectionId: 'local', profile: 'researcher' })
    trackInboundActivity([chatting('researcher', 6000)])

    expect(markUnreadMock).not.toHaveBeenCalled()
  })

  it('does not re-toast an unchanged preview when last_active keeps advancing', async () => {
    const { $activityToasts, trackInboundActivity } = await loadActions()

    $activityToasts.set(true)
    trackInboundActivity([chatting('researcher', 5000)])
    trackInboundActivity([chatting('researcher', 6000, 'same message')])
    // A busy bridge (Feishu) re-pings the same message; last_active moved on
    // but the preview is identical — must not produce a second toast.
    trackInboundActivity([chatting('researcher', 7000, 'same message')])

    const toasts = hostMock.notify.mock.calls.filter(
      c => c[0].title.includes('has new activity') || c[0].title.includes('New message for')
    )

    expect(toasts.length).toBe(1)
  })

  it('keeps marking a roster-hidden bot but never toasts it', async () => {
    const { $activityToasts, $botMeta, trackInboundActivity } = await loadActions()

    $activityToasts.set(true)
    $botMeta.set({ researcher: { hidden: true } })
    trackInboundActivity([chatting('researcher', 5000)])
    trackInboundActivity([chatting('researcher', 6000)])

    // Unhiding must reveal the dot, so the mark accumulates silently.
    expect(markUnreadMock).toHaveBeenCalledWith('researcher-chat', 'researcher')
    expect(hostMock.notify).not.toHaveBeenCalled()
  })

  it('sees a DM delivered into the hidden Bot Chat that last_session cannot', async () => {
    // The whole reason watermarks follow botActivitySession: a stale visible
    // session would otherwise hold the watermark and swallow the DM.
    const { trackInboundActivity } = await loadActions()

    const withStaleVisible = (lastActive: number) =>
      ({
        canonical_session: { id: 'dm', last_active: lastActive, preview: 'ping' },
        last_session: { id: 'scratch', last_active: 10 },
        name: 'dixie'
      }) as RosterRow

    trackInboundActivity([withStaleVisible(5000)])
    trackInboundActivity([withStaleVisible(6000)])

    expect(markUnreadMock).toHaveBeenCalledWith('dm', 'dixie')
  })

  it('marks the session whose activity moved, not the Bot Chat that stayed quiet', async () => {
    // A busy bot advances a visible conversation (cron output, a scratch
    // session, another bot's message) while its Bot Chat sits still. The roster
    // row's dot reads the Bot Chat id, so marking the Bot Chat here would claim
    // unread content it does not have — and opening the Bot Chat would clear a
    // dot for content the user never read.
    const { trackInboundActivity } = await loadActions()

    const busyElsewhere = (visibleLastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: 100, preview: 'quiet all day' },
        last_session: { id: 'visible-1', last_active: visibleLastActive, preview: 'cron output' },
        name: 'worker'
      }) as RosterRow

    trackInboundActivity([busyElsewhere(5000)])
    trackInboundActivity([busyElsewhere(6000)])

    expect(markUnreadMock.mock.calls).toEqual([['visible-1', 'worker']])
  })

  it('still prefers the Bot Chat when both moved to the same instant', async () => {
    // botActivitySession()'s own tie-break: the canonical chat wins, so a
    // delivery that landed in both is read as the Bot Chat's.
    const { trackInboundActivity } = await loadActions()

    const tied = (lastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: lastActive, preview: 'reply' },
        last_session: { id: 'visible-1', last_active: lastActive, preview: 'reply' },
        name: 'worker'
      }) as RosterRow

    trackInboundActivity([tied(5000)])
    trackInboundActivity([tied(6000)])

    expect(markUnreadMock.mock.calls).toEqual([['bot-chat', 'worker']])
  })

  it('skips marking an unchanged visible session when an older gateway advances canonical_session without an id', async () => {
    const { trackInboundActivity } = await loadActions()

    const noCanonicalId = (lastActive: number) =>
      ({
        canonical_session: { last_active: lastActive, preview: 'reply' },
        last_session: { id: 'visible-1', last_active: 10, preview: 'older' },
        name: 'worker'
      }) as RosterRow

    trackInboundActivity([noCanonicalId(5000)])
    trackInboundActivity([noCanonicalId(6000)])

    expect(markUnreadMock).not.toHaveBeenCalled()
  })

  it('still marks a visible side chat unread when the bot is selected on its canonical Bot Chat', async () => {
    const { $selectedBot, trackInboundActivity } = await loadActions()

    const sideChatMoved = (visibleLastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: 100, preview: 'quiet' },
        last_session: { id: 'visible-1', last_active: visibleLastActive, preview: 'side reply' },
        name: 'worker'
      }) as RosterRow

    trackInboundActivity([sideChatMoved(5000)])
    $selectedBot.set('worker')
    hostMock.setFocused('bot-chat', { connectionId: 'local', profile: 'worker' })
    trackInboundActivity([sideChatMoved(6000)])

    expect(markUnreadMock.mock.calls).toEqual([['visible-1', 'worker']])
  })

  it('still marks canonical Bot Chat unread when a visible side chat of the same selected bot is focused', async () => {
    const { $selectedBot, trackInboundActivity } = await loadActions()

    const botChatMoved = (canonicalLastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: canonicalLastActive, preview: 'dm arrived' },
        last_session: { id: 'visible-1', last_active: 100, preview: 'side chat' },
        name: 'worker'
      }) as RosterRow

    trackInboundActivity([botChatMoved(5000)])
    // bindProfileSync sets $selectedBot from the focused side chat's owner.
    $selectedBot.set('worker')
    hostMock.setFocused('visible-1', { connectionId: 'local', profile: 'worker' })
    trackInboundActivity([botChatMoved(6000)])

    expect(markUnreadMock.mock.calls).toEqual([['bot-chat', 'worker']])
  })

  it('does not mark a visible last_session unread while it is the focused session', async () => {
    const { trackInboundActivity } = await loadActions()

    const busyHere = (visibleLastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: 100, preview: 'quiet' },
        last_session: { id: 'visible-1', last_active: visibleLastActive, preview: 'reply' },
        name: 'home'
      }) as RosterRow

    trackInboundActivity([busyHere(5000)])
    hostMock.setFocused('visible-1', { connectionId: 'local', profile: 'home' })
    trackInboundActivity([busyHere(6000)])

    expect(markUnreadMock).not.toHaveBeenCalled()
  })

  it('still marks unread when a different profile or connection holds a colliding focused session id', async () => {
    const { setActivityToasts, trackInboundActivity } = await loadActions()
    setActivityToasts(true)

    const otherProfileBot = (lastActive: number, preview: string) =>
      ({
        canonical_session: { id: 's1', last_active: lastActive, preview },
        name: 'beta'
      }) as RosterRow

    const remoteSameProfileBot = (lastActive: number, preview: string) =>
      ({
        canonical_session: { id: 's1', last_active: lastActive, preview },
        connectionId: 'ssh-box',
        name: 'alpha',
        remoteSource: true,
        route: { connectionId: 'ssh-box', mode: 'remote', profile: 'alpha', targetProfile: 'alpha' },
        sourceScoped: true
      }) as RosterRow

    trackInboundActivity([otherProfileBot(5000, 'older'), remoteSameProfileBot(5000, 'older')])
    hostMock.setFocused('s1', { connectionId: 'local', profile: 'alpha' })
    trackInboundActivity([otherProfileBot(6000, 'new dm'), remoteSameProfileBot(6000, 'remote dm')])

    expect(markUnreadMock.mock.calls).toEqual([
      ['s1', 'beta'],
      ['s1', 'alpha', 'ssh-box']
    ])
    expect(hostMock.notify).toHaveBeenCalledTimes(2)
  })

  it('fails closed and keeps unread marking when focusedSessionOwner is null (ambiguous)', async () => {
    const { trackInboundActivity } = await loadActions()

    const bot = (lastActive: number) =>
      ({
        canonical_session: { id: 's1', last_active: lastActive, preview: 'dm' },
        name: 'beta'
      }) as RosterRow

    trackInboundActivity([bot(5000)])
    hostMock.setFocused('s1', null)
    trackInboundActivity([bot(6000)])

    expect(markUnreadMock.mock.calls).toEqual([['s1', 'beta']])
  })

  it('files unread markers under targetProfile when a remote alias differs from its backend profile', async () => {
    const { trackInboundActivity } = await loadActions()

    const aliased = (lastActive: number) =>
      ({
        canonical_session: { id: 'bot-chat', last_active: lastActive, preview: 'ping' },
        connectionId: 'remote-a',
        name: 'alias-name',
        route: { connectionId: 'remote-a', mode: 'remote', profile: 'alias-name', targetProfile: 'backend-worker' },
        sourceScoped: true,
        targetProfile: 'backend-worker'
      }) as RosterRow

    trackInboundActivity([aliased(5000)])
    trackInboundActivity([aliased(6000)])

    expect(markUnreadMock).toHaveBeenCalledWith('bot-chat', 'backend-worker', 'remote-a')
  })

  it('tracks two same-named bots on different connections independently', async () => {
    const { trackInboundActivity } = await loadActions()

    const scoped = (connectionId: string, lastActive: number) =>
      ({
        canonical_session: { id: `${connectionId}-chat`, last_active: lastActive },
        connectionId,
        name: 'default',
        route: { connectionId, mode: 'remote', profile: 'default', targetProfile: 'default' },
        sourceScoped: true
      }) as RosterRow

    trackInboundActivity([scoped('a', 5000), scoped('b', 5000)])
    trackInboundActivity([scoped('a', 6000), scoped('b', 5000)])

    expect(markUnreadMock.mock.calls).toEqual([['a-chat', 'default', 'a']])
  })
})

describe('the toast preference', () => {
  it('persists through the plugin storage without throwing when it is absent', async () => {
    const { $activityToasts, setActivityToasts } = await loadActions()

    setActivityToasts(true)
    expect($activityToasts.get()).toBe(true)
    expect(storageMock.set).toHaveBeenCalledWith('activity-toasts', true)

    storageMock.set.mockImplementation(() => {
      throw new Error('storage unavailable')
    })
    expect(() => setActivityToasts(false)).not.toThrow()
    expect($activityToasts.get()).toBe(false)
  })
})
