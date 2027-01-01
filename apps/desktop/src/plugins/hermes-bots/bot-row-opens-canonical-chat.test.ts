// @vitest-environment jsdom
/**
 * A bot row click lands on the bot's canonical Bot Chat — the session the row
 * previews (`canonical_session`, resolved by name on every roster poll).
 *
 * The regression this pins: a plain click used to front whatever
 * bots-workspace tab the user last had open for that bot. A `+` side thread
 * persisted in Local Storage across restarts and won every click forever while
 * the row kept previewing the Bot Chat — sidebar and center described two
 * different conversations ("[Bots] - Sessions is not in sync again").
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as CanonicalChat from './canonical-chat'
import type { RosterRow } from './types'

const { notifyBotOpenFailure, openBotCanonicalChat, prepareBotSource } = vi.hoisted(() => ({
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn()
}))

vi.mock('./canonical-chat', async () => ({
  CANONICAL_CHAT_TITLE: 'Bot Chat',
  ensureBotMetadata: vi.fn(async () => ({})),
  isStaleBotChatTile: (await vi.importActual<typeof CanonicalChat>('./canonical-chat')).isStaleBotChatTile,
  notifyBotOpenFailure,
  openBotCanonicalChat,
  prepareBotSource,
  PROFILE_SESSION_LIST_LIMIT: 200
}))

const { host } = await import('@hermes/plugin-sdk')
const { $openBotChat, $pendingBotOpen, $selectedBot } = await import('./bot-state')
const { rosterWatermarks } = await import('./remote-roster')
const { openRosterBot, trackInboundActivity } = await import('./roster-actions')
const { $selectedStoredSessionId, _resetSessionOwnerHintsForTests, setSessionOwnerHint } =
  await import('@/store/session')

const bot = { connectionId: 'local', name: 'alpha' } as RosterRow

beforeEach(() => {
  vi.clearAllMocks()
  // The chat the user watches is in a focused window.
  vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  prepareBotSource.mockResolvedValue(undefined)
  openBotCanonicalChat.mockResolvedValue({ openedId: 'bot-chat-tip', registryId: 'bot-chat' })
  _resetSessionOwnerHintsForTests()
  rosterWatermarks.clear()
  $openBotChat.set(null)
  $selectedBot.set('')
})

describe('a row click lands on the canonical chat, never a remembered side tab', () => {
  const canonicalBot = {
    ...bot,
    canonical_session: { id: 'bot-chat', resolved_id: 'bot-chat-tip' }
  } as RosterRow

  afterEach(() => {
    // @ts-expect-error — restore the harness default (no focus verb).
    delete host.focusOpenWorkspaceSession
  })

  it('fronts an open Bot Chat tab without a registry round-trip, side tabs excluded', async () => {
    const focus = vi.fn((_key: string, _probe: unknown, only?: readonly string[]) =>
      only?.includes('bot-chat-tip') ? 'bot-chat-tip' : null
    )

    host.focusOpenWorkspaceSession = focus as never

    await expect(openRosterBot(canonicalBot)).resolves.toBe(true)

    expect(focus).toHaveBeenCalledWith('bot:alpha', expect.any(Function), ['bot-chat', 'bot-chat-tip'])
    expect(openBotCanonicalChat).not.toHaveBeenCalled()
    expect($openBotChat.get()).toEqual({
      key: 'local::alpha',
      openedRegistryId: 'bot-chat',
      openedSessionId: 'bot-chat-tip'
    })
  })

  it('fronting a busy, already-open Bot Chat refreshes its transcript in place', async () => {
    // The front is presentation-only: the pane keeps whatever transcript it
    // last painted, which can predate rows the bot wrote while the user was
    // elsewhere (a cron delivery, a teammate's message_agent, another bot's
    // turn). Fronting must force a registry open so forceResume re-pulls the
    // latest rows instead of leaving a stale snapshot until the next turn
    // (#99393 class; #95600 only covered the not-yet-open path).
    host.focusOpenWorkspaceSession = vi.fn((_key: string, _probe: unknown, only?: readonly string[]) =>
      only?.includes('bot-chat-tip') ? 'bot-chat-tip' : null
    ) as never
    $selectedStoredSessionId.set('bot-chat-tip')
    const busy = vi.spyOn(host.state.busy, 'get').mockReturnValue(true)

    try {
      await expect(openRosterBot(canonicalBot)).resolves.toBe(true)

      expect(openBotCanonicalChat).toHaveBeenCalledWith(
        canonicalBot,
        // A fronting refresh re-pulls the transcript without navigating —
        // background: true threads refreshInPlace (issue 121874).
        { background: true, openingStillCurrent: expect.any(Function) }
      )
    } finally {
      busy.mockRestore()
      $selectedStoredSessionId.set(null)
    }
  })

  it('resolves the registry when only a side thread is open', async () => {
    // The shell would happily front 'side-thread' — the allowlist excludes it.
    host.focusOpenWorkspaceSession = vi.fn((_key: string, _probe: unknown, only?: readonly string[]) =>
      only?.includes('side-thread') ? 'side-thread' : null
    ) as never

    await expect(openRosterBot(canonicalBot)).resolves.toBe(true)

    expect(openBotCanonicalChat).toHaveBeenCalledWith(canonicalBot, {
      intent: 'in-place',
      openingStillCurrent: expect.any(Function),
      watch: { movedOn: false }
    })
    expect($openBotChat.get()?.openedSessionId).toBe('bot-chat-tip')
  })

  it('a failed open records no claim', async () => {
    openBotCanonicalChat.mockRejectedValueOnce(new Error('gateway away'))

    await expect(openRosterBot(bot)).resolves.toBe(false)

    expect($openBotChat.get()).toBeNull()
  })

  it('a null canonical open without a roster hint reports failure and keeps the current conversation', async () => {
    // #130980: an empty relay roster must not turn a canonical miss into a side chat.
    openBotCanonicalChat.mockResolvedValueOnce(null)
    const newChat = vi.spyOn(host, 'newChat').mockResolvedValue(undefined)
    const navigate = vi.spyOn(host, 'navigate').mockImplementation(() => undefined)
    $selectedStoredSessionId.set('current-conversation')

    try {
      await expect(openRosterBot(bot)).resolves.toBe(false)

      expect(newChat).not.toHaveBeenCalled()
      expect(navigate).not.toHaveBeenCalled()
      expect($selectedStoredSessionId.get()).toBe('current-conversation')
      expect($openBotChat.get()).toBeNull()
      expect($pendingBotOpen.get()).toBeNull()
      expect(notifyBotOpenFailure).toHaveBeenCalledWith(expect.any(Error), bot, 'open', {
        botName: 'Alpha',
        explain: false
      })
    } finally {
      newChat.mockRestore()
      navigate.mockRestore()
      $selectedStoredSessionId.set(null)
    }
  })
})

describe('the open Bot Chat follows its session on the gateway', () => {
  // The roster poll is the only signal for turns that never reach this
  // window's stream (cron bot-chat deliveries, message_agent, group rounds).
  // When the FOCUSED chat's canonical session moves, it re-resolves so the pane
  // repaints from the gateway instead of waiting for a restart (#99393).
  const activeBot = (lastActive: number) =>
    ({
      connectionId: 'local',
      name: 'alpha',
      canonical_session: { id: 'bot-chat', resolved_id: 'bot-chat-tip', last_active: lastActive }
    }) as RosterRow

  it('re-opens the focused Bot Chat when its canonical session advances', () => {
    setSessionOwnerHint('bot-chat-tip', { connectionId: 'local', mode: 'local', profile: 'alpha' })
    $selectedBot.set('alpha')
    $selectedStoredSessionId.set('bot-chat-tip')
    trackInboundActivity([activeBot(0)]) // seeds the watermark without advancing

    trackInboundActivity([activeBot(200)])

    expect(openBotCanonicalChat).toHaveBeenCalledTimes(1)
    $selectedStoredSessionId.set(null)
  })

  it('leaves the center alone when the Bot Chat is not what is focused', () => {
    $selectedBot.set('alpha')
    $selectedStoredSessionId.set('some-group-room')
    trackInboundActivity([activeBot(300)])

    trackInboundActivity([activeBot(400)])

    expect(openBotCanonicalChat).not.toHaveBeenCalled()
    $selectedStoredSessionId.set(null)
  })

  it('does not re-open a focused Bot Chat from roster activity while its turn is busy', () => {
    setSessionOwnerHint('bot-chat-tip', { connectionId: 'local', mode: 'local', profile: 'alpha' })
    $selectedBot.set('alpha')
    $selectedStoredSessionId.set('bot-chat-tip')
    const busy = vi.spyOn(host.state.busy, 'get').mockReturnValue(true)

    try {
      trackInboundActivity([activeBot(500)])
      trackInboundActivity([activeBot(600)])

      expect(openBotCanonicalChat).not.toHaveBeenCalled()
    } finally {
      busy.mockRestore()
      $selectedStoredSessionId.set(null)
    }
  })

  it('does not background-refresh an earlier bot when a colliding id leaves focusedSessionOwner null', () => {
    // Two profiles own the same stored session id: focusedSessionOwner fails
    // closed to null and bindProfileSync leaves $selectedBot on the earlier
    // bot. Background activity on alpha must not hijack beta's chat in main.
    setSessionOwnerHint('shared-s1', { connectionId: 'local', mode: 'local', profile: 'alpha-ambiguous' })
    setSessionOwnerHint('shared-s1', { connectionId: 'local', mode: 'local', profile: 'beta' })
    $selectedBot.set('alpha-ambiguous')
    $selectedStoredSessionId.set('shared-s1')

    expect(host.state.focusedSessionOwner.get()).toBeNull()

    const sharedAlpha = (lastActive: number) =>
      ({
        connectionId: 'local',
        name: 'alpha-ambiguous',
        canonical_session: { id: 'shared-s1', last_active: lastActive }
      }) as RosterRow

    try {
      trackInboundActivity([sharedAlpha(700)])
      trackInboundActivity([sharedAlpha(800)])

      expect(openBotCanonicalChat).not.toHaveBeenCalled()
    } finally {
      $selectedStoredSessionId.set(null)
    }
  })

  it('does not background-refresh when focusedSessionOwner belongs to another profile even if $selectedBot is stale', () => {
    setSessionOwnerHint('shared-s2', { connectionId: 'local', mode: 'local', profile: 'beta' })
    $selectedBot.set('alpha-stale')
    $selectedStoredSessionId.set('shared-s2')

    expect(host.state.focusedSessionOwner.get()).toEqual({ connectionId: 'local', profile: 'beta' })

    const sharedAlpha = (lastActive: number) =>
      ({
        connectionId: 'local',
        name: 'alpha-stale',
        canonical_session: { id: 'shared-s2', last_active: lastActive }
      }) as RosterRow

    try {
      trackInboundActivity([sharedAlpha(900)])
      trackInboundActivity([sharedAlpha(1000)])

      expect(openBotCanonicalChat).not.toHaveBeenCalled()
    } finally {
      $selectedStoredSessionId.set(null)
    }
  })
})

describe('opening a Bot Chat as a stacked tab (⌘-click / "Open Bot Chat in new tab")', () => {
  // Two Bot Chats could never be open at once: every row click spent main, so
  // the second bot replaced the first. A `tab` intent reaches the canonical
  // open so the chat stacks beside whatever main holds; a plain click keeps
  // its in-place meaning.
  it('threads a tab intent into the canonical open', async () => {
    await expect(openRosterBot(bot, { intent: 'tab' })).resolves.toBe(true)

    expect(openBotCanonicalChat).toHaveBeenCalledWith(bot, expect.objectContaining({ intent: 'tab' }))
  })

  it('a plain click still opens in place', async () => {
    await expect(openRosterBot(bot)).resolves.toBe(true)

    expect(openBotCanonicalChat).toHaveBeenCalledWith(bot, expect.objectContaining({ intent: 'in-place' }))
  })
})
