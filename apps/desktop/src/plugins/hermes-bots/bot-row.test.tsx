/**
 * The bot row's two side effects: pre-warming and opening.
 *
 * Pre-warm is per-row and hover-scoped. Warming the whole roster on paint
 * spun up every profile backend the moment the Bots rail rendered, so the row
 * warms exactly one bot and only once a pointer is actually over it — and a
 * source-scoped row pre-dials its OWN source rather than the active gateway.
 *
 * Opening is delegated whole: the row hands its exact roster row to
 * openRosterBot and does nothing else. It never activates a connection
 * itself, which is what keeps a remote row from resolving into the same-named
 * local bot.
 *
 * Ported from tests/profile-prewarm.test.mjs, which sliced BotRow out of the
 * old plugin.js bundle and rendered it against a hand-built jsx stub.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import * as sessionsApi from '@/api/sessions'
// Static on purpose: this pulls in the whole chat surface, and loading it inside a test charges that
// cold load to the test's own timeout on a busy runner.
import { SessionTileTabLead } from '@/app/chat/session-tile'
import { openSession } from '@/app/open-session'
import type { HermesConnection } from '@/global'
import {
  $connection,
  $messages,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  $unreadFinishedSessionIds,
  forgetSessionOwnerHintsForSession,
  markAllSessionsRead,
  setGatewayState,
  setSessionOwnerHint
} from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $unreadFinishedMarkers, markSessionUnreadFinished } from '@/store/session-unread'
import { setPortalPreferred } from '@/store/shell-variant'

import { BotRow, GroupRow } from './bot-row'
import { $openBotChat } from './bot-state'
import { openBotCanonicalChat } from './canonical-chat'
import { $botMeta, $lastRoster, botMetaKey } from './data'
import { $groupChats } from './group-chat'
import { translateBotsIn } from './i18n-test-helper'
import { deleteBot } from './profile-ops'
import { hydrateRemoteRoster, rosterWatermarks } from './remote-roster'
import type * as RosterActions from './roster-actions'
import type * as ScreenOpen from './screen-open'
import type { RosterRow } from './types'

const {
  ensureAgent,
  ensureBotMetadata,
  notify,
  notifyError,
  openRosterBot,
  requestProfile,
  toggleBotScreenAutoOpen,
  warmAgent,
  warmProfile
} = vi.hoisted(() => ({
  ensureAgent: vi.fn(),
  ensureBotMetadata: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn(),
  openRosterBot: vi.fn(),
  requestProfile: vi.fn(),
  toggleBotScreenAutoOpen: vi.fn(),
  warmAgent: vi.fn(),
  warmProfile: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: { ...sdk.host, deleteProfile: vi.fn(), ensureAgent, notify, notifyError, requestProfile, warmAgent, warmProfile },
    // The plugin bundle normally lands via `ctx.i18n.register` at load, so
    // without this every localized label in the row renders empty.
    usePluginI18n: () => translateBotsIn('en')
  }
})

vi.mock('./canonical-chat', () => ({
  ensureBotMetadata,
  ensureBotProfile: vi.fn(async (bot: unknown) => bot),
  isStaleBotChatTile: () => () => false,
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn(),
  PROFILE_SESSION_LIST_LIMIT: 200
}))

vi.mock('./roster-actions', () => ({ openRosterBot }))

vi.mock('./screen-open', async importOriginal => {
  const actual = await importOriginal<typeof ScreenOpen>()
  toggleBotScreenAutoOpen.mockImplementation((bot: RosterRow) => actual.toggleBotScreenAutoOpen(bot))

  return { ...actual, toggleBotScreenAutoOpen }
})

const noop = () => undefined

function renderRow(bot: RosterRow) {
  render(<BotRow bot={bot} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />)

  return screen.getByRole('button')
}

beforeEach(() => {
  vi.clearAllMocks()
  // The chat the user watches is in a focused window.
  vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  $botMeta.set({})
  ensureBotMetadata.mockResolvedValue({ pinned: true })
  openRosterBot.mockResolvedValue(true)
  // A save reads the bot's server namespace (profiles.list) before writing it.
  requestProfile.mockImplementation(async (_route: unknown, method: string) =>
    method === 'profiles.list' ? { profiles: [{ name: 'backend-worker' }] } : {}
  )
})

describe('remote Bot Chat status', () => {
  const peer = (last_active: number): RosterRow => ({
    name: 'research',
    connectionId: 'studio',
    route: { connectionId: 'studio', mode: 'remote', profile: 'research', targetProfile: 'research' },
    remoteSource: true,
    sourceReachable: true,
    sourceScoped: true,
    canonical_session: { id: 'shared', last_active }
  })

  async function liveStudio() {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    const { clearAllSessionStates, publishSessionState, recordSessionEventScope } = await import('@/store/session-states')
    const { createClientSessionState } = await import('@/lib/chat-runtime')
    const latest = vi.spyOn(sessionsApi, 'getSessionMessages').mockRejectedValue(new Error('No transcript available'))
    const unbind = actions.bindRosterReads()
    recordSessionEventScope({ connectionId: 'studio', profile: 'research', session_id: 'rt-studio' })

    return {
      ...actions,
      latest,
      unbind,
      publish: (busy: boolean, id = 'shared') =>
        publishSessionState('rt-studio', { ...createClientSessionState(id), busy }),
      dispose() {
        unbind()
        latest.mockRestore()
        clearAllSessionStates()
        $selectedStoredSessionId.set(null)
        forgetSessionOwnerHintsForSession('shared')
        $openBotChat.set(null)
        $lastRoster.set([])
        rosterWatermarks.clear()
        $unreadFinishedSessionIds.set([])
        $unreadFinishedMarkers.set({})
      }
    }
  }

  const hydrateStudio = () => hydrateRemoteRoster([peer(1)], noop)
  const snapshot = (message_count: number, last_active = 1) => ({
    ...peer(last_active),
    canonical_session: { id: 'shared', last_active, message_count }
  })

  it('shows a background Bot Chat reply only on its owning Classic tab until focus', async () => {
    const { dispose, publish } = await liveStudio()
    const chat = { ...peer(1), remoteSource: false, canonical_session: { id: 'root', resolved_id: 'shared' } }
    const tile = (connectionId: string) => ({
      storedSessionId: 'shared',
      workspaceMode: 'bots' as const,
      workspaceTabTitle: 'Research',
      ownerRoute: { connectionId, profile: 'research' }
    })
    setPortalPreferred(false)
    try {
      $lastRoster.set([chat])
      setSessionOwnerHint('shared', peer(1).route!)
      $sessionTiles.set([tile('studio')])
      const tab = render(<SessionTileTabLead storedSessionId="shared" />)
      const unread = () => tab.queryByRole('status', { name: 'Finished — unread' })
      act(() => publish(true))
      expect(tab.getByRole('status', { name: 'Session running' })).toBeTruthy()
      act(() => publish(false))
      expect($unreadFinishedSessionIds.get()).not.toContain('shared')
      expect(unread()).toBeTruthy()
      act(() => $sessionTiles.set([tile('other')]))
      expect(unread()).toBeNull()
      act(() => $sessionTiles.set([tile('studio')]))
      expect(unread()).toBeTruthy()
      act(() => $selectedStoredSessionId.set('shared'))
      expect(unread()).toBeNull()
    } finally {
      act(() => {
        $sessionTiles.set([])
        dispose()
      })
    }
  })

  it.each(['tab', 'mark all', 'timeout'])('keeps a live reply read via %s before the next poll', async via => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    try {
      $lastRoster.set([snapshot(2)])
      trackInboundActivity($lastRoster.get())
      setSessionOwnerHint('shared', peer(1).route!)
      requestProfile.mockResolvedValue({ profiles: [snapshot(4)] })
      if (via === 'timeout') {
        requestProfile.mockRejectedValueOnce(new Error('profiles.list timed out'))
      }
      publish(true)
      publish(false)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      if (via === 'tab') {
        $selectedStoredSessionId.set('shared')
        $selectedStoredSessionId.set(null)
      } else {
        markAllSessionsRead()
      }
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      await act(async () => trackInboundActivity([snapshot(4)]))
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      expect($unreadFinishedMarkers.get().research ?? []).toHaveLength(0)
      trackInboundActivity([snapshot(6)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it('only marks later replies unread after dismissing a live reply already counted by the poll', async () => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    try {
      $lastRoster.set([snapshot(2)])
      trackInboundActivity($lastRoster.get())
      publish(true)
      publish(false)
      trackInboundActivity([snapshot(4)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      requestProfile.mockRejectedValueOnce(new Error('profiles.list timed out'))
      await act(async () => markAllSessionsRead())
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      trackInboundActivity([snapshot(6)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      expect(requestProfile).not.toHaveBeenCalled()
    } finally {
      requestProfile.mockReset()
      dispose()
    }
  })

  it('keeps a dismissed roster reply read when its live finish arrives late', async () => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    try {
      $lastRoster.set([snapshot(2)])
      trackInboundActivity($lastRoster.get())
      publish(true)
      trackInboundActivity([snapshot(4)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      markAllSessionsRead()
      publish(false)
      trackInboundActivity([snapshot(4)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      expect($unreadFinishedMarkers.get().research ?? []).toHaveLength(0)
      publish(true)
      publish(false)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each(['poll', 'prompt', 'live'])('delivers an active reply once when %s arrives first', async first => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const active = (count: number, at = 2) => ({ ...snapshot(count, at), remoteSource: false })
    try {
      $lastRoster.set([active(2, 1)])
      trackInboundActivity($lastRoster.get())
      publish(true)
      let status = 'working'
      requestProfile.mockImplementation(async (_route, method) =>
        method === 'profiles.list' ? { profiles: [active(4)] } : { sessions: [{ id: 'shared', status }] }
      )
      if (first === 'prompt') {
        await act(async () => trackInboundActivity([active(3)]))
        expect.soft($unreadFinishedSessionIds.get()).toHaveLength(0)
      }
      status = 'idle'
      if (first === 'live') {
        publish(false)
      } else {
        await act(async () => trackInboundActivity([active(4)]))
      }
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      await act(async () => markAllSessionsRead())
      if (first !== 'live') {
        publish(false)
      }
      await act(async () => trackInboundActivity([active(4)]))
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      publish(true)
      publish(false)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each(['unchanged', 'between polls', 'active split', 'remote split', 'switch split', 'still working'])(
    'delivers one completed reply across a gateway switch (%s)',
    async edge => {
      const { dispose, trackInboundActivity } = await liveStudio()
      const before = snapshot(2)
      const active = (count: number) => ({ ...snapshot(count), remoteSource: false })
      let status = 'idle'
      let count = 4
      requestProfile.mockImplementation(async (_route, method) =>
        method === 'profiles.list' ? { profiles: [snapshot(count)] } : { sessions: [{ id: 'shared', status }] }
      )
      const poll = async (bot: RosterRow) => {
        $lastRoster.set([bot])
        await act(async () => trackInboundActivity([bot]))
      }
      try {
        await poll(before)
        if (edge === 'unchanged' || edge === 'still working') {
          if (edge === 'unchanged') {
            await poll({ ...snapshot(4), remoteTurn: 'working' })
          }
          status = 'working'
          await poll(active(4))
          expect($unreadFinishedSessionIds.get()).toHaveLength(0)
          status = 'idle'
        }
        if (edge === 'remote split' || edge === 'switch split') {
          if (edge === 'switch split') {
            status = 'working'
            await poll(active(3))
            expect($unreadFinishedSessionIds.get()).toHaveLength(0)
            status = 'idle'
          }
          // The prompt was sampled before the reply landed, but the owner is now idle.
          requestProfile.mockResolvedValueOnce({ profiles: [snapshot(3)] })
          const [row] = await hydrateStudio()
          await poll(row!)
        } else {
          await poll(active(edge === 'active split' ? 3 : 4))
        }
        expect($unreadFinishedSessionIds.get()).toHaveLength(1)
        markAllSessionsRead()
        await poll(snapshot(4))
        expect($unreadFinishedSessionIds.get()).toHaveLength(0)
        count = 6
        await poll(active(6))
        expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      } finally {
        dispose()
      }
    }
  )

  it.each(['idle', 'working'])('orders an explicit open before a delayed live finish (%s)', async status => {
    const { dispose, openRosterBot: open, publish, trackInboundActivity } = await liveStudio()
    const bot = snapshot(2)
    const sampled = snapshot(status === 'idle' ? 4 : 3)
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockImplementation(async (_route, method) =>
      method === 'profiles.list' ? { profiles: [sampled] } : { sessions: [{ id: 'shared', status }] }
    )
    try {
      $lastRoster.set([bot])
      trackInboundActivity([bot])
      publish(true)
      expect(await open(bot)).toBe(true)
      $openBotChat.set(null)
      publish(false)
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(status === 'idle' ? 0 : 1)
      trackInboundActivity([snapshot(4)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(status === 'idle' ? 0 : 1)
      markAllSessionsRead()
      publish(true)
      publish(false)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it('keeps a dismissed reply read when switching back through a cached draft', async () => {
    const { dispose, trackInboundActivity } = await liveStudio()
    const original = $connection.get()
    const show = (rows: RosterRow[]) => {
      $lastRoster.set(rows)
      trackInboundActivity(rows)
    }
    let current: RosterRow = { ...peer(1), canonical_session: null }
    requestProfile.mockImplementation(async (_route, method) =>
      method === 'profiles.list' ? { profiles: [current] } : { sessions: [] }
    )
    try {
      const cached = await hydrateStudio()
      show(cached)
      $connection.set({ connectionId: 'other', mode: 'remote' } as HermesConnection)
      current = snapshot(2)
      show(await hydrateStudio())
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      markAllSessionsRead()
      $connection.set(original)
      show(cached)
      show(await hydrateStudio())
      expect.soft($unreadFinishedSessionIds.get()).toEqual([])
      current = snapshot(4)
      show(await hydrateStudio())
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      $connection.set(original)
      dispose()
    }
  })

  it.each(['poll', 'front', 'stale'])('only reads the visible reply in a folded chat (%s)', async via => {
    const { dispose, openRosterBot: open, trackInboundActivity } = await liveStudio()
    const { host } = await import('@hermes/plugin-sdk')
    const front = vi.spyOn(host, 'focusOpenWorkspaceSession').mockReturnValue('shared')
    const next = { ...snapshot(5), canonical_session: { ...snapshot(5).canonical_session, live_message_count: 4 } }
    requestProfile.mockResolvedValue({ profiles: [next] })
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    try {
      const bot = snapshot(2)
      $lastRoster.set([bot])
      trackInboundActivity([bot])
      setSessionOwnerHint('shared', bot.route!)
      $selectedStoredSessionId.set('shared')
      $messages.set([{ id: 'old', role: 'assistant', parts: [], serverRowSpan: 2 }])
      await act(async () => {
        if (via === 'poll') {
          trackInboundActivity([next])
        } else {
          expect(await open(bot)).toBe(true)
          expect(front).toHaveBeenCalledOnce()
        }
      })
      expect(openBotCanonicalChat).toHaveBeenCalledWith(
        via === 'poll' ? next : bot,
        expect.objectContaining({ background: true })
      )
      if (via !== 'stale') {
        await act(async () => $messages.set([{ id: 'new', role: 'assistant', parts: [], serverRowSpan: 4 }]))
      }
      $selectedStoredSessionId.set(null)
      trackInboundActivity([next])
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(via === 'stale' ? 1 : 0)
      markAllSessionsRead()
      trackInboundActivity([snapshot(7)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      front.mockRestore()
      $messages.set([])
      vi.mocked(openBotCanonicalChat).mockReset()
      dispose()
    }
  })

  it('does not replay side activity on activation after a focused remote chat refresh', async () => {
    const { dispose, trackInboundActivity } = await liveStudio()
    const both = (at: number, remoteSource = false) => ({
      ...snapshot(4, 2),
      remoteSource,
      last_session: { id: 'side', last_active: at }
    })
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    try {
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      trackInboundActivity([snapshot(2)])
      $messages.set([{ id: 'reply', role: 'assistant', parts: [], serverRowSpan: 4 }])
      await act(async () => trackInboundActivity([both(3, true)]))
      expect(openBotCanonicalChat).toHaveBeenCalledOnce()
      $selectedStoredSessionId.set(null)
      trackInboundActivity([both(3)])
      expect.soft($unreadFinishedSessionIds.get()).toEqual([])
      trackInboundActivity([both(4)])
      expect($unreadFinishedSessionIds.get()).toEqual(['side'])
    } finally {
      $messages.set([])
      vi.mocked(openBotCanonicalChat).mockReset()
      dispose()
    }
  })

  const tails = ['current', 'stale', 'foreign', 'oldest', 'folded', 'folded-stale']
  it.each(tails)('checks an incomplete Bot Chat transcript against the owning tip (%s)', async page => {
    // Multiplexed rosters can omit live_message_count even for short chats.
    const folded = page.startsWith('folded')
    const count = folded ? 5 : 1204
    const { dispose, latest, trackInboundActivity } = await liveStudio()
    latest.mockResolvedValue({
      session_id: 'shared',
      profile: page === 'foreign' ? 'other' : 'research',
      pagination: { limit: 1, offset: 0, order: page === 'oldest' ? 'oldest' : 'latest', returned: 1 },
      messages: [{ id: 9000, role: 'assistant', content: 'Same text' }]
    })
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    try {
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      trackInboundActivity([snapshot(folded ? 2 : 1200)])
      await act(async () => {
        trackInboundActivity([snapshot(count)])
        const rowId = page.endsWith('stale') ? 8998 : 9000
        $messages.set([{ id: 'tail', rowId, role: 'assistant', parts: [], serverRowSpan: 4 }])
      })
      expect(latest.mock.calls.map(([id, owner]) => [id, owner])).toEqual([
        ['shared', { connectionId: 'studio', profile: 'research' }]
      ])
      $selectedStoredSessionId.set(null)
      trackInboundActivity([snapshot(count)])
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(page === 'current' || page === 'folded' ? 0 : 1)
      markAllSessionsRead()
      trackInboundActivity([snapshot(count + 2)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      $messages.set([])
      vi.mocked(openBotCanonicalChat).mockReset()
      dispose()
    }
  })

  const refreshCases = ['paint', 'miss', 'working', 'late', 'partial', 'idle', 'seen', 'split', 'early', 'socket', 'retry']
  it.each(refreshCases)('refreshes focused chat only through the reply on screen (%s)', async status => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const { DEFAULT_SESSION_HYDRATION_TIMEOUT_MS, host } = await import('@hermes/plugin-sdk')
    const active = (count: number) => ({ ...snapshot(count, count), remoteSource: false })
    const sampled = status === 'partial' ? 6 : 4
    const transcript = (count: number) =>
      Array.from({ length: count }, (_, i) => ({
        id: `history-${i}`,
        rowId: i + 1,
        role: i % 2 ? ('assistant' as const) : ('user' as const),
        parts: []
      }))
    vi.mocked(openBotCanonicalChat).mockImplementation(async () => {
      if (status === 'miss') {
        return null
      }
      await host.openSession('shared', { refreshInPlace: true })

      return { registryId: 'shared', openedId: 'shared' }
    })
    const confirmed = ['idle', 'seen', 'socket'].includes(status)
    if (confirmed) {
      requestProfile.mockImplementation(async (_route, method) =>
        method === 'profiles.list' ? { profiles: [active(sampled)] } : { sessions: [] }
      )
    } else if (status !== 'working') {
      requestProfile.mockRejectedValue(new Error('session.active_list not supported'))
    } else {
      requestProfile.mockResolvedValue({ sessions: [{ id: 'shared', status }] })
    }
    try {
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      $messages.set(transcript(status === 'early' ? 4 : 2))
      $lastRoster.set([active(2)])
      trackInboundActivity($lastRoster.get())
      if (status === 'socket') {
        publish(true)
      }
      if (status === 'split') {
        const prompt = { ...active(3), canonical_session: snapshot(3, sampled).canonical_session }
        await act(async () => trackInboundActivity([prompt]))
        expect($sessionResumeRequest.get()?.sessionId).toBe('shared')
        $messages.set(transcript(3))
        $sessionResumeRequest.set(null)
        vi.mocked(openBotCanonicalChat).mockClear()
      }
      if (status === 'retry') {
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
        await act(async () => trackInboundActivity([active(sampled)]))
        await vi.advanceTimersByTimeAsync(DEFAULT_SESSION_HYDRATION_TIMEOUT_MS)
        $sessionResumeRequest.set(null)
        vi.mocked(openBotCanonicalChat).mockClear()
      }
      await act(async () => trackInboundActivity([active(sampled)]))
      const seen = ['paint', 'seen', 'split', 'early', 'retry'].includes(status)
      if (seen || ['late', 'idle', 'partial'].includes(status)) {
        expect($sessionResumeRequest.get()?.sessionId).toBe('shared')
        $messages.set(transcript(status === 'late' || status === 'idle' ? 2 : 4))
      }
      await act(async () => trackInboundActivity([active(sampled)]))
      $selectedStoredSessionId.set(null)
      $messages.set(transcript(sampled))
      if (status === 'socket') {
        publish(false)
      } else {
        expect(openBotCanonicalChat).toHaveBeenCalledTimes(status === 'working' ? 0 : 1)
      }
      const recover = (count: number) =>
        requestProfile.mockImplementation(async (_route: unknown, method: string) =>
          method === 'profiles.list' ? { profiles: [active(count)] } : { sessions: [] }
        )
      recover(sampled)
      await act(async () => trackInboundActivity([active(sampled)]))
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(seen ? 0 : 1)
      markAllSessionsRead()
      recover(sampled + 2)
      await act(async () => trackInboundActivity([active(sampled + 2)]))
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      vi.useRealTimers()
      $sessionResumeRequest.set(null)
      $messages.set([])
      vi.mocked(openBotCanonicalChat).mockReset()
      dispose()
    }
  })

  it('does not deliver a split snapshot if the newer count belongs to a running turn', async () => {
    const { dispose, trackInboundActivity } = await liveStudio()
    try {
      const before = [snapshot(2)]
      trackInboundActivity(before)
      requestProfile
        .mockResolvedValueOnce({ profiles: [snapshot(3)] })
        .mockResolvedValueOnce({ sessions: [] })
        .mockResolvedValueOnce({ profiles: [snapshot(5)] })
        .mockResolvedValueOnce({ sessions: [{ id: 'shared', status: 'working' }] })
      const working = await hydrateStudio()
      trackInboundActivity(working)
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
      requestProfile.mockImplementation(async (_route, method) =>
        method === 'profiles.list' ? { profiles: [snapshot(6)] } : { sessions: [] }
      )
      const idle = await hydrateStudio()
      trackInboundActivity(idle)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      markAllSessionsRead()
      requestProfile.mockClear()
      trackInboundActivity(await hydrateStudio())
      expect(requestProfile.mock.calls.filter(([, method]) => method === 'profiles.list')).toHaveLength(1)
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it('waits for the active owner to confirm a timestamp-only reply after switching gateways', async () => {
    const { dispose, trackInboundActivity } = await liveStudio()
    const active = { ...peer(2), remoteSource: false }
    try {
      trackInboundActivity([peer(1)])
      trackInboundActivity([{ ...peer(2), remoteTurn: 'working' }])
      $lastRoster.set([active])
      for (const status of ['working', 'waiting', 'unknown', 'idle']) {
        requestProfile.mockResolvedValue({ sessions: [{ id: 'shared', status }] })
        await act(async () => trackInboundActivity([active]))
        expect.soft($unreadFinishedSessionIds.get(), status).toHaveLength(status === 'idle' ? 1 : 0)
      }
      markAllSessionsRead()
      trackInboundActivity([active])
      trackInboundActivity([peer(2)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it.each(['disabled', 'offline'])('ignores an outstanding idle check after the owner goes %s', async state => {
    const { dispose, trackInboundActivity, unbind } = await liveStudio()
    try {
      const active = { ...peer(2), remoteSource: false }
      trackInboundActivity([peer(1)])
      trackInboundActivity([{ ...peer(2), remoteTurn: 'working' }])
      requestProfile.mockResolvedValue({ sessions: [] })
      await act(async () => {
        trackInboundActivity([active])
        if (state === 'disabled') {
          unbind()
        } else {
          trackInboundActivity([{ ...peer(2), sourceReachable: false }])
        }
      })
      expect($unreadFinishedSessionIds.get()).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it.each([
    { count: 4, timeout: false },
    { count: 6, timeout: false },
    { count: 4, timeout: true },
    { count: 6, timeout: true }
  ])('only marks later replies after leaving ($count, timeout: $timeout)', async ({ count, timeout }) => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    try {
      $lastRoster.set([snapshot(2)])
      trackInboundActivity($lastRoster.get())
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      publish(true)
      trackInboundActivity([{ ...snapshot(3), remoteTurn: 'working' }])
      requestProfile.mockResolvedValue({ profiles: [snapshot(4)] })
      if (timeout) {
        requestProfile.mockRejectedValueOnce(new Error('profiles.list timed out'))
      }
      await act(async () => {
        publish(false)
        $selectedStoredSessionId.set(null)
        trackInboundActivity([snapshot(count)])
      })
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(count === 4 ? 0 : 1)
      trackInboundActivity([snapshot(6)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each(['before', 'during', 'after', 'timeout', 'snapshot'])('keeps a watched reply read (%s)', async order => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const push = (bot: RosterRow) => {
      $lastRoster.set([bot])
      trackInboundActivity([bot])
    }
    const workingPoll = async () => {
      requestProfile.mockResolvedValueOnce({ profiles: [peer(2)] })
      requestProfile.mockResolvedValueOnce({ sessions: [{ session_key: 'shared', status: 'working' }] })

      return (await hydrateStudio())[0]!
    }
    try {
      push(peer(1))
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      publish(true)
      push(await workingPoll())
      const pending = await workingPoll()
      if (order === 'snapshot') {
        requestProfile.mockRejectedValueOnce(new Error('profiles.list timed out'))
      } else {
        requestProfile.mockResolvedValueOnce({ profiles: [peer(2)] })
        if (order === 'timeout') {
          requestProfile.mockRejectedValueOnce(new Error('session.active_list timed out'))
        } else {
          requestProfile.mockResolvedValueOnce({ sessions: [] })
        }
      }
      if (order === 'before') {
        push(pending)
      }
      await act(async () => {
        publish(false)
        $selectedStoredSessionId.set(null)
        if (order === 'during' || order === 'timeout' || order === 'snapshot') {
          push(pending)
        }
      })
      if (order === 'after') {
        push(pending)
      }
      push(peer(2))
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(0)
      // A new turn can carry the very same timestamp on an older gateway.
      push(await workingPoll())
      push(peer(2))
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each(['draft', 'missing', 'delayed', 'fresh'])('routes a live finish after a %s snapshot', async source => {
    const { dispose, openRosterBot: open, publish, trackInboundActivity } = await liveStudio()
    const bot = source === 'missing' ? peer(1) : { ...peer(1), canonical_session: null }
    try {
      $lastRoster.set([bot])
      trackInboundActivity([bot])
      if (source !== 'missing') {
        requestProfile.mockResolvedValue({ profiles: [bot] })
        const pending = await hydrateStudio()
        vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
        expect(await open(bot)).toBe(true)
        $openBotChat.set(null)
        if (source === 'draft') {
          $lastRoster.set([{ ...bot, retained: true }])
        } else {
          $lastRoster.set(source === 'fresh' ? await hydrateStudio() : pending)
        }
      } else {
        $lastRoster.set([{ ...bot, canonical_session: undefined }])
      }
      trackInboundActivity($lastRoster.get())
      publish(true)
      publish(false)
      if (source === 'fresh') {
        expect($unreadFinishedSessionIds.get()).toEqual(['shared'])

        return
      }
      expect.soft($unreadFinishedSessionIds.get()).toHaveLength(1)
      expect.soft($unreadFinishedSessionIds.get()).not.toContain('shared')
      trackInboundActivity([peer(2)])
      expect($unreadFinishedMarkers.get().research).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each([false, true])('keeps running work on its active gateway (idle twin: %s)', async twin => {
    const { publishSessionState, recordSessionEventScope, setSessionStalled } = await import('@/store/session-states')
    const { $subagentsBySession } = await import('@/store/subagents')
    const { $backgroundStatusBySession } = await import('@/store/composer-status')
    const { dispose, publish } = await liveStudio()
    const active = { ...peer(1), remoteSource: false }
    $lastRoster.set([active])
    if (twin) {
      const { createClientSessionState } = await import('@/lib/chat-runtime')
      recordSessionEventScope({ connectionId: 'peer', profile: 'research', session_id: 'rt-twin' })
      publishSessionState('rt-twin', createClientSessionState('shared'))
    }
    const row = renderRow(active)
    try {
      act(() => {
        publish(true)
        setSessionStalled('shared', true)
      })
      expect.soft(within(row).getByRole('status').getAttribute('title')).toBe('Session running')
      act(() => {
        publish(false)
        $subagentsBySession.set({
          'rt-studio': [
            {
              id: 'child',
              parentId: null,
              goal: 'Check the roster',
              status: 'running',
              taskCount: 1,
              taskIndex: 0,
              startedAt: 1,
              updatedAt: 2,
              filesRead: [],
              filesWritten: [],
              stream: []
            }
          ]
        })
      })
      expect.soft(within(row).getByRole('status').getAttribute('aria-label')).toBe('Background task running')
      const tasks = $subagentsBySession.get()['rt-studio']!
      const process = { id: 'one', title: 'Check', state: 'running', type: 'background' } as const
      act(() => {
        $subagentsBySession.set({})
        $backgroundStatusBySession.set({ 'rt-studio': [process] })
      })
      expect.soft(within(row).getByRole('status').getAttribute('aria-label')).toBe('Background task running')
      act(() => {
        $subagentsBySession.set(twin ? { 'rt-twin': tasks } : {})
        $backgroundStatusBySession.set(twin ? { 'rt-twin': [process] } : {})
      })
      expect(within(row).getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
    } finally {
      act(() => {
        $backgroundStatusBySession.set({})
        $subagentsBySession.set({})
        dispose()
      })
    }
  })

  it.each(['live', 'poll'])('counts one Studio reply with a same-id local row (%s first)', async first => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const local = { name: 'research', connectionId: 'local', canonical_session: { id: 'shared' } }
    const remote = (at: number) => ({
      ...peer(at),
      canonical_session: { id: 'root', resolved_id: 'shared', last_active: at }
    })
    const props = { onDelete: noop, onEdit: noop, onGroup: noop, onNewSection: noop }
    const rows = render(
      <>
        <BotRow {...props} bot={local} />
        <BotRow {...props} bot={remote(2)} />
      </>
    )
    const statuses = () =>
      [...rows.container.querySelectorAll('[data-roster-key]')].map(row =>
        row.querySelector('[role=status]')?.getAttribute('aria-label')
      )
    try {
      act(() => {
        $lastRoster.set([local, remote(1)])
        trackInboundActivity($lastRoster.get())
        publish(true)
      })
      expect.soft(statuses()[0]).toBeUndefined()
      const finish = () => publish(false)
      const poll = () => trackInboundActivity([local, remote(2)])
      act(first === 'live' ? finish : poll)
      act(first === 'live' ? poll : finish)
      expect.soft(statuses()).toEqual([undefined, 'Finished — unread'])
      expect($unreadFinishedMarkers.get().research).toHaveLength(1)
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      rows.unmount()
      dispose()
    }
  })

  it('keeps an unread reply with its gateway across a transient reset and a same-id local open', async () => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    const local = { name: 'research', connectionId: 'local', canonical_session: { id: 'shared' } }
    const props = { onDelete: noop, onEdit: noop, onGroup: noop, onNewSection: noop }
    const rows = render(
      <>
        <BotRow {...props} bot={local} />
        <BotRow {...props} bot={peer(2)} />
      </>
    )
    const unread = (key: string) =>
      within(rows.container.querySelector<HTMLElement>(`[data-roster-key="${key}"]`)!).queryByRole('status', {
        name: 'Finished — unread'
      })
    try {
      act(() => {
        actions.trackInboundActivity([peer(1)])
        actions.trackInboundActivity([peer(2)])
      })
      expect(unread('studio::research')).toBeTruthy()
      expect(unread('local::research')).toBeNull()
      act(() => $unreadFinishedSessionIds.set([]))
      expect(unread('studio::research')).toBeTruthy()
      expect(unread('local::research')).toBeNull()
      await act(async () => {
        expect(await actions.openRosterBot(local)).toBe(true)
      })
      expect(unread('studio::research')).toBeTruthy()
      await act(async () => {
        expect(await actions.openRosterBot(peer(2))).toBe(true)
      })
      expect(unread('studio::research')).toBeNull()
      expect($unreadFinishedMarkers.get().research).toBeUndefined()
    } finally {
      rows.unmount()
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it('keeps the local unread when the same stored id opens on Studio, including direct tab focus', async () => {
    const { bindRosterReads, trackInboundActivity } = await vi.importActual<typeof RosterActions>('./roster-actions')
    const unbind = bindRosterReads()
    const local = (ts: number) => ({ ...peer(ts), route: undefined, remoteSource: false, connectionId: 'local' })
    const route = peer(2).route!
    const navigate = vi.fn()
    try {
      trackInboundActivity([local(1), peer(1)])
      trackInboundActivity([local(2), peer(2)])
      $lastRoster.set([local(2), peer(2)])
      openSession('shared', navigate, 'main', { workspaceMode: 'bots', ownerRoute: route })
      expect(navigate).toHaveBeenCalled()
      setSessionOwnerHint('shared', route)
      $selectedStoredSessionId.set('shared')
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      const localRow = renderRow(local(2))
      expect(within(localRow).getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
      const compressed = { ...peer(3), canonical_session: { id: 'root', resolved_id: 'shared', last_active: 3 } }
      act(() => {
        $selectedStoredSessionId.set(null)
        trackInboundActivity([local(2), compressed])
        $lastRoster.set([local(2), compressed])
      })
      expect($unreadFinishedSessionIds.get()).toHaveLength(2)
      act(() => $selectedStoredSessionId.set('shared'))
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      expect(within(localRow).getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
    } finally {
      unbind()
      act(() => {
        $lastRoster.set([])
        $selectedStoredSessionId.set(null)
        forgetSessionOwnerHintsForSession('shared')
        rosterWatermarks.clear()
        $unreadFinishedSessionIds.set([])
        $unreadFinishedMarkers.set({})
      })
    }
  })

  it.each(['live', 'poll'])('counts one unread across compression until the new tip opens (%s first)', async first => {
    const { dispose, openRosterBot: open, publish, trackInboundActivity } = await liveStudio()
    const moved = (last_active: number, resolved_id: string) => ({
      ...peer(last_active),
      canonical_session: { id: 'root', resolved_id, last_active }
    })
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'root', openedId: 'b' })
    try {
      const before = moved(1, 'shared')
      const after = moved(3, 'b')
      $lastRoster.set([before])
      trackInboundActivity([before])
      if (first === 'live') {
        requestProfile.mockResolvedValue({ profiles: [before], sessions: [] })
        const pending = await hydrateStudio()
        publish(true)
        publish(true, 'a')
        $lastRoster.set(pending)
        publish(false, 'b')
        expect.soft($unreadFinishedSessionIds.get()).toHaveLength(1)
        expect.soft($unreadFinishedSessionIds.get()).not.toContain('b')
      } else {
        publish(true)
        publish(true, 'a')
        trackInboundActivity([moved(2, 'a')])
      }
      $lastRoster.set([after])
      trackInboundActivity([after])
      if (first === 'poll') {
        const initial = $unreadFinishedSessionIds.get()
        expect(initial).toHaveLength(1)
        publish(false, 'b')
        expect($unreadFinishedSessionIds.get()).toEqual(initial)
      }
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      const row = renderRow(after)
      expect(within(row).getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
      await act(async () => {
        expect(await open(after)).toBe(true)
        $sessions.set([])
      })
      expect($unreadFinishedSessionIds.get()).toEqual([])
      expect($unreadFinishedMarkers.get().research).toBeUndefined()
    } finally {
      act(dispose)
    }
  })

  it('does not acknowledge an off-screen reply during an automatic chat refresh', async () => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [peer(3)] })
    try {
      setSessionOwnerHint('shared', peer(2).route!)
      $selectedStoredSessionId.set('shared')
      actions.trackInboundActivity([peer(1)])
      actions.trackInboundActivity([peer(2)])
      $selectedStoredSessionId.set(null)
      await vi.waitFor(() => expect(openBotCanonicalChat).toHaveBeenCalled())
      actions.trackInboundActivity([peer(3)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      $selectedStoredSessionId.set(null)
      forgetSessionOwnerHintsForSession('shared')
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it.each([true, false])('removes only the deleted owner’s markers (metadata available: %s)', async available => {
    const { trackInboundActivity } = await vi.importActual<typeof RosterActions>('./roster-actions')
    try {
      markSessionUnreadFinished('shared', 'research')
      markSessionUnreadFinished('shared', 'research', 'other')
      const kept = $unreadFinishedMarkers.get().research
      trackInboundActivity([peer(1)])
      trackInboundActivity([peer(2)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(3)
      await deleteBot(available ? peer(2) : { ...peer(2), canonical_session: undefined })
      expect($unreadFinishedMarkers.get().research).toEqual(kept)
      expect($unreadFinishedSessionIds.get()).toEqual(kept)
    } finally {
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it('keeps Mark all as read effective on hidden chats after a refresh', async () => {
    const { trackInboundActivity } = await vi.importActual<typeof RosterActions>('./roster-actions')
    try {
      trackInboundActivity([peer(1)])
      trackInboundActivity([peer(2)])
      const row = renderRow(peer(2))
      expect(within(row).getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
      act(() => {
        $unreadFinishedSessionIds.set([])
        $sessions.set([])
      })
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
      act(markAllSessionsRead)
      trackInboundActivity([peer(2)])
      expect(within(row).queryByRole('status', { name: 'Finished — unread' })).toBeNull()
      expect($unreadFinishedMarkers.get().research).toBeUndefined()
    } finally {
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it.each(['research', 'alias'])('keeps an active read when returning to the inactive %s row', async name => {
    const { dispose, openRosterBot: open, trackInboundActivity } = await liveStudio()
    const active = { ...snapshot(2), remoteSource: false }
    const inactive = (count: number) => ({ ...snapshot(count), name, route: { ...active.route!, profile: name } })
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [snapshot(4)] })
    try {
      trackInboundActivity([inactive(2)])
      $lastRoster.set([active])
      trackInboundActivity([active])
      expect(await open(active)).toBe(true)
      $openBotChat.set(null)
      trackInboundActivity([inactive(4)])
      expect($unreadFinishedSessionIds.get()).toEqual([])
      trackInboundActivity([inactive(6)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each(['draft', 'discovery'])('waits for the first active reply from another window (%s)', async baseline => {
    const { dispose, trackInboundActivity } = await liveStudio()
    const active = (count: number) => ({ ...snapshot(count), remoteSource: false })
    let status = 'working'
    requestProfile.mockImplementation(async (_route, method) =>
      method === 'profiles.list' ? { profiles: [active(2)] } : { sessions: [{ id: 'shared', status }] }
    )
    try {
      if (baseline === 'draft') {
        trackInboundActivity([{ ...active(0), canonical_session: null }])
      }
      await act(async () => trackInboundActivity([active(baseline === 'draft' ? 1 : 2)]))
      expect($unreadFinishedSessionIds.get()).toEqual([])
      status = 'idle'
      await act(async () => trackInboundActivity([active(2)]))
      expect($unreadFinishedSessionIds.get()).toHaveLength(baseline === 'draft' ? 1 : 0)
    } finally {
      dispose()
    }
  })

  it.each([3, 4])('acknowledges only the messages available at open (read through %i)', async count => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    const running = { ...snapshot(3, 2), remoteTurn: 'working' as const }
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [snapshot(count, 2)] })
    try {
      actions.trackInboundActivity([snapshot(2, 2)])
      actions.trackInboundActivity([running])
      expect(await actions.openRosterBot(running)).toBe(true)
      actions.trackInboundActivity([snapshot(4, 2)])
      expect($unreadFinishedMarkers.get().research ?? []).toHaveLength(count === 3 ? 1 : 0)
    } finally {
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it.each(['working', 'waiting', 'unknown', 'idle'])('preserves unfinished no-count turns at open (%s)', async turn => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockImplementation(async (_route, method) => {
      if (method === 'profiles.list') {
        return { profiles: [peer(2)] }
      }

      return turn === 'unknown' ? {} : { sessions: [{ session_key: 'shared', status: turn }] }
    })
    try {
      actions.trackInboundActivity([peer(2)])
      if (turn === 'unknown' || turn === 'idle') {
        actions.trackInboundActivity([{ ...peer(2), remoteTurn: 'working' }])
      }
      expect(await actions.openRosterBot(peer(2))).toBe(true)
      actions.trackInboundActivity([peer(2)])
      expect($unreadFinishedMarkers.get().research ?? []).toHaveLength(turn === 'idle' ? 0 : 1)
    } finally {
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it.each(['working', undefined] as const)('does not re-light a reply read between polls (last turn: %s)', async turn => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [peer(3)], sessions: [] })
    const running = { ...peer(2), remoteTurn: turn }
    try {
      actions.trackInboundActivity([peer(1)])
      actions.trackInboundActivity([running])
      expect(await actions.openRosterBot(running)).toBe(true)
      actions.trackInboundActivity([peer(3)])
      expect($unreadFinishedMarkers.get().research).toBeUndefined()
      actions.trackInboundActivity([peer(4)])
      expect($unreadFinishedMarkers.get().research).toHaveLength(1)
    } finally {
      rosterWatermarks.clear()
      $unreadFinishedSessionIds.set([])
      $unreadFinishedMarkers.set({})
    }
  })

  it('marks a turn in a Bot Chat of this machine that nobody opened: running, needs you, then unread', async () => {
    const { dispose, trackInboundActivity } = await liveStudio()
    const own = (count: number): RosterRow => ({ ...snapshot(count), remoteSource: false })
    const poll = async (bot: RosterRow, status?: string) => {
      requestProfile.mockImplementation(async (_route: unknown, method: string) =>
        method === 'session.active_list'
          ? { sessions: status ? [{ session_key: 'shared', status }] : [] }
          : { profiles: [bot] }
      )
      await act(async () => {
        $lastRoster.set([bot])
        trackInboundActivity([bot])
      })
    }
    try {
      await poll(own(2))
      renderRow(own(2))
      expect(screen.queryByRole('status')).toBeNull()
      await poll(own(3), 'working')
      expect(screen.getByRole('status', { name: 'Session running' })).toBeTruthy()
      await poll(own(3), 'waiting')
      expect(screen.getByRole('status', { name: 'Needs your input' })).toBeTruthy()
      await poll(own(4))
      expect(screen.getByRole('status', { name: 'Finished — unread' })).toBeTruthy()
    } finally {
      dispose()
    }
  })

  describe('what an agent card may say of a hidden Bot Chat of this machine', () => {
    const card = { connectionId: 'studio', connectionKind: 'remote', gateway: 'Studio', label: 'Research', profile: 'research' }
    const own = (count: number): RosterRow => ({ ...snapshot(count), remoteSource: false })

    async function hiddenChat() {
      const { useAgentBotChat } = await import('@/app/chat/sidebar/simplified-bot-chat-row')
      const { $pluginRecords } = await import('@/contrib/plugins-store')
      const studio = await liveStudio()
      let active: string | undefined
      let state = ''
      const Card = () => ((state = useAgentBotChat(card as never).state), null)

      $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
      requestProfile.mockImplementation(async (_route: unknown, method: string) =>
        method === 'session.active_list'
          ? { sessions: active ? [{ session_key: 'shared', status: active }] : [] }
          : { profiles: $lastRoster.get() }
      )
      render(<Card />)

      return {
        ...studio,
        asked: () => requestProfile.mock.calls.filter(([, method]) => method === 'session.active_list').length,
        lastStored: (role: 'assistant' | 'user', content = 'text', display_kind?: string) =>
          studio.latest.mockResolvedValue({
            messages: [{ content, display_kind, role, row_id: 9, session_id: 'shared' }],
            pagination: { order: 'latest' },
            session_id: 'shared'
          } as never),
        poll: async (count: number, status?: string, chat = {}) => {
          active = status
          const bot = own(count)
          bot.canonical_session = { ...bot.canonical_session, ...chat }
          await act(async () => {
            $lastRoster.set([bot])
            studio.trackInboundActivity([bot])
          })
        },
        state: () => state,
        dispose() {
          studio.dispose()
          $connection.set(null)
          $pluginRecords.set({})
          setGatewayState('idle')
        }
      }
    }

    it('says nothing of an approval pending since before a reload, and asks no gateway for it', async () => {
      const chat = await hiddenChat()
      try {
        // The gateway stores the tool call before running it, so that is what waits for approval.
        chat.latest.mockResolvedValue({
          messages: [{ content: 'text', role: 'assistant', row_id: 9, session_id: 'shared', tool_calls: [{}] }],
          pagination: { order: 'latest' },
          session_id: 'shared'
        } as never)
        await chat.poll(4, 'waiting', { last_read_at: 1, unread: true })
        await chat.poll(4, 'waiting', { last_active: 9, last_read_at: 1, unread: true })
        expect(chat.state()).toBe('idle')
        expect(chat.asked()).toBe(0)
        // The answer lands: the count moves, the gateway is asked, and the reply is there.
        chat.lastStored('assistant')
        await chat.poll(6, undefined, { last_active: 10, last_read_at: 1, unread: true })
        expect(chat.state()).toBe('unread')
      } finally {
        chat.dispose()
      }
    })

    it('says unread only for a turn that left a reply, and keeps an earlier unread one', async () => {
      const chat = await hiddenChat()
      try {
        await chat.poll(2)
        chat.lastStored('user')
        await chat.poll(3, 'working')
        await chat.poll(3)
        expect(chat.state()).toBe('idle')
        // Nor is a tool call without text, or the gateway's own line for a turn stopped before any output.
        chat.lastStored('assistant', '')
        await chat.poll(4)
        expect(chat.state()).toBe('idle')
        chat.lastStored('assistant', 'Your request was not processed.', 'failed_turn')
        await chat.poll(5)
        expect(chat.state()).toBe('idle')
        chat.lastStored('assistant')
        await chat.poll(7)
        expect(chat.state()).toBe('unread')
        chat.lastStored('user')
        await chat.poll(8)
        expect(chat.state()).toBe('unread')
      } finally {
        chat.dispose()
      }
    })

    it('drops working and running when the machine is lost, on the card and the Bots row, until a fresh answer', async () => {
      const chat = await hiddenChat()
      try {
        act(() => setGatewayState('open'))
        // The window moved to this machine without its gateway state changing.
        act(() => $connection.set({ connectionId: 'studio', mode: 'remote' } as HermesConnection))
        await chat.poll(2)
        renderRow(own(2))
        await chat.poll(3, 'working')
        expect(chat.state()).toBe('working')
        act(() => setGatewayState('closed'))
        expect(chat.state()).toBe('idle')
        expect(screen.queryByRole('status')).toBeNull()
        act(() => setGatewayState('open'))
        expect(chat.state()).toBe('idle')
        await chat.poll(3, 'working')
        expect(chat.state()).toBe('working')

        // The same for a turn this window's own live feed reported.
        await chat.poll(3)
        act(() => chat.publish(true))
        expect(chat.state()).toBe('working')
        act(() => setGatewayState('closed'))
        expect(chat.state()).toBe('idle')
        expect(screen.queryByRole('status', { name: 'Session running' })).toBeNull()
      } finally {
        chat.dispose()
      }
    })
  })

  it('does not call an unknown chat a draft or preview the newest unrelated session', () => {
    const bot: RosterRow = {
      connectionId: 'studio',
      name: 'research',
      remoteSource: true,
      last_session: { id: 'side', preview: 'Side conversation' }
    }
    const { rerender } = render(<BotRow bot={bot} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />)

    expect(screen.queryByTitle(/nothing sent yet/i)).toBeNull()
    expect(screen.queryByText('Side conversation')).toBeNull()
    rerender(
      <BotRow
        bot={{ ...bot, canonical_session: null, sourceReachable: true }}
        onDelete={noop}
        onEdit={noop}
        onGroup={noop}
        onNewSection={noop}
      />
    )
    expect(screen.getByTitle(/nothing sent yet/i)).toBeTruthy()
    rerender(
      <BotRow
        bot={{
          ...bot,
          retained: true,
          sourceReachable: false,
          canonical_session: { id: 'old' },
          remoteTurn: 'working'
        }}
        onDelete={noop}
        onEdit={noop}
        onGroup={noop}
        onNewSection={noop}
      />
    )
    expect(screen.queryByRole('status', { name: 'Session running' })).toBeNull()
    expect(screen.queryByTitle(/nothing sent yet/i)).toBeNull()
  })
})

describe('group-turn presence', () => {
  it('updates only the exact member face and clears it when the room stops', () => {
    const local: RosterRow = { name: 'default', connectionId: 'local' }
    const remote: RosterRow = { name: 'default', connectionId: 'remote', remoteSource: true }

    const { container } = render(
      <>
        {[local, remote].map(bot => (
          <BotRow bot={bot} key={bot.connectionId} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />
        ))}
      </>
    )

    const moods = () => [...container.querySelectorAll('[data-hb-mood]')].map(el => el.getAttribute('data-hb-mood'))
    act(() => $groupChats.set({ Room: { log: [], watermarks: {}, running: true, turn: remote } }))
    expect(moods()).toEqual(['idle', 'think'])
    act(() => $groupChats.set({ Room: { log: [], watermarks: {}, running: true, turn: local } }))
    expect(moods()).toEqual(['think', 'idle'])
    act(() => $groupChats.set({}))
    expect(moods()).toEqual(['idle', 'idle'])
  })
})

describe('pre-warm is hover-scoped, never roster-wide', () => {
  it('warms nothing on paint and exactly the hovered bot on pointer entry', async () => {
    const row = renderRow({ name: 'alpha' } as RosterRow)

    expect(warmProfile).not.toHaveBeenCalled()

    fireEvent.pointerEnter(row)

    expect(warmProfile.mock.calls).toEqual([['alpha']])
    expect(warmAgent).not.toHaveBeenCalled()
  })

  it('pre-dials a source-scoped row on its own source', async () => {
    const row = renderRow({
      connectionId: 'work',
      connectionLabel: 'Work',
      name: 'research',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow)

    fireEvent.pointerEnter(row)

    expect(warmAgent.mock.calls).toEqual([['work', 'research']])
    expect(warmProfile).not.toHaveBeenCalled()
  })
})

describe('the row delegates the open and claims no activation authority', () => {
  it('hands a remote Connections row to openRosterBot without activating it', async () => {
    const bot = {
      connectionId: 'work',
      connectionLabel: 'Work',
      name: 'research',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow

    fireEvent.click(renderRow(bot))

    expect(ensureAgent).not.toHaveBeenCalled()
    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'in-place' }]])
  })

  it.each([{ metaKey: true }, { ctrlKey: true }])('modifier click %j opens the Bot Chat as a stacked tab', modifiers => {
    const bot = { connectionId: 'local', name: 'research' } as RosterRow

    fireEvent.click(renderRow(bot), modifiers)

    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'tab' }]])
  })
})

describe('the menu opens the same forever-chat a row click does', () => {
  it('opens the canonical chat', async () => {
    const bot = { name: 'alpha' } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    fireEvent.click(await screen.findByRole('menuitem', { name: translateBotsIn('en')('bot.openBotChat') }))

    expect(openRosterBot.mock.calls).toEqual([[bot]])
  })

  it('"Open Bot Chat in new tab" stacks it beside the current chat', async () => {
    const bot = { name: 'alpha' } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    fireEvent.click(await screen.findByRole('menuitem', { name: translateBotsIn('en')('bot.openBotChatInNewTab') }))

    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'tab' }]])
  })
})

describe('context-menu mutations hydrate the alias first', () => {
  it('reads the backend row before toggling pin, and writes to the alias target', async () => {
    // A non-identity alias (Desktop calls it `worker`, the backend calls it
    // `backend-worker`) must have its CURRENT state hydrated from its own
    // source before the toggle — flipping a locally-assumed value would
    // fight whatever the backend actually holds.
    const bot = {
      connectionId: 'remote-a',
      name: 'worker',
      remoteSource: true,
      route: { connectionId: 'remote-a', mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
      sourceScoped: true
    } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    // The label reads from LOCAL meta (unpinned here); the toggle reads from
    // the hydrated backend row, which says pinned. That divergence is the
    // point — an alias whose state lives elsewhere must not be flipped
    // against a locally-assumed value.
    fireEvent.click(await screen.findByText('Pin to top'))
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )

    expect(ensureBotMetadata).toHaveBeenCalledWith(bot)

    const [route, , params] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!

    expect(route.profile).toBe('worker')
    expect(params).toMatchObject({ name: 'backend-worker', ui_meta: { 'hermes-bots': { pinned: false } } })
  })
})

describe('Screen auto-open menu switch shares toggleBotScreenAutoOpen with Redesign', () => {
  const aliasBot = {
    connectionId: 'remote-a',
    name: 'worker',
    remoteSource: true,
    route: { connectionId: 'remote-a', mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
    sourceScoped: true
  } as RosterRow

  it('delegates to toggleBotScreenAutoOpen, persists screenAutoOpen on and off, and shows the matching toasts', async () => {
    const t = translateBotsIn('en')
    ensureBotMetadata.mockResolvedValueOnce({ screenAutoOpen: false, title: 'Worker Bot' })

    const row = renderRow(aliasBot)
    fireEvent.contextMenu(row)

    const enableItem = await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') })
    expect(enableItem.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(enableItem)

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )
    expect($botMeta.get()[botMetaKey(aliasBot)]?.screenAutoOpen).toBe(true)
    const [, , enableParams] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!
    expect(enableParams).toMatchObject({ name: 'backend-worker', ui_meta: { 'hermes-bots': { screenAutoOpen: true } } })
    expect(notify).toHaveBeenCalledExactlyOnceWith({
      kind: 'info',
      message: t('screen.autoOpenOnToast', 'Worker Bot')
    })

    toggleBotScreenAutoOpen.mockClear()
    notify.mockClear()
    requestProfile.mockClear()
    ensureBotMetadata.mockResolvedValueOnce({ screenAutoOpen: true, title: 'Worker Bot' })

    fireEvent.contextMenu(row)

    const disableItem = await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') })
    expect(disableItem.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(disableItem)

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )
    expect($botMeta.get()[botMetaKey(aliasBot)]?.screenAutoOpen).toBe(false)
    const [, , disableParams] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!
    expect(disableParams).toMatchObject({
      name: 'backend-worker',
      ui_meta: { 'hermes-bots': { screenAutoOpen: false } }
    })
    expect(notify).toHaveBeenCalledExactlyOnceWith({
      kind: 'info',
      message: t('screen.autoOpenOffToast', 'Worker Bot')
    })
  })

  it('surfaces metadata load errors without persisting when ensureBotMetadata rejects', async () => {
    const t = translateBotsIn('en')
    const failure = new Error('gateway offline')
    ensureBotMetadata.mockRejectedValueOnce(failure)

    fireEvent.contextMenu(renderRow(aliasBot))
    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') }))

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    expect(notifyError).toHaveBeenCalledExactlyOnceWith(failure, t('bot.metadataLoadFailed'))
    expect(notify).not.toHaveBeenCalled()
    expect($botMeta.get()[botMetaKey(aliasBot)]).toBeUndefined()
    expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(false)
  })
})

describe('age label reflects the last worker run, not only the last conversation (#105874)', () => {
  const nowSec = () => Date.now() / 1000

  it('shows the worker-run age for a delegate-only bot whose worker is past the liveness window', () => {
    // A specialist driven only via delegate_task: its newest human conversation is 11 days old,
    // but it ran a `tool`/`kanban` worker 2h ago (well past the 150s liveness window). The label
    // must read "2h", not "11d" — the busiest bot in the system used to read as the most idle.
    renderRow({
      name: 'auswerter',
      last_session: { last_active: nowSec() - 11 * 86400 },
      worker_session: { last_active: nowSec() - 2 * 3600 }
    } as RosterRow)

    expect(screen.getByText('2h')).toBeTruthy()
    expect(screen.queryByText('11d')).toBeNull()
  })

  it('falls back to conversation age when there is no worker session', () => {
    // worker_session can be absent (None past the 20-row window); the max degrades to the chat age.
    renderRow({
      name: 'chatty',
      last_session: { last_active: nowSec() - 3 * 86400 }
    } as RosterRow)

    expect(screen.getByText('3d')).toBeTruthy()
  })
})

it('offers Disband for a Desktop-run group chat, matching its header action', async () => {
  const onDisband = vi.fn()
  const members = [{ name: 'builder' }]
  render(<GroupRow active={false} group="Local team" members={members} needsYou={false}
    onDisband={onDisband} onNewSection={noop} onOpen={noop} />)
  fireEvent.contextMenu(screen.getByRole('button', { name: /Local team,/ }))
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Disband' }))
  expect(onDisband).toHaveBeenCalledExactlyOnceWith({ name: 'Local team', members })
})
