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

import { openSession } from '@/app/open-session'
import {
  $selectedStoredSessionId,
  $sessions,
  $unreadFinishedSessionIds,
  forgetSessionOwnerHintsForSession,
  markAllSessionsRead,
  setSessionOwnerHint
} from '@/store/session'
import { $unreadFinishedMarkers, markSessionUnreadFinished } from '@/store/session-unread'

import { BotRow, GroupRow } from './bot-row'
import { $openBotChat, rosterWatermarks } from './bot-state'
import { openBotCanonicalChat } from './canonical-chat'
import { $botMeta, $lastRoster, botMetaKey } from './data'
import { $groupChats } from './group-chat'
import { translateBotsIn } from './i18n-test-helper'
import { deleteBot } from './profile-ops'
import { hydrateRemoteRoster } from './remote-roster'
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
    const unbind = actions.bindRosterReads()
    recordSessionEventScope({ connectionId: 'studio', profile: 'research', session_id: 'rt-studio' })

    return {
      ...actions,
      publish: (busy: boolean, id = 'shared') =>
        publishSessionState('rt-studio', { ...createClientSessionState(id), busy }),
      dispose() {
        unbind()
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

  it.each([4, 6])('only marks replies after a watched live finish when leaving before the idle poll (%i)', async count => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const snapshot = (message_count: number) => ({
      ...peer(1),
      canonical_session: { id: 'shared', last_active: 1, message_count }
    })
    try {
      $lastRoster.set([snapshot(2)])
      trackInboundActivity($lastRoster.get())
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      publish(true)
      trackInboundActivity([{ ...snapshot(3), remoteTurn: 'working' }])
      requestProfile.mockResolvedValue({ profiles: [snapshot(4)] })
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

  it.each(['before', 'during', 'after'])('does not replay an older working poll %s a watched read', async order => {
    const { dispose, publish, trackInboundActivity } = await liveStudio()
    const push = (bot: RosterRow) => {
      $lastRoster.set([bot])
      trackInboundActivity([bot])
    }
    const workingPoll = async () => {
      requestProfile.mockResolvedValueOnce({ profiles: [peer(2)] })
      requestProfile.mockResolvedValueOnce({ sessions: [{ session_key: 'shared', status: 'working' }] })

      return (await hydrateRemoteRoster([peer(1)], noop))[0]!
    }
    try {
      push(peer(1))
      setSessionOwnerHint('shared', peer(1).route!)
      $selectedStoredSessionId.set('shared')
      publish(true)
      push(await workingPoll())
      const pending = await workingPoll()
      requestProfile.mockResolvedValueOnce({ profiles: [peer(2)] })
      requestProfile.mockResolvedValueOnce({ sessions: [] })
      if (order === 'before') {
        push(pending)
      }
      await act(async () => {
        publish(false)
        $selectedStoredSessionId.set(null)
        if (order === 'during') {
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
        const pending = await hydrateRemoteRoster([peer(1)], noop)
        vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
        expect(await open(bot)).toBe(true)
        $openBotChat.set(null)
        if (source === 'draft') {
          $lastRoster.set([{ ...bot, retained: true }])
        } else {
          $lastRoster.set(source === 'fresh' ? await hydrateRemoteRoster([peer(1)], noop) : pending)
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
        const pending = await hydrateRemoteRoster([peer(1)], noop)
        publish(true)
        publish(true, 'a')
        $lastRoster.set(pending)
        publish(false, 'b')
        expect.soft($unreadFinishedSessionIds.get()).toHaveLength(1)
        expect.soft($unreadFinishedSessionIds.get()).not.toContain('b')
      } else {
        trackInboundActivity([moved(2, 'a')])
      }
      $lastRoster.set([after])
      trackInboundActivity([after])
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

  it('does not replay a reply read on the active source when it becomes inactive before the next poll', async () => {
    const { dispose, openRosterBot: open, trackInboundActivity } = await liveStudio()
    const snapshot = (message_count: number) => ({
      ...peer(1),
      canonical_session: { id: 'shared', last_active: 1, message_count }
    })
    const active = { ...snapshot(2), remoteSource: false }
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [snapshot(4)] })
    try {
      $lastRoster.set([active])
      trackInboundActivity([active])
      expect(await open(active)).toBe(true)
      $openBotChat.set(null)
      trackInboundActivity([snapshot(4)])
      expect($unreadFinishedSessionIds.get()).toEqual([])
      trackInboundActivity([snapshot(6)])
      expect($unreadFinishedSessionIds.get()).toHaveLength(1)
    } finally {
      dispose()
    }
  })

  it.each([3, 4])('acknowledges only the messages available at open (read through %i)', async count => {
    const actions = await vi.importActual<typeof RosterActions>('./roster-actions')
    const snapshot = (message_count: number) => ({
      ...peer(2),
      canonical_session: { id: 'shared', last_active: 2, message_count }
    })
    const running = { ...snapshot(3), remoteTurn: 'working' as const }
    vi.mocked(openBotCanonicalChat).mockResolvedValue({ registryId: 'shared', openedId: 'shared' })
    requestProfile.mockResolvedValue({ profiles: [snapshot(count)] })
    try {
      actions.trackInboundActivity([snapshot(2)])
      actions.trackInboundActivity([running])
      expect(await actions.openRosterBot(running)).toBe(true)
      actions.trackInboundActivity([snapshot(4)])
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

  it('never resolves a remote default into the same-named local bot', async () => {
    const bot = {
      connectionId: 'mac-mini',
      connectionLabel: 'Mac Mini',
      name: 'default',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow

    fireEvent.click(renderRow(bot))

    expect(ensureAgent).not.toHaveBeenCalled()
    expect(openRosterBot.mock.calls[0][0].connectionId).toBe('mac-mini')
    expect(notifyError).not.toHaveBeenCalled()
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
