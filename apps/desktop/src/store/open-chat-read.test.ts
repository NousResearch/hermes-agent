// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $routeOverlayOpen, $workspaceIsPage, sessionRoute } from '@/app/routes'
import { useRouteResume } from '@/app/session/hooks/use-route-resume'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

const patch = vi.fn((_id: string, _unread: boolean, _owner?: unknown) => Promise.resolve({ ok: true }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setSessionUnreadRemote: (id: string, unread: boolean, owner?: unknown) => patch(id, unread, owner)
}))

import { watchOpenChatRead } from './open-chat-read'
import {
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  _resetSessionOwnerHintsForTests,
  requestSessionResume,
  setSelectedStoredSessionId,
  setSessions,
  setUnlistedSessionOwnerRows
} from './session'
import { $sessionTiles, clearAllSessionStates } from './session-states'
import { $unreadWriteGuard, type HiddenChatRead, markSessionUnread, setHiddenChatReadRows } from './session-unread-remote'

// The gateway's `last_read_at` is what the other devices see. Opening a chat stamps it once, so a reply
// that lands in the chat on screen would show there as unread (#171466).

watchOpenChatRead()

let chat = 0
let id = ''
const row = (over: Partial<SessionInfo> = {}) => makeSessionInfo({ id, last_read_at: 10, message_count: 2, unread: false, ...over })
const settle = () => new Promise(resolve => setTimeout(resolve))
const PREVIEW = 'preview-tile:file:test'

const front = (active: string, ...panes: string[]) =>
  $layoutTree.set(group(['workspace', PREVIEW, ...panes], { active, id: 'main' }))

const writes = () => patch.mock.calls.map(([, unread]) => unread)
const owners = () => patch.mock.calls.map(([, , owner]) => owner)

const alpha = { connectionId: 'local', profile: 'alpha' }
const work = { connectionId: 'local', profile: 'work' }

/** The same id on both agents, alpha's listed first, both unread again. */
const listTwins = () => {
  $unreadWriteGuard.set(new Map())
  setSessions(
    [alpha, work].map(({ connectionId, profile }) =>
      row({ connection_id: connectionId, last_read_at: 0, profile, unread: true })
    )
  )
}

/** Main driven by the real route resume: `click` queues a request for that owner, `back` only changes the address. */
function mainChat() {
  const selected = { current: null as null | string }
  const none = { current: null }

  const resumeSession = async (sessionId: string) => {
    selected.current = sessionId
    setSelectedStoredSessionId(sessionId)
  }

  const go = (sessionId: string, owner?: typeof alpha) => {
    window.location.hash = sessionRoute(sessionId, owner)
    const [locationPathname, search = ''] = sessionRoute(sessionId, owner).split('?')

    return { locationPathname, locationSearch: search && `?${search}`, routedSessionId: sessionId }
  }

  const fixed = {
    activeSessionId: null,
    activeSessionIdRef: none,
    creatingSessionRef: { current: false },
    currentView: 'chat',
    freshDraftReady: false,
    gatewayState: 'open',
    resumeExhaustedSessionId: null,
    resumeFailedSessionId: null,
    resumeSession,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    selectedStoredSessionIdRef: selected,
    startFreshSessionDraft: () => undefined
  }

  const { rerender } = renderHook(
    (at: ReturnType<typeof go>) =>
      useRouteResume({
        ...fixed,
        ...at,
        selectedStoredSessionId: selected.current,
        sessionResumeRequest: $sessionResumeRequest.get()
      }),
    { initialProps: go('first-chat') }
  )

  return {
    back: (sessionId: string, owner?: typeof alpha) => rerender(go(sessionId, owner)),
    click: (sessionId: string, owner?: typeof alpha) => {
      requestSessionResume(sessionId, owner)
      rerender(go(sessionId, owner))
    }
  }
}

describe('the chat on screen stays read for the other devices', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $layoutTree.set(null)
    $sessionTiles.set([])
    $routeOverlayOpen.set(false)
    $workspaceIsPage.set(false)
    window.location.hash = ''
    $sessions.set([])
    $messagingSessions.set([])
    $selectedStoredSessionId.set(null)
    $sessionResumeRequest.set(null)
    _resetSessionOwnerHintsForTests({ storage: true })
    $unreadWriteGuard.set(new Map())
    setHiddenChatReadRows('bots', [])
    setUnlistedSessionOwnerRows([])
    patch.mockReset()
    patch.mockResolvedValue({ ok: true })
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    id = `chat-${++chat}`
  })

  it('moves the watermark once per reply, and not for a page older than the write', async () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    setSessions([row({ message_count: 4, unread: true })])
    await settle()
    setSessions([row({ message_count: 4, unread: true, title: 'older page' })])
    await settle()
    expect(writes()).toEqual([false])

    setSessions([row({ last_read_at: 20, message_count: 6, unread: true })])
    expect(writes()).toEqual([false, false])
  })

  it('leaves the reply unread while the window is in the background, until it is focused', () => {
    vi.mocked(document.hasFocus).mockReturnValue(false)
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    setSessions([row({ message_count: 4, unread: true })])
    expect(writes()).toEqual([])

    vi.mocked(document.hasFocus).mockReturnValue(true)
    window.dispatchEvent(new Event('focus'))
    expect(writes()).toEqual([false])
  })

  it('leaves a reply unread while a file preview or a page covers the chat, until it shows again', () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    front('workspace')
    noteActiveTreeGroup('main')
    front(PREVIEW)
    setSessions([row({ message_count: 4, unread: true })])
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(true)
    front('workspace')
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(writes()).toEqual([false])
  })

  it('reads a chat opened behind a page only once it shows', () => {
    $routeOverlayOpen.set(true)
    setSessions([row({ last_read_at: 0, unread: true })])
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(writes()).toEqual([false])
  })

  it("does not read another agent's chat that shares the fronted tab's id", () => {
    const tile = `session-tile:${id}`
    $sessionTiles.set([{ id: 't', ownerProfile: 'beta', storedSessionId: id } as never])
    setSessions([row({ last_read_at: 0, profile: 'alpha', unread: true })])
    front('workspace', tile)
    noteActiveTreeGroup('main')
    front(tile, tile)
    expect(writes()).toEqual([])

    setSessions([row({ last_read_at: 0, profile: 'beta', unread: true })])
    front('workspace', tile)
    front(tile, tile)
    expect(writes()).toEqual([false])
  })

  it("reads only the opened agent's chat in main when another agent's shares its id", () => {
    // Main has no tab to name the owner, and alpha is listed first.
    listTwins()
    requestSessionResume(id, work)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work])

    // Back to it with no request of its own: the recorded route still names work.
    setSelectedStoredSessionId(null)
    requestSessionResume('another-chat')
    listTwins()
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work])

    // Both routes are recorded now: the click decides.
    setSelectedStoredSessionId(null)
    listTwins()
    requestSessionResume(id, alpha)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work, alpha])
  })

  it("Back reads the agent its address names, not the same-id chat of another agent opened since", () => {
    const main = mainChat()

    for (const covered of [false, true]) {
      patch.mockClear()
      listTwins()
      main.click(id, alpha)
      main.click('another-chat')
      listTwins()
      main.click(id, work)
      main.back('another-chat')
      listTwins()
      expect(owners()).toEqual([alpha, work])

      // The last request for this id is still work's, and both routes are recorded.
      $workspaceIsPage.set(covered)
      main.back(id, alpha)
      $workspaceIsPage.set(false)
      expect(owners()).toEqual([alpha, work, alpha])
      main.back('another-chat')
    }
  })

  it('Back to an address that names no agent reads neither same-id chat when both were opened', () => {
    const main = mainChat()
    listTwins()
    main.click(id, alpha)
    main.click('another-chat')
    main.click(id, work)
    main.back('another-chat')
    listTwins()
    patch.mockClear()

    main.back(id)
    expect($selectedStoredSessionId.get()).toBe(id)
    expect(owners()).toEqual([])
  })

  it('still reads a chat of another agent that names no owner, before its gateway is in front', () => {
    setSessions([row({ last_read_at: 0, profile: 'work', unread: true })])
    requestSessionResume(id)
    setSelectedStoredSessionId(id)
    expect(patch.mock.calls).toEqual([[id, false, 'work']])
  })

  it('keeps a chat marked unread by hand unread until it is opened again', async () => {
    setSessions([row()])
    $selectedStoredSessionId.set(id)
    await markSessionUnread(id, true)
    $unreadWriteGuard.set(new Map())
    setSessions([row({ last_read_at: 0, unread: true, title: 'next page' })])
    expect(writes()).toEqual([true])

    setSelectedStoredSessionId(null)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([true, false])
  })

  it('does not repeat a write the gateway refuses', async () => {
    patch.mockRejectedValue(new Error('403'))
    setSessions([row({ last_read_at: null })])
    $selectedStoredSessionId.set(id)
    setSessions([row({ last_read_at: null, title: 'next page' })])
    await settle()
    setSessions([row({ last_read_at: null, title: 'and the next' })])
    await settle()
    expect(writes()).toEqual([false])
  })

  // A bot's own chat is in no list: its plugin publishes the gateway's read state for it.
  const ops = { connectionId: 'remote-a', profile: 'ops' }
  const botChat = (over: Partial<HiddenChatRead> = {}): HiddenChatRead => ({
    connectionId: ops.connectionId,
    id,
    lastReadAt: 10,
    messageCount: 2,
    otherIds: ['bot-root'],
    profile: ops.profile,
    unread: false,
    ...over
  })

  it("reads a bot's own chat marked unread elsewhere once its transcript shows, on the bot's gateway", () => {
    $routeOverlayOpen.set(true)
    setHiddenChatReadRows('bots', [botChat({ lastReadAt: 0, unread: true })])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    $routeOverlayOpen.set(false)
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it("records a bot chat's read when its roster row arrives after the chat opened", () => {
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    setHiddenChatReadRows('bots', [botChat({ lastReadAt: 0, unread: true })])
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it("reads a bot chat only on the gateway it was opened on when two share its id and profile", () => {
    const twin = { connectionId: 'remote-b', profile: 'ops' }
    setHiddenChatReadRows('bots', [
      botChat({ connectionId: twin.connectionId, lastReadAt: 0, unread: true }),
      botChat({ lastReadAt: 0, unread: true })
    ])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it("keeps a focused bot chat's reply read on its own gateway when a copied install shares the id", () => {
    const twin = { connectionId: 'remote-b', profile: 'ops' }
    setHiddenChatReadRows('bots', [botChat({ connectionId: twin.connectionId }), botChat()])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    setHiddenChatReadRows('bots', [
      botChat({ connectionId: twin.connectionId, messageCount: 4, unread: true }),
      botChat({ messageCount: 4, unread: true })
    ])
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it("moves a bot chat's watermark once per reply while it is on screen", () => {
    setHiddenChatReadRows('bots', [botChat()])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])

    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    expect(writes()).toEqual([false])
  })

  it('reads a reply to an open bot chat although its open left an older stub in the loaded rows', () => {
    setUnlistedSessionOwnerRows([row({ connection_id: ops.connectionId, profile: ops.profile })])
    setHiddenChatReadRows('bots', [botChat()])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(patch).not.toHaveBeenCalled()

    setHiddenChatReadRows('bots', [botChat({ lastReadAt: 10, messageCount: 4, unread: true })])
    expect(patch.mock.calls).toEqual([[id, false, ops]])
  })

  it('reads a bot chat marked unread elsewhere that a tab opened under its registry id', () => {
    setHiddenChatReadRows('bots', [botChat({ id: 'bot-tip', lastReadAt: 0, otherIds: [id], unread: true })])
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    expect(patch.mock.calls).toEqual([['bot-tip', false, ops]])
  })

  it("leaves a bot chat's reply unread while the window is in the background", () => {
    vi.mocked(document.hasFocus).mockReturnValue(false)
    requestSessionResume(id, ops)
    setSelectedStoredSessionId(id)
    setHiddenChatReadRows('bots', [botChat({ messageCount: 4, unread: true })])
    expect(writes()).toEqual([])
  })

  it('starts no read tracking on a messaging chat', () => {
    $messagingSessions.set([row({ last_read_at: null, source: 'telegram' })])
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])
  })
})
