// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $routeOverlayOpen } from '@/app/routes'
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
  setSessions
} from './session'
import { $sessionTiles, clearAllSessionStates } from './session-states'
import { $unreadWriteGuard, markSessionUnread } from './session-unread-remote'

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

describe('the chat on screen stays read for the other devices', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $layoutTree.set(null)
    $sessionTiles.set([])
    $routeOverlayOpen.set(false)
    $sessions.set([])
    $messagingSessions.set([])
    $selectedStoredSessionId.set(null)
    $sessionResumeRequest.set(null)
    _resetSessionOwnerHintsForTests({ storage: true })
    $unreadWriteGuard.set(new Map())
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
    const alpha = { connectionId: 'local', profile: 'alpha' }
    const work = { connectionId: 'local', profile: 'work' }
    const twins = () =>
      [alpha, work].map(owner =>
        row({ connection_id: owner.connectionId, last_read_at: 0, profile: owner.profile, unread: true })
      )
    const owners = () => patch.mock.calls.map(([, , owner]) => owner)

    // Main has no tab to name the owner, and alpha is listed first.
    setSessions(twins())
    requestSessionResume(id, work)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work])

    // Back to it with no request of its own: the recorded route still names work.
    setSelectedStoredSessionId(null)
    requestSessionResume('another-chat')
    $unreadWriteGuard.set(new Map())
    setSessions(twins())
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work])

    // Both routes are recorded now: the click decides.
    setSelectedStoredSessionId(null)
    $unreadWriteGuard.set(new Map())
    setSessions(twins())
    requestSessionResume(id, alpha)
    setSelectedStoredSessionId(id)
    expect(owners()).toEqual([work, work, alpha])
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

  it('starts no read tracking on a messaging chat', () => {
    $messagingSessions.set([row({ last_read_at: null, source: 'telegram' })])
    setSelectedStoredSessionId(id)
    expect(writes()).toEqual([])
  })
})
