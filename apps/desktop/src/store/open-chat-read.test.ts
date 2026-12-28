// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

const patch = vi.fn((_id: string, _unread: boolean) => Promise.resolve({ ok: true }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setSessionUnreadRemote: (id: string, unread: boolean) => patch(id, unread)
}))

import { watchOpenChatRead } from './open-chat-read'
import { $messagingSessions, $selectedStoredSessionId, $sessions, setSelectedStoredSessionId, setSessions } from './session'
import { clearAllSessionStates } from './session-states'
import { $unreadWriteGuard, markSessionUnread } from './session-unread-remote'

// The gateway's `last_read_at` is what the other devices see. Opening a chat stamps it once, so a reply
// that lands in the chat on screen would show there as unread (#171466).

watchOpenChatRead()

let chat = 0
let id = ''
const row = (over: Partial<SessionInfo> = {}) => makeSessionInfo({ id, last_read_at: 10, message_count: 2, unread: false, ...over })
const settle = () => new Promise(resolve => setTimeout(resolve))
const writes = () => patch.mock.calls.map(([, unread]) => unread)

describe('the chat on screen stays read for the other devices', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $sessions.set([])
    $messagingSessions.set([])
    $selectedStoredSessionId.set(null)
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
