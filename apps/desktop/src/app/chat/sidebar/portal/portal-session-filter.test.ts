import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $listedSessionStatusById } from '@/store/session-dot-state'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { arrangeAgentChats } from './agent-chat-order'
import { filterPortalSessions, hasPortalSessionFilter, sortPortalSessions } from './portal-session-filter'

const chat = (id: string, lastActive: number, extra: Partial<SessionInfo> = {}) =>
  makeSessionInfo({ id, connection_id: 'local', last_active: lastActive, profile: 'default', title: id, ...extra })

const ids = (rows: SessionInfo[]) => rows.map(row => row.id)

describe('sortPortalSessions', () => {
  // The sidebar hands over provisional drafts first, then stored chats most recent first.
  const draft = chat('draft', 50, { provisional: true })
  const rows = [draft, chat('a', 400), chat('b', 300), chat('c', 200)]

  it('keeps an unsent draft on top after a drag arrangement', () => {
    const order = arrangeAgentChats([draft, rows[2], rows[3], rows[1]], 500_000)

    expect(ids(sortPortalSessions(rows, 'updated', {}, order))).toEqual(['draft', 'b', 'c', 'a'])
  })

  it('keeps an unsent draft on top under a ranked sort key', () => {
    const ranked = [draft, chat('a', 400), chat('b', 300, { input_tokens: 9_000_000 })]

    expect(ids(sortPortalSessions(ranked, 'tokens', {}))).toEqual(['draft', 'b', 'a'])
  })

  it('lists archived search matches after every active one, under any sort key (HADESK-792)', () => {
    const found = [chat('old', 900, { archived: true, input_tokens: 9_000_000 }), chat('a', 400), chat('b', 300)]

    expect(ids(sortPortalSessions(found, 'updated', {}))).toEqual(['a', 'b', 'old'])
    expect(ids(sortPortalSessions(found, 'tokens', {}))).toEqual(['a', 'b', 'old'])
  })
})

describe('status filter with every bucket ticked (HADESK-792)', () => {
  const every = ['needs-input', 'working', 'unread', 'draft', 'idle'] as const

  it('reads as no status filter, so the sidebar keeps its resting layout', () => {
    expect(hasPortalSessionFilter([...every], false)).toBe(false)
    expect(hasPortalSessionFilter(['working', 'idle'], false)).toBe(true)
    expect(hasPortalSessionFilter([...every], true)).toBe(true)
  })
})

describe('status filter and status sort vs 300s is_active window (#175950)', () => {
  it('treats recently finished chats with is_active=true as idle, while keeping live working and running shelf rows in working', () => {
    const recentlyFinished = chat('finished-recent', 500, { is_active: true })
    const liveWorking = chat('live-working', 400, { is_active: true })
    const deepShelfRunning = chat('shelf-running', 100, { is_active: true, is_running: true })
    const unreadRecent = chat('unread-recent', 450, { is_active: true })
    const oldIdle = chat('old-idle', 50, { is_active: false })
    const rows = [recentlyFinished, liveWorking, deepShelfRunning, unreadRecent, oldIdle]
    const dotStates = {
      'live-working': 'working' as const,
      'unread-recent': 'unread' as const
    }

    expect(ids(filterPortalSessions(rows, ['working'], dotStates))).toEqual(['live-working', 'shelf-running'])
    expect(ids(filterPortalSessions(rows, ['idle'], dotStates))).toEqual(['finished-recent', 'old-idle'])
    expect(ids(filterPortalSessions(rows, ['unread'], dotStates))).toEqual(['unread-recent'])
  })

  it('ranks recently finished chats with is_active=true as idle under status ordering', () => {
    const recentlyFinished = chat('finished-recent', 900, { is_active: true })
    const unread = chat('unread', 400, { is_active: false })
    const liveWorking = chat('live-working', 300, { is_active: true })
    const deepShelfRunning = chat('shelf-running', 200, { is_active: true, is_running: true })
    const rows = [recentlyFinished, unread, liveWorking, deepShelfRunning]
    const dotStates = {
      'live-working': 'working' as const,
      unread: 'unread' as const
    }

    expect(ids(sortPortalSessions(rows, 'status', dotStates))).toEqual([
      'live-working',
      'shelf-running',
      'unread',
      'finished-recent'
    ])
  })

  it('drops a chat from Working when this window saw its turn end, before the list is read again', () => {
    // Both rows were read mid-turn; only `here` ran in this window.
    const rows = ['here', 'elsewhere'].map(id => chat(id, 100, { is_active: true, is_running: true }))
    const working = () => ids(filterPortalSessions(rows, ['working'], $listedSessionStatusById.get()))
    const state = { ...createClientSessionState('here'), busy: true }

    publishSessionState('runtime', state)
    expect(working()).toEqual(['here', 'elsewhere'])

    publishSessionState('runtime', { ...state, busy: false })
    expect(working()).toEqual(['elsewhere'])
    clearAllSessionStates()
  })
})
