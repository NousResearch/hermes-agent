import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { makeSessionInfo } from '@/test/session-info'

import { arrangeAgentChats } from './agent-chat-order'
import { hasPortalSessionFilter, sortPortalSessions } from './portal-session-filter'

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
    const costly = [draft, chat('a', 400), chat('b', 300, { estimated_cost_usd: 2 })]

    expect(ids(sortPortalSessions(costly, 'cost', {}))).toEqual(['draft', 'b', 'a'])
  })

  it('lists archived search matches after every active one, under any sort key (HADESK-792)', () => {
    const found = [chat('old', 900, { archived: true, estimated_cost_usd: 9 }), chat('a', 400), chat('b', 300)]

    expect(ids(sortPortalSessions(found, 'updated', {}))).toEqual(['a', 'b', 'old'])
    expect(ids(sortPortalSessions(found, 'cost', {}))).toEqual(['a', 'b', 'old'])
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
