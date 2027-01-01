import { expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { $messagingSessions, setMessagingSessions, setSessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

const getSessionMock = vi.fn<() => Promise<SessionInfo>>()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getSession: () => getSessionMock()
}))

import { applySessionsChangeDelta } from './session-delta-patch'

it('keeps a chat started here in its project when a messaging app continues it, and only such a chat (#173114)', async () => {
  const owner = { connectionId: null, profile: 'default' }
  const key = portalProjectCacheKey(owner, 'proj-1')

  for (const created of ['desktop', 'signal']) {
    const row = makeSessionInfo({
      created_source: created,
      id: created,
      message_count: 2,
      profile: 'default',
      source: created,
      title: 'Plan the trip'
    })
    setSessions([row])
    setMessagingSessions([])
    $portalProjectSessions.set({
      [key]: { failed: false, loading: false, sessionCount: 1, sessionIds: [created], sessions: [row] }
    })
    getSessionMock.mockResolvedValueOnce({ ...row, source: 'signal', title: 'Answered on the phone' })

    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set([created]),
          treeChanged: false
        }
      ],
      null
    )

    // Replies, unread and paging still treat it as the messaging app's.
    expect($messagingSessions.get().map(item => item.id)).toEqual([created])
    expect($portalProjectSessions.get()[key]?.sessions?.map(item => item.title)).toEqual(
      created === 'desktop' ? ['Answered on the phone'] : []
    )
  }
})
