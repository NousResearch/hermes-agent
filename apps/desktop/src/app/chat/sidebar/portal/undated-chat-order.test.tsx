import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { makeSessionInfo } from '@/test/session-info'

import { byChatActivity, orderAgentChats } from './agent-chat-order'

const chat = (id: string, last_active?: number) =>
  makeSessionInfo({ id, last_active, started_at: last_active } as Partial<SessionInfo>)

const ids = (rows: SessionInfo[]) => rows.map(row => row.id)

describe('a chat with no date', () => {
  // Older gateways list such chats. Compared as NaN they split the dated chats around them.
  it('stays under the dated chats, which keep their order, wherever it arrives', () => {
    const dated = [chat('newest', 400), chat('z-middle', 300), chat('oldest', 200)]
    const undated = chat('m-undated')

    for (let at = 0; at <= dated.length; at++) {
      const rows = dated.toReversed().toSpliced(at, 0, undated)

      expect(ids(rows.toSorted(byChatActivity(new Map())))).toEqual(['newest', 'z-middle', 'oldest', 'm-undated'])
    }
  })
})

describe('an arrangement an earlier version stamped NaN', () => {
  beforeEach(() => vi.resetModules())

  it('is dropped at the next start, and the list goes back to newest first', async () => {
    const owner = { connectionId: null, profile: 'research' }
    const healthy = { at: 350_000, ids: ['b', 'a'] }

    // JSON has no NaN: it was written as null.
    localStorage.setItem(
      'hermes.desktop.portalSidebar.agentChatOrder.v1',
      JSON.stringify({ [agentSidebarKey(owner)]: { at: NaN, ids: ['old', 'new'] }, other: healthy })
    )
    const { $portalAgentChatOrder } = await import('@/store/agent-sidebar-preferences')

    expect($portalAgentChatOrder.get()).toEqual({ other: healthy })
    expect(ids(orderAgentChats([chat('new', 400), chat('old', 300)], $portalAgentChatOrder.get()[agentSidebarKey(owner)]))).toEqual([
      'new',
      'old'
    ])
  })
})
