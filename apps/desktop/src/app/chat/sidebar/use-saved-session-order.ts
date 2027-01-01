import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { $activeConnectionId } from '@/store/connections'
import {
  $sidebarSessionOrderIds,
  $sidebarSessionOrderManual,
  setSidebarSessionOrderIds,
  setSidebarSessionOrderManual
} from '@/store/layout'
import { $removedSessionIds, idsRemovedFrom } from '@/store/session-removal'
import type { SessionInfo } from '@/types/hermes'

import { reorderListedSessions, resolveManualSessionOrderIds, sameIds } from './order'

/** Keeps the saved hand-made order in step with the listed chats. Returns the handler for a drag among them. */
export function useSavedSessionOrder(
  listed: readonly SessionInfo[],
  filtered: boolean,
  allAgents: boolean
): (ids: string[]) => void {
  const connectionId = useStore($activeConnectionId)
  const orderIds = useStore($sidebarSessionOrderIds)
  const manual = useStore($sidebarSessionOrderManual)
  const removedIds = useStore($removedSessionIds)

  useEffect(() => {
    // One agent's chats are listed, so any row names whose order this is.
    const owner = listed[0]

    // No chats listed (a launch still loading them), or a view of some or of other agents' chats:
    // that says nothing about where a chat belongs in the saved order.
    if (!owner || filtered || allAgents) {
      return
    }

    const next = resolveManualSessionOrderIds(
      listed.map(s => s.id),
      orderIds,
      manual,
      idsRemovedFrom(
        { connection_id: owner.connection_id || connectionId, profile: owner.profile },
        orderIds,
        removedIds
      )
    )

    if (!next.length && manual) {
      setSidebarSessionOrderManual(false)
    }

    if (!sameIds(next, orderIds)) {
      setSidebarSessionOrderIds(next)
    }
  }, [allAgents, connectionId, filtered, listed, manual, orderIds, removedIds])

  return ids => {
    setSidebarSessionOrderManual(true)
    setSidebarSessionOrderIds(reorderListedSessions(manual ? orderIds : [], ids))
  }
}
