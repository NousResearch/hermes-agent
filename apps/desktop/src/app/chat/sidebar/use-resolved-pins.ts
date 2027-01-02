import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $pinnedOrder } from '@/store/pinned-order'
import { $pinnedSessionIds } from '@/store/pinned-sessions'
import { $unconfirmedPinWrites } from '@/store/session-pin-sync'
import type { SessionInfo } from '@/types/hermes'

import { resolvePinnedSessions } from './session-index'

/** The pinned chats among `rows`, in the user's order: the one read behind every Pinned list. */
export function useResolvedPins(byAnyId: Map<string, SessionInfo>, rows: readonly SessionInfo[]): SessionInfo[] {
  const ids = useStore($pinnedSessionIds)
  const order = useStore($pinnedOrder)
  const unconfirmed = useStore($unconfirmedPinWrites)

  return useMemo(
    () => resolvePinnedSessions(ids, byAnyId, rows, unconfirmed, order),
    [byAnyId, ids, order, rows, unconfirmed]
  )
}
