import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import {
  evaluateFreeTierNoticeExperiments,
  limitCardNoticeForOwner,
  pendingLimitCardExperimentForOwner
} from '@/store/free-tier-notices'
import { $connection } from '@/store/session'

import { useChatOwner } from './use-chat-owner'

export interface ChatNoticeOwner {
  /** The connection this chat runs on; null means the active/default connection. */
  ownerConnectionId: null | string
  /** A free-tier limit card read from that same connection owns the composer. */
  readOnly: boolean
  /** Inverse of `readOnly`, for gating transcript writes without a second negation at each call. */
  writable: boolean
}

/**
 * The composer's free-tier verdict for THIS chat. A notice belongs to the one
 * backend whose `free_tier.status` read produced it, so a paused Cloud trial
 * never disarms a local (or other remote) chat — which is exactly what "Start a
 * free local chat" opens (Figma §4.2c).
 *
 * `surfaceConnectionId` is the surface's OWN route: the primary route's owner,
 * or a tile's scoped connection. It outranks the list-row lookup because a
 * local row can share an id with a routed remote chat — choosing the row's
 * connection there would disagree with ChatRuntimeBoundary, which trusts the
 * route. An unknown owner falls back to the connection in front, the same
 * active/default pair the read was made under.
 */
export function useFreeTierChatOwner(
  selectedSessionId: null | string,
  surfaceConnectionId?: null | string
): ChatNoticeOwner {
  const chatOwner = useChatOwner(selectedSessionId)
  const connection = useStore($connection)
  const ambient = connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')
  const ownerConnectionId = surfaceConnectionId || chatOwner.connectionId || (ambient || null)
  const readOnly = Boolean(useStore(limitCardNoticeForOwner(ownerConnectionId)))
  const pendingExperiment = useStore(pendingLimitCardExperimentForOwner(ownerConnectionId))

  useEffect(() => {
    if (pendingExperiment) {
      void evaluateFreeTierNoticeExperiments('limit_card', ownerConnectionId)
    }
  }, [ownerConnectionId, pendingExperiment])

  return { ownerConnectionId, readOnly, writable: !readOnly }
}

/** A callback that exists only while the transcript accepts writes. */
export function whenWritable<T>(writable: boolean, value: T): T | undefined {
  return writable ? value : undefined
}

export interface ThreadWriteActions {
  onBranchInNewChat?: (messageId: string, historyRowId?: null | number) => void
  onRestoreToMessage?: (messageId: string, target?: { text?: string; userOrdinal?: number | null }) => Promise<void>
  onRetryFailedTurn?: (parentId: null | string) => Promise<void>
}

/** The thread's write actions, dropped together so a read-only chat cannot branch, restore or retry. */
export function writableActions(writable: boolean, actions: ThreadWriteActions): ThreadWriteActions {
  return writable ? actions : {}
}
