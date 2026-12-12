import { useMemo } from 'react'

import { isNewChatRoute, routeSessionId } from '@/app/routes'
import { useSessionSlice, useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import {
  $backgroundSettledAtByRuntime,
  $statusItemsBySession,
  type ComposerStatusItem,
  type StatusGroup
} from '@/store/composer-status'
import { $durableStatusItemsByStoredSession, mergeStatusItems } from '@/store/composer-status-durable'
import { $sessions, lineageAliases } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

export interface DurableStatusTarget {
  durableId: null | string
  /** The runtime slice is keyed by the chat the route is switching TO. */
  runtimeBelongsToRoute: boolean
}

/** Route is authoritative over the store selection across a switch (#59305):
 *  it names the incoming chat before `sessionId` rebinds. */
export function durableStatusTarget(
  kind: 'primary' | 'tile',
  pathname: string,
  storedSessionId: null | string,
  sessionId: null | string
): DurableStatusTarget {
  if (kind === 'primary' && isNewChatRoute(pathname)) {
    return { durableId: null, runtimeBelongsToRoute: false }
  }

  const routedStoredId = kind === 'primary' ? routeSessionId(pathname) : null

  return {
    durableId: routedStoredId ?? storedSessionId,
    runtimeBelongsToRoute: sessionId !== null && (routedStoredId === null || routedStoredId === storedSessionId)
  }
}

interface DurableStatusSlice {
  /** Null while the runtime belongs to another chat: no RPC-bearing action
   *  (Stop/Dismiss/terminal/subagent open) may fire with a stale id. */
  actionSessionId: null | string
  items: ComposerStatusItem[]
  seededSubagents: boolean
}

/** Merge the live runtime slice with the stored-id durable projection.
 *  While the route's chat does not own the runtime yet, the previous chat's
 *  slice is ignored instead of painting under the new route. */
export function useDurableStatusItems(sessionId: null | string, target: DurableStatusTarget): DurableStatusSlice {
  const { durableId, runtimeBelongsToRoute } = target
  const runtimeItems = useSessionSlice($statusItemsBySession, sessionId)
  const durableItems = useSessionSlice($durableStatusItemsByStoredSession, durableId)
  const boundStoredId = useStoreSelector($sessionStates, states =>
    sessionId ? (states[sessionId]?.storedSessionId ?? null) : null
  )
  const runtimeSettled = useStoreSelector($backgroundSettledAtByRuntime, map =>
    Boolean(sessionId && map[sessionId] !== undefined)
  )
  // Compression rotation moves the runtime's storedSessionId to `A-next`
  // while the route can still name `A` (another tile may own focus). Same
  // lineage is the same conversation: keeping the runtime authoritative here
  // preserves todos/goal/subagents and the Stop/terminal actions. An
  // unrelated stored id still fails.
  const sameStoredConversation = useStoresSelector([$sessions], () =>
    Boolean(
      durableId &&
      boundStoredId &&
      (boundStoredId === durableId || lineageAliases(durableId, $sessions.get()).includes(boundStoredId))
    )
  )
  const ownsRuntime = runtimeBelongsToRoute && (boundStoredId === null || sameStoredConversation)
  const items = useMemo(() => {
    const merged = mergeStatusItems(ownsRuntime ? runtimeItems : [], durableItems, {
      runtimeReconciled: ownsRuntime && runtimeSettled,
      storedBound: Boolean(durableId && sameStoredConversation)
    })
    // Engines/servers an agent spawned can opt out of the task box (gateway flag
    // task_box_hidden -> ComposerStatusItem.taskBoxHidden) while KEEPING their
    // terminal-pane tab: tabs read $backgroundStatusBySession directly, rows read
    // this slice. Filter here, never in the store.
    return merged.filter(item => !(item.type === 'background' && item.taskBoxHidden))
  }, [durableId, durableItems, ownsRuntime, runtimeItems, runtimeSettled, sameStoredConversation])

  return {
    actionSessionId: ownsRuntime ? sessionId : null,
    items,
    seededSubagents: !ownsRuntime || !runtimeItems.some(item => item.type === 'subagent')
  }
}

interface VisibleGroupOptions {
  seededSubagents: boolean
  shown: (tier: StatusGroup['type']) => boolean
  structuredSupported: boolean
  subagentSummary?: { activeCount: number }
}

const GROUP_ORDER: readonly StatusGroup['type'][] = ['goal', 'todo', 'subagent', 'background']

/** Shelf visibility plus the stored-id subagent seed group. */
export function buildVisibleGroups(allGroups: StatusGroup[], options: VisibleGroupOptions): StatusGroup[] {
  const visible = allGroups.filter(
    group => options.shown(group.type) && (group.type !== 'goal' || !options.structuredSupported)
  )

  if (
    !options.shown('subagent') ||
    !options.seededSubagents ||
    (options.subagentSummary?.activeCount ?? 0) <= 0 ||
    visible.some(group => group.type === 'subagent')
  ) {
    return visible
  }

  const seeded: StatusGroup = { items: [], type: 'subagent' }

  return [...visible, seeded].sort((a, b) => GROUP_ORDER.indexOf(a.type) - GROUP_ORDER.indexOf(b.type))
}
