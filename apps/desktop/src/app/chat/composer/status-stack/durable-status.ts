import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useSurfaceLocation } from '@/app/chat/use-surface-location'
import { isNewChatRoute, routeSessionId, sessionRouteOwner } from '@/app/routes'
import { useSessionSlice, useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { $backgroundSettledAtByRuntime, $statusItemsBySession, type StatusGroup } from '@/store/composer-status'
import { $durableStatusItemsByStoredSession, mergeStatusItems } from '@/store/composer-status-durable'
import { $goalsBySession } from '@/store/goals'
import { $liveWorkRosterRoutes, hasAmbiguousRosterRoute } from '@/store/live-work-roster'
import {
  $sessionOwnerHintsVersion,
  $sessionResumeRequest,
  $sessions,
  knownSessionOwner,
  lineageAliases
} from '@/store/session'
import { $sessionControlBySession } from '@/store/session-control'
import { isSessionOwnerRoute, sessionOwnerMatchesRoute } from '@/store/session-request-router'
import { $resumeVisit, activePopoutVisit, popoutSuccessorAnchor } from '@/store/session-resume-visit'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from '@/store/session-runtime-owners'
import { $sessionStates } from '@/store/session-states'
import { sameSessionOwner } from '@/store/session-tile-identity'
import { $storedIdByRuntime } from '@/store/stored-id-by-runtime'
import { $todosBySession, todoListActive } from '@/store/todos'
import { relayedWindowOwnerRoute, secondaryWindowOwnerRoute } from '@/store/windows'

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

interface StatusBinding {
  actionSessionId: null | string
  displaySessionId: null | string
  /** `JSON.stringify([connectionId, profile])` of the routed owner, or '' when the route names none. */
  ownerRouteKey: string
  goalStoredId: null | string
  durableId: null | string
  previewTodos: boolean
  storedBound: boolean
  storedSessionId: null | string
}

/** Only borrow a unique binding, never an arbitrary runtime with the same id. */
function cachedRuntime(durableId: string): null | string {
  const aliases = lineageAliases(durableId, $sessions.get())

  if (hasAmbiguousRosterRoute(aliases, $liveWorkRosterRoutes.get())) {
    return null
  }

  let match: null | string = null
  for (const [id, stored] of Object.entries($storedIdByRuntime.get())) {
    if (!stored || !aliases.includes(stored)) {
      continue
    }

    if (match) {
      return null
    }

    match = id
  }

  return match
}

/** A finished goal keeps its row until it is dismissed, so it counts too: leaving it out for the frames before the
 *  runtime rebinds dropped the row and put it back, moving the whole transcript. The legacy slice only lingers. */
function hasGoalRow(id: string) {
  const control = $sessionControlBySession.get()[id]

  if (control?.capability === 'supported') {
    return Boolean(control.snapshot?.goal)
  }

  const goal = $goalsBySession.get()[id]

  return Boolean(goal && goal.status !== 'done')
}

function statusRouteOwner(routedId: string, search: string, boundId: null | string) {
  const pin = secondaryWindowOwnerRoute()
  const route = sessionRouteOwner(search)
  if (!pin || route?.connectionId !== pin.connectionId) {
    return pin ?? route ?? relayedWindowOwnerRoute()
  }

  return activePopoutVisit(routedId, route, { runtimeId: boundId }) ? route : pin
}

/** Keep the binding scan off the streaming path. An owner's profile can
 * change even when the stored id and runtime id stay the same. */
function useStatusRuntime(boundId: null | string, routedId: null | string, search: string) {
  const id = useStoresSelector([$storedIdByRuntime, $sessions, $liveWorkRosterRoutes], () =>
    !boundId && routedId ? cachedRuntime(routedId) : boundId
  )
  const owner = useStoresSelector([$sessionStates, $runtimeSessionOwnersVersion], () =>
    id ? ($sessionStates.get()[id]?.owner ?? runtimeSessionOwner(id)) : undefined
  )

  return useStoresSelector([$sessions, $sessionOwnerHintsVersion, $sessionResumeRequest, $resumeVisit], () => {
    if (!id || !routedId) {
      return id
    }

    const target = statusRouteOwner(routedId, search, boundId)
    if (!target && boundId) {
      return boundId
    }

    const expected = target ?? knownSessionOwner($sessions.get(), routedId)
    const matches = isSessionOwnerRoute(expected)
      ? sessionOwnerMatchesRoute(owner, expected)
      : sameSessionOwner(owner, expected)

    return matches ? id : null
  })
}

/** Shared by the tray and its presence edge. A preview id is display-only:
 * it must never become the target of a control action or a refresh. */
export function useStatusBinding(sessionId: null | string): StatusBinding {
  const view = useSessionView()
  const { pathname, search } = useSurfaceLocation(view.kind === 'primary')
  const storedSessionId = useStore(view.$storedId)
  const { durableId, runtimeBelongsToRoute } = durableStatusTarget(view.kind, pathname, storedSessionId, sessionId)
  const boundStoredId = useStoreSelector($storedIdByRuntime, map => (sessionId ? (map[sessionId] ?? null) : null))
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
  const routedId = view.kind === 'primary' ? routeSessionId(pathname) : null
  const selectedContinuation = useStoreSelector($sessions, sessions =>
    Boolean(
      !runtimeBelongsToRoute &&
      sameStoredConversation &&
      routedId &&
      storedSessionId &&
      lineageAliases(routedId, sessions).includes(storedSessionId)
    )
  )
  const sameVisitRuntime = useStoresSelector([$sessions, $sessionResumeRequest, $resumeVisit], () => {
    if (!runtimeBelongsToRoute || !boundStoredId || sameStoredConversation || !routedId) {
      return false
    }

    const active = activePopoutVisit(routedId, sessionRouteOwner(search), { runtimeId: sessionId })

    return Boolean(active?.sameRuntime && active.inLineage)
  })
  const bound =
    selectedContinuation || (runtimeBelongsToRoute && (!boundStoredId || sameStoredConversation || sameVisitRuntime))
  const id = useStatusRuntime(bound ? sessionId : null, routedId, search)
  const actionSessionId = bound ? id : null
  const previewTodos = useStoreSelector($todosBySession, map => Boolean(!bound && id && todoListActive(map[id] ?? [])))
  const previewGoal = useStoresSelector([$sessionControlBySession, $goalsBySession], () =>
    Boolean(!bound && id && hasGoalRow(id))
  )
  const displaySessionId = previewTodos || previewGoal ? id : actionSessionId
  // The owner this pane's chat is routed to (a pop-out visit's explicit profile wins over the
  // window pin); goal dialogs key and route on it. Kept as a string so the selector stays stable.
  const ownerRouteKey = useStoresSelector([$sessions, $sessionResumeRequest, $resumeVisit], () => {
    const owner = routedId ? statusRouteOwner(routedId, search, bound ? sessionId : null) : null

    return owner ? JSON.stringify([owner.connectionId, owner.profile]) : ''
  })

  // Anchor only the editor, not the runtime used for actions. The selection
  // can already name the successor while the URL still names the original.
  const goalStoredId = useStoresSelector(
    [$resumeVisit, $sessions, $sessionResumeRequest, $sessionStates, $runtimeSessionOwnersVersion],
    () => {
      const request = $resumeVisit.get().request
      if (!request || !storedSessionId || !routedId || storedSessionId === request.sessionId) {
        return storedSessionId
      }
      const owner = statusRouteOwner(routedId, search, bound ? sessionId : null)
      const anchor = popoutSuccessorAnchor(storedSessionId, sessionId, owner)
      // During rotation the URL can still name any verified part of this visit.
      const onVisit = routedId === storedSessionId || activePopoutVisit(routedId, owner)?.inLineage
      return anchor && onVisit ? anchor : storedSessionId
    }
  )

  return {
    actionSessionId,
    goalStoredId,
    displaySessionId,
    ownerRouteKey,
    durableId,
    previewTodos,
    storedBound: sameStoredConversation,
    storedSessionId
  }
}

/** Live rows take over wholesale on bind, even if the new slice is empty. */
export function useDurableStatusItems(binding: StatusBinding) {
  const { actionSessionId, displaySessionId, durableId, previewTodos, storedBound } = binding
  const runtimeItems = useSessionSlice($statusItemsBySession, displaySessionId)
  const durableItems = useSessionSlice($durableStatusItemsByStoredSession, durableId)
  const runtimeSettled = useStoreSelector($backgroundSettledAtByRuntime, map =>
    Boolean(actionSessionId && map[actionSessionId] !== undefined)
  )
  const items = useMemo(() => {
    const rows = actionSessionId
      ? runtimeItems
      : runtimeItems.filter(
          item => (item.type === 'goal' && item.goalStatus !== 'done') || (item.type === 'todo' && previewTodos)
        )

    return mergeStatusItems(rows, durableItems, { runtimeReconciled: runtimeSettled, storedBound })
  }, [actionSessionId, durableItems, previewTodos, runtimeItems, runtimeSettled, storedBound])

  return {
    items,
    seededSubagents: !actionSessionId || !runtimeItems.some(item => item.type === 'subagent')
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
