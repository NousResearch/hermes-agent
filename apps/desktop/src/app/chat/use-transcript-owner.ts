import { useContext, useMemo } from 'react'

import { type TranscriptOwner, TranscriptOwnerContext } from '@/components/assistant-ui/transcript-owner-context'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHint,
  getSessionOwnerHints,
  knownSessionOwner,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from '@/store/session'
import {
  isSessionOwnerRoute,
  profileScopeForSessionOwner,
  type SessionOwnerRoute,
  type SessionOwnerScope
} from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from '@/store/session-runtime-owners'
import { $sessionStates, $sessionTiles, knownOwnerForSession } from '@/store/session-states'

import { tileOwnerRoute } from './session-tile-owner'
import { useSessionView } from './session-view'

/** A chat known by profile alone was listed by the primary machine; the ACTIVE machine is never a guess. */
function exactRoute(owner: SessionOwnerScope): null | SessionOwnerRoute {
  const route =
    typeof owner === 'string' ? { connectionId: $primaryGatewayRoute.get().connectionId, profile: owner } : owner

  const connectionId = route?.connectionId?.trim()
  const profile = route?.profile.trim()

  return route && connectionId && profile ? { ...route, connectionId, profile } : null
}

/** The same owner as Settings names it: the profile that machine itself serves. */
function exactOwner(owner: SessionOwnerScope): null | TranscriptOwner {
  const scope = profileScopeForSessionOwner(exactRoute(owner))

  return scope && typeof scope === 'object' && scope.connectionId && scope.profile?.trim()
    ? { connectionId: scope.connectionId, profile: scope.profile.trim() }
    : null
}

/** Two machines can hold the same stored id; every place that names an owner for it must agree. */
function storedIdIsAmbiguous(sessionId: string): boolean {
  const owners = [
    ...$sessionTiles
      .get()
      .filter(tile => tile.storedSessionId === sessionId)
      .map(tile => tile.ownerRoute ?? tile.ownerProfile),
    ...getSessionOwnerHints(sessionId),
    ...ownerLookupSessionRows()
      .filter(row => sessionMatchesStoredId(row, sessionId))
      .map(row => knownSessionOwner([row], sessionId))
  ].flatMap(owner => exactOwner(owner) ?? [])

  return new Set(owners.map(owner => JSON.stringify([owner.connectionId, owner.profile]))).size > 1
}

/** The owner of the chat on screen, or undefined when it is not certain: the exact route its running session
 *  is bound to, else the ladder its turns route by when only one machine is known to hold `sessionId`. */
function transcriptScope(sessionId: null | string, runtimeId: null | string): SessionOwnerScope {
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  if (sessionId && state?.storedSessionId === sessionId) {
    const bound = state.owner ?? runtimeSessionOwner(runtimeId)

    if (isSessionOwnerRoute(bound)) {
      // An event names the connection's own profile alias; the hint knows the profile behind it.
      return bound.targetProfile ? bound : (getSessionOwnerHint(sessionId, bound) ?? bound)
    }
  }

  return !sessionId || storedIdIsAmbiguous(sessionId) ? undefined : knownOwnerForSession(sessionId)
}

const OWNER_STORES = [
  $sessionStates,
  $sessionTiles,
  $sessions,
  $cronSessions,
  $messagingSessions,
  $unlistedSessionOwnerRows,
  $sessionOwnerHintsVersion,
  $runtimeSessionOwnersVersion,
  $primaryGatewayRoute
]

/** The owner of the text this is drawn in: the writer given by its surface, else the chat whose messages
 *  are on screen (not the one being switched to). */
export function useTranscriptOwner(): null | TranscriptOwner {
  const given = useContext(TranscriptOwnerContext)
  const view = useSessionView()

  const key = useStoresSelector([view.$transcriptStoredId, view.$runtimeId, ...OWNER_STORES], () =>
    JSON.stringify(
      given === undefined ? exactOwner(transcriptScope(view.$transcriptStoredId.get(), view.$runtimeId.get())) : given
    )
  )

  return useMemo(() => JSON.parse(key) as null | TranscriptOwner, [key])
}

export interface TranscriptChat {
  /** The connection and profile the message box beside this chat files its model picks and catalog under. */
  modelOwner: { connectionId?: string; profile: string }
  route: SessionOwnerRoute
  runtimeId: string
}

/** What contrib/surfaces.tsx (main pane) and session-tile.tsx pass their model menus. One chat's picks must
 *  share one key, or an older one failing late rolls back over a newer one made in the other control. */
function modelOwnerOf(route: SessionOwnerRoute, sessionId: string, primary: boolean): TranscriptChat['modelOwner'] {
  const active = $activeConnectionId.get()

  if (primary && (active ?? $primaryGatewayRoute.get().connectionId) === route.connectionId) {
    return { ...(active ? { connectionId: active } : {}), profile: $activeGatewayProfile.get() }
  }

  const own = (primary ? undefined : tileOwnerRoute($sessionTiles.get(), ownerLookupSessionRows(), sessionId)) ?? route

  return { connectionId: own.connectionId, profile: own.targetProfile || own.profile }
}

/** The running chat whose own messages this is drawn in, and the route its requests take. Null outside a chat
 *  (a group room, a Kanban card), while the chat has no session yet, and when its machine is not certain. */
export function useTranscriptChat(): null | TranscriptChat {
  const outside = useContext(TranscriptOwnerContext) !== undefined
  const view = useSessionView()

  const stores = [
    view.$transcriptStoredId,
    view.$runtimeId,
    $activeConnectionId,
    $activeGatewayProfile,
    ...OWNER_STORES
  ]

  const key = useStoresSelector(stores, () => {
    const sessionId = view.$transcriptStoredId.get()
    const runtimeId = view.$runtimeId.get()

    if (outside || !sessionId || !runtimeId || $sessionStates.get()[runtimeId]?.storedSessionId !== sessionId) {
      return 'null'
    }

    const route = exactRoute(transcriptScope(sessionId, runtimeId))

    return JSON.stringify(
      route && { modelOwner: modelOwnerOf(route, sessionId, view.kind === 'primary'), route, runtimeId }
    )
  })

  return useMemo(() => JSON.parse(key) as null | TranscriptChat, [key])
}
