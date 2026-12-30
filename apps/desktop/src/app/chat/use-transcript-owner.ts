import { useContext, useMemo } from 'react'

import { type TranscriptOwner, TranscriptOwnerContext } from '@/components/assistant-ui/transcript-owner-context'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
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
  type SessionOwnerScope
} from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from '@/store/session-runtime-owners'
import { $sessionStates, $sessionTiles, knownOwnerForSession } from '@/store/session-states'

import { useSessionView } from './session-view'

/** A chat known by profile alone was listed by the primary machine; the ACTIVE machine is never a guess. */
function exactOwner(owner: SessionOwnerScope): null | TranscriptOwner {
  const scope = profileScopeForSessionOwner(owner)

  const { connectionId, profile } =
    typeof scope === 'string'
      ? { connectionId: $primaryGatewayRoute.get().connectionId, profile: scope }
      : (scope ?? {})

  return connectionId?.trim() && profile?.trim() ? { connectionId: connectionId.trim(), profile: profile.trim() } : null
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

/** The owner of the chat on screen, or null when it is not certain: the exact route its running session
 *  is bound to, else the ladder its turns route by when only one machine is known to hold `sessionId`. */
export function transcriptOwner(sessionId: null | string, runtimeId: null | string): null | TranscriptOwner {
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  if (sessionId && state?.storedSessionId === sessionId) {
    const bound = state.owner ?? runtimeSessionOwner(runtimeId)

    if (isSessionOwnerRoute(bound)) {
      // An event names the connection's own profile alias; the hint knows the profile behind it.
      return exactOwner(bound.targetProfile ? bound : (getSessionOwnerHint(sessionId, bound) ?? bound))
    }
  }

  return !sessionId || storedIdIsAmbiguous(sessionId) ? null : exactOwner(knownOwnerForSession(sessionId))
}

/** The owner of the text this is drawn in: the writer given by its surface, else the chat whose messages
 *  are on screen (not the one being switched to). */
export function useTranscriptOwner(): null | TranscriptOwner {
  const given = useContext(TranscriptOwnerContext)
  const view = useSessionView()

  const key = useStoresSelector(
    [
      view.$transcriptStoredId,
      view.$runtimeId,
      $sessionStates,
      $sessionTiles,
      $sessions,
      $cronSessions,
      $messagingSessions,
      $unlistedSessionOwnerRows,
      $sessionOwnerHintsVersion,
      $runtimeSessionOwnersVersion,
      $primaryGatewayRoute
    ],
    () =>
      JSON.stringify(
        given === undefined ? transcriptOwner(view.$transcriptStoredId.get(), view.$runtimeId.get()) : given
      )
  )

  return useMemo(() => JSON.parse(key) as null | TranscriptOwner, [key])
}
