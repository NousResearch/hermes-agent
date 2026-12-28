import { useMemo } from 'react'

import { useStoresSelector } from '@/lib/use-session-slice'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows
} from '@/store/session'
import { profileScopeForSessionOwner } from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion } from '@/store/session-runtime-owners'
import { $sessionTiles, knownOwnerForSession } from '@/store/session-states'

import { useSessionView } from './session-view'

/** The exact machine and profile a chat's turns run on. */
export interface TranscriptOwner {
  connectionId: string
  profile: string
}

/** The owner of `sessionId` by the ladder its own turns route by, or null when it is not certain. A
 *  chat known by profile alone was listed by the primary machine; the ACTIVE machine is never a guess. */
export function transcriptOwner(sessionId: null | string): null | TranscriptOwner {
  const scope = profileScopeForSessionOwner(knownOwnerForSession(sessionId))

  const { connectionId, profile } =
    typeof scope === 'string' ? { connectionId: $primaryGatewayRoute.get().connectionId, profile: scope } : (scope ?? {})

  return connectionId?.trim() && profile?.trim() ? { connectionId: connectionId.trim(), profile: profile.trim() } : null
}

/** The owner of the chat whose messages this surface is painting (not the one being switched to). */
export function useTranscriptOwner(): null | TranscriptOwner {
  const view = useSessionView()

  const key = useStoresSelector(
    [
      view.$transcriptStoredId,
      $sessionTiles,
      $sessions,
      $cronSessions,
      $messagingSessions,
      $unlistedSessionOwnerRows,
      $sessionOwnerHintsVersion,
      $runtimeSessionOwnersVersion,
      $primaryGatewayRoute
    ],
    () => JSON.stringify(transcriptOwner(view.$transcriptStoredId.get()))
  )

  return useMemo(() => JSON.parse(key) as null | TranscriptOwner, [key])
}
