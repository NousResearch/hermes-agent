import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, $newChatRoute } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  knownSessionOwner,
  sessionMatchesStoredId
} from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

export interface ChatOwner {
  /** The chat's list row, when a list has it. */
  row: SessionInfo | undefined
  /** The agent (profile) that owns the chat; undefined while an existing chat's owner is unknown. */
  profile: string | undefined
  /** The connection that owns it (undefined: the ambient source). */
  connectionId: string | undefined
  /** Known by profile alone; `connectionId` is then only the primary shown for it. */
  profileOnly: boolean
}

/**
 * A chat's display owner as a matched pair: the route the user navigated to
 * outranks a resume hint, which may lag the open or name an older open of the
 * same id on another gateway. A hint supplies whichever half the route lacks.
 */
export function chatOwnerRoute(
  routeOwner: null | { connectionId: string; profile: string } | undefined,
  hintedOwner: SessionOwnerRoute | undefined
): Pick<ChatOwner, 'connectionId' | 'profile'> {
  return {
    connectionId: routeOwner?.connectionId ?? hintedOwner?.connectionId,
    profile: routeOwner?.profile ?? hintedOwner?.targetProfile ?? hintedOwner?.profile
  }
}

/** Who owns a chat (or the draft when `sessionId` is null): the tile's own route, else the owner the
 *  lists know, else for a draft the agent pinned for it. An unresolved existing chat never borrows
 *  the ambient agent. */
export function useChatOwner(sessionId: null | string): ChatOwner {
  const tiles = useStore($sessionTiles)
  const profile = useStore($activeGatewayProfile)
  const primary = useStore($primaryGatewayRoute)
  // A draft belongs to the agent pinned for it (session.create reads the same route), which the
  // ambient profile only follows once that agent's backend is in front.
  const draft = useStore($newChatRoute)

  const sessions = useStore($sessions)
  const cronSessions = useStore($cronSessions)
  const messagingSessions = useStore($messagingSessions)
  const unlistedSessionOwnerRows = useStore($unlistedSessionOwnerRows)

  const rows = useMemo(
    () => [...sessions, ...cronSessions, ...messagingSessions, ...unlistedSessionOwnerRows],
    [sessions, cronSessions, messagingSessions, unlistedSessionOwnerRows]
  )
  const row = sessionId ? rows.find(session => sessionMatchesStoredId(session, sessionId)) : undefined
  const route = sessionId ? (tileOwnerRoute(tiles, rows, sessionId) ?? knownSessionOwner(rows, sessionId)) : undefined

  const ownerProfile =
    typeof route === 'string' ? route : (route?.profile ?? (!sessionId ? (draft?.profile ?? profile) : undefined))

  const connectionId =
    route && typeof route === 'object'
      ? route.connectionId
      : sessionId
        ? (primary.connectionId ?? undefined)
        : (draft?.connectionId ?? undefined)

  return { row, profile: ownerProfile, connectionId, profileOnly: typeof route === 'string' }
}

export interface ChatSetupOwner {
  connectionId?: string
  profile: string
}

/** Whose provider setup a chat opens: its own agent, which the window may not be on. The ambient pair stands in
 *  only for a half the chat does not name. */
export function useChatSetupOwner(
  sessionId: null | string,
  ambientConnectionId: string | undefined,
  ambientProfile: string
): ChatSetupOwner {
  const chat = useChatOwner(sessionId)

  return { connectionId: chat.connectionId ?? ambientConnectionId, profile: chat.profile ?? ambientProfile }
}
