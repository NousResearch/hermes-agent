import { sessionWindowKey } from '@/lib/browser-window'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessions,
  lineageAliases,
  requestSessionResume
} from '@/store/session'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { $botChatScopes, $sessionTiles, runtimeSessionOwner, type SessionTile } from '@/store/session-states'
import { openSessionInNewWindow } from '@/store/windows'

import {
  mainChatOccupied,
  openSession,
  type OpenSessionIntent,
  type OpenSessionNavigate,
  type OpenSessionWorkspaceScope
} from './open-session'
import { appViewForPath, isOverlayView, sessionRoute } from './routes'

/** The (connection, profile) a click names as the session's owner. */
export interface SessionFocusOwner {
  connectionId?: null | string
  profile?: null | string
}

export type NotificationFocusAction =
  | { kind: 'open'; queueMainResumeOwner?: SessionOwnerRoute; scope: OpenSessionWorkspaceScope | undefined }
  | { kind: 'popout'; ownerRoute?: SessionOwnerRoute }

function runtimeOwnerWindowKey(
  runtimeId: null | string | undefined,
  storedId: string,
  ambientConnectionId: null | string,
  fallbackProfile: string
): string {
  const runtimeOwner = runtimeSessionOwner(runtimeId)

  if (runtimeOwner && typeof runtimeOwner === 'object') {
    return sessionWindowKey({
      connectionId: runtimeOwner.connectionId,
      profile: runtimeOwner.profile,
      sessionId: storedId
    })
  }

  return sessionWindowKey({
    connectionId: ambientConnectionId,
    profile: typeof runtimeOwner === 'string' ? runtimeOwner : fallbackProfile,
    sessionId: storedId
  })
}

function tileOwnerWindowKey(
  tile: SessionTile,
  storedId: string,
  ambientConnectionId: null | string,
  ambientProfile: string
): string {
  if (tile.ownerRoute) {
    return sessionWindowKey({
      connectionId: tile.ownerRoute.connectionId,
      profile: tile.ownerRoute.targetProfile ?? tile.ownerRoute.profile,
      sessionId: storedId
    })
  }

  return runtimeOwnerWindowKey(tile.runtimeId, storedId, ambientConnectionId, tile.ownerProfile ?? ambientProfile)
}

function botScopeOwnerWindowKey(
  ownerRoute: OpenSessionWorkspaceScope['ownerRoute'],
  storedId: string,
  ambientConnectionId: null | string,
  ambientProfile: string
): string {
  const connectionId = isSessionOwnerRoute(ownerRoute) ? ownerRoute.connectionId : ambientConnectionId
  const profile = isSessionOwnerRoute(ownerRoute)
    ? (ownerRoute.targetProfile ?? ownerRoute.profile)
    : (ownerRoute ?? ambientProfile)

  return sessionWindowKey({ connectionId, profile, sessionId: storedId })
}

function explicitNotificationOwnerRoute(
  focusOwner: { connectionId?: null | string; profile?: null | string },
  ambientConnectionId: null | string
): SessionOwnerRoute | undefined {
  const connectionId = focusOwner.connectionId?.trim() || ambientConnectionId

  if (!connectionId) {
    return undefined
  }

  return { connectionId, profile: focusOwner.profile?.trim() || 'default' }
}

/** Where a click naming one session and the (connection, profile) that owns it lands: the existing
 *  tile or main ONLY when that surface is the named owner's, a pop-out when another owner's same-id
 *  chat already holds it, else beside what is loaded with the owner pinned. */
export function resolveNotificationFocusAction(
  storedId: string,
  focusOwner: { connectionId?: null | string; profile?: null | string } | undefined,
  activeProfile: string
): NotificationFocusAction {
  if (!focusOwner) {
    const scope = $sessionTiles.get().find(tile => tile.storedSessionId === storedId) ?? $botChatScopes.get()[storedId]

    return { kind: 'open', scope: scope ? { ...scope, workspaceMode: scope.workspaceMode ?? 'sessions' } : undefined }
  }

  const ambientConnectionId = $connection.get()?.connectionId ?? null
  const ambientProfile = $connection.get()?.profile ?? activeProfile
  const targetKey = sessionWindowKey({
    connectionId: focusOwner.connectionId,
    profile: focusOwner.profile,
    sessionId: storedId
  })
  const explicitOwnerRoute = explicitNotificationOwnerRoute(focusOwner, ambientConnectionId)

  const aliases = lineageAliases(storedId, $sessions.get())
  // focusOpenSession reveals the FIRST alias match in $sessionTiles regardless
  // of owner; only reuse it when that exact tile belongs to the notified owner.
  const firstAliasTile = $sessionTiles.get().find((tile: SessionTile) => aliases.includes(tile.storedSessionId))

  if (firstAliasTile) {
    if (tileOwnerWindowKey(firstAliasTile, storedId, ambientConnectionId, ambientProfile) === targetKey) {
      return { kind: 'open', scope: { ...firstAliasTile, workspaceMode: firstAliasTile.workspaceMode ?? 'sessions' } }
    }

    return { kind: 'popout', ownerRoute: explicitOwnerRoute }
  }

  // Another gateway already owns this stored id (or an alias in its compression
  // lineage) in main: pop out the notified owner in its own tab without
  // touching the open surface.
  const mainCollides =
    aliases.includes($selectedStoredSessionId.get() ?? '') &&
    runtimeOwnerWindowKey($activeSessionId.get(), storedId, ambientConnectionId, ambientProfile) !== targetKey

  if (mainCollides) {
    return { kind: 'popout', ownerRoute: explicitOwnerRoute }
  }

  const botScope = $botChatScopes.get()[storedId]

  if (
    botScope &&
    botScopeOwnerWindowKey(botScope.ownerRoute, storedId, ambientConnectionId, ambientProfile) === targetKey
  ) {
    return { kind: 'open', scope: { ...botScope, workspaceMode: botScope.workspaceMode ?? 'sessions' } }
  }

  // When main is a blank draft and no tile exists, openSession(..., 'stack')
  // routes into main by stored id alone; seed requestSessionResume so route
  // resume keeps the captured notification owner over any same-id Hub row/hint.
  const queueMainResumeOwner =
    explicitOwnerRoute && !mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())
      ? explicitOwnerRoute
      : undefined

  return {
    kind: 'open',
    queueMainResumeOwner,
    scope: { ownerRoute: explicitOwnerRoute, workspaceMode: 'sessions' }
  }
}

/** Carry out a resolved focus. A pop-out leaves this window untouched; any other open first closes an
 *  overlay (Settings, Cron, …) over the workspace, without moving main, so the focused chat is visible. */
export function runNotificationFocusAction(
  storedId: string,
  action: NotificationFocusAction,
  navigate: OpenSessionNavigate,
  pathname: string,
  intent: OpenSessionIntent = 'stack'
): void {
  if (action.kind === 'popout') {
    void openSessionInNewWindow(storedId, { ownerRoute: action.ownerRoute })

    return
  }

  if (action.queueMainResumeOwner) {
    requestSessionResume(storedId, action.queueMainResumeOwner)
  }

  if (isOverlayView(appViewForPath(pathname))) {
    navigate(sessionRoute($selectedStoredSessionId.get() ?? ''), { replace: true })
  }

  openSession(storedId, navigate, intent, action.scope)
}
