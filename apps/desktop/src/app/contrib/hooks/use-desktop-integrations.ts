import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { resumeAccountConnect } from '@/app/capabilities/connectors/data/deep-link'
import { closeActiveTab } from '@/app/chat/close-tab'
import { commandFocusedPreview } from '@/app/chat/right-rail/preview-nav'
import { mainChatOccupied, openSession, type OpenSessionWorkspaceScope, promoteSessionToMain } from '@/app/open-session'
import { commandFocusedTerminal, wordEraseFocusedTerminal } from '@/app/right-sidebar/terminal/terminal-context-menu'
import { openConnectionDoneLink } from '@/components/assistant-ui/connector-tool'
import { $diskPluginsScanPending } from '@/contrib/runtime-loader'
import { getSession } from '@/hermes'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { sessionWindowKey } from '@/lib/browser-window'
import { resolveDeepLinkAction } from '@/lib/deeplink-routes'
import { pathFromHermesDeepLink, resolveHermesOpenPath } from '@/lib/hermes-open-target'
import { storedSessionIdForNotification } from '@/lib/session-ids'
import { announceNewSessionDraftKey } from '@/store/composer'
import { recordAction } from '@/store/desktop-metrics'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  clearSecondaryConnectionsHydrating,
  markSecondaryConnectionsHydrating,
  onKeptRouteOpened,
  onSecondaryRouteOpened
} from '@/store/gateway-kept-routes'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  type FocusedChat,
  focusedChatRow,
  getLastFocusedChat,
  ownerHasListed,
  setLastFocusedChat
} from '@/store/last-focused-chat'
import { requestMcpInstallFromDeepLink } from '@/store/mcp-deeplink-install'
import { startMcpHealthChecker, stopMcpHealthChecker } from '@/store/mcp-health'
import {
  clearPluginNotifyHandlers,
  invokePluginNotifyAction,
  invokePluginNotifyActivate,
  respondToApprovalAction
} from '@/store/native-notifications'
import { requestPluginCatalogInstallFromDeepLink } from '@/store/plugin-catalog-install'
import { openPluginInstallRequest } from '@/store/plugin-install-request'
import { openFolderAsProject } from '@/store/projects'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  forgetSessionOwnerHintsForSession,
  getRememberedRoute,
  getRememberedSessionId,
  getSessionOwnerHint,
  lineageAliases,
  requestSessionResume,
  resolveComposerSessionKey,
  sessionBelongsToProfile,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow,
  setRememberedRoute,
  setRememberedSessionId,
  setSessionOwnerHint
} from '@/store/session'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import {
  $botChatScopes,
  $sessionTiles,
  runtimeSessionOwner,
  type SessionTile,
  storedSessionIdForRuntimeId
} from '@/store/session-states'
import { onSessionsChanged } from '@/store/session-sync'
import { requestSkillInstallFromDeepLink } from '@/store/skill-deeplink-install'
import { openUpdatesWindow, startUpdatePoller, stopUpdatePoller } from '@/store/updates'
import {
  isBrowserWindow,
  isHudWindow,
  isPeerInstanceWindow,
  isSecondaryWindow,
  openSessionInNewWindow
} from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { requestComposerFocus, requestComposerInsert } from '../../chat/composer/focus'
import { appViewForPath, isOverlayView, NEW_CHAT_ROUTE, routeSessionId, sessionRoute } from '../../routes'

import { resolveRememberedSessionId } from './remembered-session'

// Trailing window that folds a burst of kept-route opens into one list refresh.
const KEPT_ROUTE_REFRESH_COALESCE_MS = 400

type RememberedSession = Pick<
  SessionInfo,
  '_lineage_root_id' | 'connection_id' | 'id' | 'parent_session_id' | 'profile' | 'source'
>

interface DesktopIntegrationsParams {
  activeProfile: string
  chatOpen: boolean
  /** True while a new session is being created from `/` so cold-start restore must not hijack it. */
  creatingSessionRef?: { readonly current: boolean }
  hasPreview: boolean
  locationPathname: string
  navigate: (to: string, options?: { replace?: boolean }) => void
  profileReady: boolean
  refreshSessions: () => Promise<unknown> | unknown
  /** `display.resume_last_session`; `undefined` while the config record is still loading. */
  resumeLastSession: boolean | undefined
  resumeExhaustedSessionId: null | string
  routedSessionId: null | string
  runtimeIdByStoredSessionId: { readonly current: Map<string, string> }
  sessions: readonly RememberedSession[]
}

/**
 * All the Electron-main / OS / cross-window integrations the shell listens for:
 * update polling, the ⌘W close shortcut, deep links, native-notification
 * navigation, preview-shortcut enablement, remembered-session restore, and
 * cross-window session-list sync. Kept out of the wiring controller so the
 * "talks to the desktop shell" surface reads as one unit.
 */
/** Coalesce sidebar session refreshes whenever a secondary gateway joins the pool or becomes
 *  reachable in `$fleetRoster` after initial primary boot (HADESK-234). Tracks seen secondary
 *  connectionIds so steady-state roster polls never loop, and marks newly joined sources
 *  hydrating until the post-connect refresh settles. */
function useSecondaryGatewaySessionRefresh(refreshSessions: () => Promise<unknown> | unknown): void {
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined
    let disposed = false
    const seenRosterSecondaries = new Set<string>()
    const seenOpenedSecondaries = new Set<string>()
    // Secondaries that already completed an initial post-connect refresh stay
    // stale-while-revalidate on later offline/online blips: we still refresh
    // silently, without re-marking them hydrating ("Loading…") on settled cards.
    const hydratedSecondaries = new Set<string>()
    const pendingHydrating = new Set<string>()

    const scheduleRefresh = (connectionId?: string) => {
      if (connectionId && !hydratedSecondaries.has(connectionId)) {
        pendingHydrating.add(connectionId)
        markSecondaryConnectionsHydrating([connectionId])
      }

      clearTimeout(timer)
      timer = setTimeout(() => {
        timer = undefined
        const batch = [...pendingHydrating]
        pendingHydrating.clear()

        void Promise.resolve(refreshSessions()).then(
          () => {
            for (const id of batch) {
              hydratedSecondaries.add(id)
            }

            if (batch.length > 0) {
              clearSecondaryConnectionsHydrating(batch)
            }
          },
          () => {
            if (batch.length > 0) {
              clearSecondaryConnectionsHydrating(batch)
            }
          }
        )
      }, KEPT_ROUTE_REFRESH_COALESCE_MS)
    }

    const offKept = onKeptRouteOpened(() => scheduleRefresh())

    const offSecondary = onSecondaryRouteOpened(connectionId => {
      const primaryId = $primaryGatewayRoute.get().connectionId || $fleetRoster.get()?.primaryConnectionId || null

      if (connectionId === primaryId || seenOpenedSecondaries.has(connectionId)) {
        return
      }

      seenOpenedSecondaries.add(connectionId)
      scheduleRefresh(connectionId)
    })

    const offRoster = $fleetRoster.subscribe(roster => {
      if (!roster) {
        return
      }

      const primaryId = roster.primaryConnectionId || $primaryGatewayRoute.get().connectionId || null
      const reachableNow = new Set<string>()

      for (const source of roster.sources) {
        if (source.reachable && source.connectionId && source.connectionId !== primaryId) {
          reachableNow.add(source.connectionId)
        }
      }

      // Drop sources that went offline so a later reconnect refreshes cleanly once.
      for (const id of [...seenRosterSecondaries]) {
        if (!reachableNow.has(id)) {
          seenRosterSecondaries.delete(id)
          seenOpenedSecondaries.delete(id)
        }
      }

      for (const id of reachableNow) {
        if (!seenRosterSecondaries.has(id)) {
          seenRosterSecondaries.add(id)
          scheduleRefresh(id)
        }
      }
    })

    return () => {
      disposed = true
      offKept()
      offSecondary()
      offRoster()
      clearTimeout(timer)

      if (disposed && pendingHydrating.size > 0) {
        clearSecondaryConnectionsHydrating(pendingHydrating)
        pendingHydrating.clear()
      }
    }
  }, [refreshSessions])
}

// How long a cold start holds out for the remembered chat's owner to list its
// chats. Another connection (an SSH or remote gateway) can answer well after the
// startup agent does; past this, the owner is treated as gone.
const FOCUSED_OWNER_WAIT_MS = 10_000

interface ColdStartRestoreContext {
  activeProfile: string
  /** True once the remembered chat's owner has had FOCUSED_OWNER_WAIT_MS to list its chats. */
  focusedOwnerWaitOver: boolean
  creatingSessionRef?: { readonly current: boolean }
  diskPluginsScanPending: boolean
  leftNewChatRef: { current: boolean }
  locationPathname: string
  navigate: (to: string, options?: { replace?: boolean }) => void
  resumeLastSession: boolean | undefined
  sessions: readonly RememberedSession[]
}

function findStoredSessionRow(sessions: readonly RememberedSession[], id: string): RememberedSession | undefined {
  return sessions.find(session => sessionMatchesStoredId(session, id))
}

/**
 * The same owner hygiene the click path (`openStoredSession`) applies to a list
 * row: an untagged row is owned by the ambient backend, so a stale explicit hint
 * must not survive into pathname-driven resume (#97809).
 */
function repairOwnerHintsForRestore(sessions: readonly RememberedSession[], id: string): void {
  const row = findStoredSessionRow(sessions, id)

  if (!row) {
    return
  }

  const ownerRoute = sessionOwnerRouteFromRow(row)

  if (ownerRoute) {
    setSessionOwnerHint(id, ownerRoute)
  } else {
    forgetSessionOwnerHintsForSession(id)
  }
}

/**
 * Reopen the chat on screen at quit through the owner it was remembered with,
 * whichever agent that is. Only a listed row that still names that exact owner
 * qualifies; a deleted chat, or one whose agent is gone, drops the entry so the
 * startup agent's own remembered chat restores instead.
 */
function tryRestoreFocusedChat({ navigate, sessions }: ColdStartRestoreContext, chat: FocusedChat | null): boolean {
  if (!chat) {
    return false
  }

  const row = focusedChatRow(sessions, chat)
  const ownerRoute = row?.source === 'subagent' ? undefined : sessionOwnerRouteFromRow(row)

  if (!ownerRoute) {
    setLastFocusedChat(null, undefined)

    return false
  }

  // The click path's owner pinning (openStoredSessionFromWiring): the resume
  // dials this row's backend, never the active profile's.
  setSessionOwnerHint(chat.id, ownerRoute)
  requestSessionResume(chat.id, ownerRoute)
  announceNewSessionDraftKey(resolveComposerSessionKey(chat.id, sessions))
  navigate(sessionRoute(chat.id), { replace: true })

  return true
}

function tryRestoreRememberedRoute(
  { activeProfile, navigate, sessions }: ColdStartRestoreContext,
  route: null | string,
  routeSession: null | string
): boolean {
  const restorableRouteSession =
    routeSession && findStoredSessionRow(sessions, routeSession)?.source !== 'subagent' ? routeSession : null

  if (
    route &&
    route !== NEW_CHAT_ROUTE &&
    !isOverlayView(appViewForPath(route)) &&
    (!routeSession || (restorableRouteSession && sessionBelongsToProfile(sessions, routeSession, activeProfile)))
  ) {
    // The user may have started typing on the fresh chat while the backend was
    // still coming up; the composer moves that draft onto the restored session (#114122).
    if (routeSession) {
      repairOwnerHintsForRestore(sessions, routeSession)
    }

    announceNewSessionDraftKey(routeSession && resolveComposerSessionKey(routeSession, sessions))
    navigate(route, { replace: true })

    return true
  }

  // A remembered route carried a session id we can no longer validate —
  // clear the stale entry so the next cold start won't re-try it.
  if (routeSession) {
    setRememberedRoute(null, activeProfile)
  }

  return false
}

/**
 * The route on screen now, query included. HashRouter keeps it in `location.hash`, and a direct
 * hash write (tour steps, settings deep links) moves it before the router
 * re-renders this hook with the new pathname.
 */
function liveRoutePath(): string {
  return window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE
}

function restoreRememberedSession(
  { activeProfile, creatingSessionRef, leftNewChatRef, navigate, sessions }: ColdStartRestoreContext,
  last: string
): void {
  // Fast path: a listed, non-delegate row restores directly without a by-id fetch.
  if (
    findStoredSessionRow(sessions, last)?.source !== 'subagent' &&
    sessionBelongsToProfile(sessions, last, activeProfile)
  ) {
    repairOwnerHintsForRestore(sessions, last)
    announceNewSessionDraftKey(resolveComposerSessionKey(last, sessions))
    navigate(sessionRoute(last), { replace: true })

    return
  }

  // Unlisted (or delegate row in a list slice): resolve by id. A delegate child
  // repairs to its parent (#56983), an orphan or foreign-profile id clears, and
  // a fetch failure keeps the remembered value for the next launch.
  // The route is `/` here, so only a departure from now on may cancel this restore.
  leftNewChatRef.current = false
  void resolveRememberedSessionId(last, getSession)
    .then(remembered => {
      if (!remembered || !sessionBelongsToProfile(sessions, remembered, activeProfile)) {
        setRememberedSessionId(null, activeProfile)

        return
      }

      // Do not hijack if the user started creating a session or navigated
      // away from `/` while the remembered-session lookup was in flight. The
      // live hash also catches a route change this hook has not rendered yet.
      if (creatingSessionRef?.current || leftNewChatRef.current || liveRoutePath() !== NEW_CHAT_ROUTE) {
        return
      }

      repairOwnerHintsForRestore(sessions, remembered)
      announceNewSessionDraftKey(resolveComposerSessionKey(remembered, sessions))
      setRememberedSessionId(remembered, activeProfile)
      navigate(sessionRoute(remembered), { replace: true })
    })
    .catch(() => undefined)
}

/**
 * The listed row on screen for a routed id. Same-id twins (#92454) are told apart by the
 * owner the chat was last opened through: the explicit resume request, else its only hint.
 */
function routedOwnerRow(sessions: readonly RememberedSession[], id: string): RememberedSession | undefined {
  const rows = sessions.filter(row => sessionMatchesStoredId(row, id))
  const request = $sessionResumeRequest.get()
  const owner = (request?.sessionId === id ? request.ownerRoute : undefined) ?? getSessionOwnerHint(id)

  if (!owner) {
    return rows.length === 1 ? rows[0] : undefined
  }

  return rows.find(row => {
    const route = sessionOwnerRouteFromRow(row)

    return route?.connectionId === owner.connectionId && route.profile === (owner.targetProfile ?? owner.profile)
  })
}

/** Remember the routed chat for the next launch whatever agent owns it; a delegate child stands in for its parent. */
function rememberFocusedChat(sessions: readonly RememberedSession[], routedSessionId: string): void {
  const routed = routedOwnerRow(sessions, routedSessionId)
  const id = routed?.source === 'subagent' ? routed.parent_session_id || null : routedSessionId
  const row = id === routedSessionId ? routed : id ? routedOwnerRow(sessions, id) : undefined

  // An owner this refresh cannot pin (a row not listed yet, twins with no open request)
  // keeps what was remembered for the same chat rather than forgetting it.
  if (!row && id && getLastFocusedChat()?.id === id) {
    return
  }

  setLastFocusedChat(id, row)
}

interface RememberNavigationInput {
  activeProfile: string
  locationPathname: string
  resumeExhaustedSessionId: null | string | undefined
  routedSessionId: null | string
  sessions: readonly RememberedSession[]
}

function rememberNavigation({
  activeProfile,
  locationPathname,
  resumeExhaustedSessionId,
  routedSessionId,
  sessions
}: RememberNavigationInput): void {
  // Remember the open chat (session id for notifications/resume) AND the last
  // non-overlay route (a page like /skills, or a session route) per profile.
  // Session-shaped routes require an explicit matching owner; unresolved and
  // wrong-profile rows must not replace known-safe navigation.
  // The resume-exhausted session must not be written back into remembered
  // navigation: the cleanup effect above drops it once, but this
  // persistence effect re-runs on every session-list refresh while its
  // deps are unchanged — without the barrier the dead id outlives every
  // restart and the window boots into the resume-error screen each time.
  const exhausted = routedSessionId !== null && routedSessionId === resumeExhaustedSessionId

  if (routedSessionId && !exhausted) {
    rememberFocusedChat(sessions, routedSessionId)
  }

  if (routedSessionId && !exhausted && sessionBelongsToProfile(sessions, routedSessionId, activeProfile)) {
    // A delegate child (source='subagent') is never itself a rememberable
    // destination: it is invisible in the sidebar, so a restart would resume
    // an orphan chat while the sidebar highlights its parent (#56983).
    // `/branch` children also carry parent_session_id but ARE user-facing —
    // source, not parenthood, is the discriminator.
    const routedRow = sessions.find(session => sessionMatchesStoredId(session, routedSessionId))

    const rememberedSessionId = routedRow?.source === 'subagent' ? routedRow.parent_session_id || null : routedSessionId

    if (rememberedSessionId) {
      setRememberedSessionId(rememberedSessionId, activeProfile)
      setRememberedRoute(
        rememberedSessionId === routedSessionId ? locationPathname : sessionRoute(rememberedSessionId),
        activeProfile
      )
    }
  } else if (!routedSessionId && !isOverlayView(appViewForPath(locationPathname))) {
    setRememberedRoute(locationPathname, activeProfile)
    setLastFocusedChat(null, undefined)
  }
}

/**
 * Whether the remembered chat's owner may still list it. The startup agent's chats
 * can list before the owner's do (a slower remote gateway), so an unlisted row only
 * reads as gone once that owner has listed something or the bounded wait ran out.
 */
function focusedChatPending({ focusedOwnerWaitOver, sessions }: ColdStartRestoreContext, chat: FocusedChat | null) {
  if (!chat) {
    return false
  }

  if (sessions.length === 0) {
    return true
  }

  return !focusedOwnerWaitOver && !focusedChatRow(sessions, chat) && !ownerHasListed(sessions, chat)
}

/**
 * Attempt the one-time cold-start navigation restore when landing on `/`.
 * Returns `true` when the restore latch should close (restored, skipped, or
 * declined), or `false` to keep waiting for async config / session / plugin data.
 */
function runColdStartRestore(ctx: ColdStartRestoreContext): boolean {
  const { activeProfile, creatingSessionRef, diskPluginsScanPending, locationPathname, resumeLastSession, sessions } =
    ctx

  // Only cold-start navigation at the default route is replaceable; a deep
  // link, an in-flight session create from `/` (the user already submitted
  // before boot finished), or a hidden-then-shown window keeps its explicit
  // destination. Hijacking `/` mid-create aborts the submit and leaves the
  // restored session stranded while creatingSessionRef suppresses resume.
  if (creatingSessionRef?.current || locationPathname !== NEW_CHAT_ROUTE || browserDraftOwnerFromHash()) {
    return true
  }

  // display.resume_last_session (#60812): hold the latch until the config record answers.
  if (resumeLastSession === undefined) {
    return false
  }

  if (!resumeLastSession) {
    return true
  }

  const focused = getLastFocusedChat()
  const route = getRememberedRoute(activeProfile)
  const routeSession = route ? routeSessionId(route) : null
  const last = getRememberedSessionId(activeProfile)
  const restorableNonSessionRoute =
    !!route && route !== NEW_CHAT_ROUTE && !routeSession && !isOverlayView(appViewForPath(route))

  // Boot adoption can publish renderer.ready before sessions or disk plugins finish loading.
  if (
    (sessions.length === 0 && !restorableNonSessionRoute && (routeSession || last)) ||
    (routeSession && diskPluginsScanPending) ||
    focusedChatPending(ctx, focused)
  ) {
    return false
  }

  if (tryRestoreFocusedChat(ctx, focused) || tryRestoreRememberedRoute(ctx, route, routeSession)) {
    return true
  }

  if (last) {
    restoreRememberedSession(ctx, last)
  }

  return true
}

type NotificationFocusAction =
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

function resolveNotificationFocusAction(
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

export function useDesktopIntegrations({
  activeProfile,
  creatingSessionRef,
  locationPathname,
  navigate,
  profileReady,
  refreshSessions,
  resumeLastSession,
  resumeExhaustedSessionId,
  routedSessionId,
  runtimeIdByStoredSessionId,
  sessions
}: DesktopIntegrationsParams): void {
  // Update polling — populates $desktopVersion/$updateStatus, which feed the
  // statusbar version pill and the update toasts. Also honors the main
  // process's "open updates" menu request.
  useEffect(() => {
    startUpdatePoller()
    // Background MCP health: HTTP/SSE servers only (never spawns stdio),
    // notifies on transitions into needs-auth/error with a Sign in action.
    startMcpHealthChecker()
    // The native "Check for Updates…" menu item lives in the app menu next to
    // "About Hermes" — it is the OS-standard affordance for updating THIS app,
    // so it always opens the client overlay. Inheriting the connection-mode
    // default pointed a Mac at its remote Linux backend and left the app itself
    // silently stale (#70266).
    const unsubscribe = window.hermesDesktop?.onOpenUpdatesRequested?.(() => openUpdatesWindow('client'))

    return () => {
      unsubscribe?.()
      stopUpdatePoller()
      stopMcpHealthChecker()
    }
  }, [])

  // The renderer OWNS ⌘W: on macOS the native menu accelerator would else
  // close the window, so claim it unconditionally — the menu then routes ⌘W
  // to us (close-preview-requested IPC) and we decide tab-vs-window.
  useEffect(() => {
    window.hermesDesktop?.setPreviewShortcutActive?.(true)
  }, [])

  const restoredRef = useRef(false)
  const leftNewChatRef = useRef(false)
  const [focusedOwnerWaitOver, setFocusedOwnerWaitOver] = useState(false)

  useEffect(() => {
    if (!profileReady) {
      return
    }

    const timer = setTimeout(() => setFocusedOwnerWaitOver(true), FOCUSED_OWNER_WAIT_MS)

    return () => clearTimeout(timer)
  }, [profileReady])
  const diskPluginsScanPending = useStore($diskPluginsScanPending)

  // Wait until boot has adopted the primary profile, then restore that profile's
  // navigation exactly once. The same effect owns subsequent writes so the
  // initial `/` cannot overwrite remembered history before it is read.
  // This ref is a one-time lifecycle latch, not a mirror of reactive atom state.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (locationPathname !== NEW_CHAT_ROUTE) {
      leftNewChatRef.current = true
    }

    // A peer instance window (Ctrl+Shift+N / New Window) boots on the fresh
    // draft route by design: it must not replay the primary window's
    // remembered-route/remembered-session restore, which lands it back on the
    // very session Window 1 has open (#74948). Connections' source
    // restoration already skips peers for the same reason.
    if (!profileReady || isHudWindow() || isBrowserWindow() || isPeerInstanceWindow()) {
      return
    }

    if (!restoredRef.current) {
      const settled = runColdStartRestore({
        activeProfile,
        creatingSessionRef,
        focusedOwnerWaitOver,
        diskPluginsScanPending,
        leftNewChatRef,
        locationPathname,
        navigate,
        resumeLastSession,
        sessions
      })

      if (!settled) {
        return
      }

      restoredRef.current = true

      if (locationPathname === NEW_CHAT_ROUTE) {
        return
      }
    }

    rememberNavigation({ activeProfile, locationPathname, resumeExhaustedSessionId, routedSessionId, sessions })
  }, [
    activeProfile,
    creatingSessionRef,
    diskPluginsScanPending,
    focusedOwnerWaitOver,
    locationPathname,
    navigate,
    profileReady,
    resumeExhaustedSessionId,
    resumeLastSession,
    routedSessionId,
    sessions
  ])

  useEffect(() => {
    if (!profileReady || !resumeExhaustedSessionId) {
      return
    }

    if (getRememberedSessionId(activeProfile) === resumeExhaustedSessionId) {
      setRememberedSessionId(null, activeProfile)
    }

    if (routeSessionId(getRememberedRoute(activeProfile) ?? '') === resumeExhaustedSessionId) {
      setRememberedRoute(null, activeProfile)
    }

    if (getLastFocusedChat()?.id === resumeExhaustedSessionId) {
      setLastFocusedChat(null, undefined)
    }
  }, [activeProfile, profileReady, resumeExhaustedSessionId])

  // Native-notification click -> jump to the session WHERE IT ALREADY IS (open
  // tile / main), else beside what's loaded rather than over it — the click
  // came from outside the app and shouldn't cost the user the chat they left
  // on screen. Runtime id is translated to the stored id the chat route is
  // keyed by; action buttons resolve in place.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onFocusSession?.((sessionId, focusOwner) => {
      if (sessionId) {
        // Reloads and runtime recovery can leave only the shared mirror bound.
        const viaLocalMap = storedSessionIdForNotification(sessionId, runtimeIdByStoredSessionId.current)
        const storedId = viaLocalMap !== sessionId ? viaLocalMap : (storedSessionIdForRuntimeId(sessionId) ?? sessionId)

        // A notification reveals a tab; it must not reclassify a Bot chat.
        const action = resolveNotificationFocusAction(storedId, focusOwner, activeProfile)

        if (action.kind === 'popout') {
          void openSessionInNewWindow(storedId, { ownerRoute: action.ownerRoute })

          return
        }

        if (action.queueMainResumeOwner) {
          requestSessionResume(storedId, action.queueMainResumeOwner)
        }

        if (isOverlayView(appViewForPath(locationPathname))) {
          navigate(sessionRoute($selectedStoredSessionId.get() ?? ''), { replace: true })
        }

        openSession(storedId, navigate, 'stack', action.scope)
      }
    })

    return () => unsubscribe?.()
  }, [activeProfile, locationPathname, navigate, runtimeIdByStoredSessionId])

  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onNotificationAction?.(({ actionId, sessionId }) => {
      void respondToApprovalAction(sessionId ?? null, actionId)
    })

    return () => unsubscribe?.()
  }, [])

  // Plugin OS notification body/action → optional callback + navigate. Activation
  // is user-driven (click), so this is offer-not-hijack. Paths share the
  // hermes://index-network/intent/1 vocabulary with deep links.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onNotificationActivate?.(payload => {
      if (!payload) {
        return
      }

      if (payload.actionId) {
        invokePluginNotifyAction(payload.notifyId, payload.actionId)
      } else {
        invokePluginNotifyActivate(payload.notifyId)
      }

      if (payload.activate) {
        // Defense-in-depth: re-resolve at the IPC boundary rather than trusting
        // the pre-IPC validation — any future hermesDesktop.notify caller gets
        // funneled through the same resolver.
        const path = resolveHermesOpenPath(payload.activate)

        if (path) {
          navigate(path)
        }
      }

      clearPluginNotifyHandlers(payload.notifyId)
    })

    return () => unsubscribe?.()
  }, [navigate])

  // hermes:// deep links:
  //  - mcp/install?… → pending MCP install (explicit confirm, never auto-install)
  //  - plugin/install?catalog=<name> → curated-catalog lookup, then the same
  //    reviewed/pinned install modal an in-app catalog pick opens; unknown
  //    names toast an error and never fall back to a git-path install.
  //  - plugin/install?… (and legacy plugin-agent/plugin-desktop) → plugin install
  //    modal awaiting explicit confirmation. Never auto-installs.
  //  - skill/install?identifier=… → confirmation, then the existing hub pipeline
  //  - blueprint/<name>?… → reviewable /blueprint command in the composer
  //  - <plugin>/<path>?… → in-app navigate (e.g. index-network/intent/1)
  //  - open/<path>?… → in-app navigate (generic)
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onDeepLink?.(payload => {
      if (!payload?.kind) {
        return
      }

      if (payload.kind === 'mcp' && payload.name === 'install') {
        requestMcpInstallFromDeepLink(payload.params || {})

        return
      }

      const action = resolveDeepLinkAction(payload)

      // The user finished a sign-in in their browser and the portal sent them back. Show the card
      // and wake its watcher; the link's status is not allowed to move any row.
      if (action.type === 'connection-done') {
        void resumeAccountConnect(action.op, navigate).then(handled => {
          if (handled) {
            return
          }

          return openConnectionDoneLink(action.op, navigate, runtimeId => {
            const viaLocalMap = storedSessionIdForNotification(runtimeId, runtimeIdByStoredSessionId.current)

            return viaLocalMap !== runtimeId ? viaLocalMap : (storedSessionIdForRuntimeId(runtimeId) ?? runtimeId)
          })
        })

        return
      }

      if (action.type === 'composer-blueprint') {
        const slots = Object.entries(action.params || {})
          .map(([k, v]) => {
            const sval = /\s/.test(v) ? `"${v.replace(/"/g, '\\"')}"` : v

            return `${k}=${sval}`
          })
          .join(' ')

        const command = `/blueprint ${action.name}${slots ? ' ' + slots : ''}`
        requestComposerInsert(command, { mode: 'block', target: 'main' })
        requestComposerFocus('main')

        return
      }

      if (action.type === 'plugin-catalog-install') {
        void requestPluginCatalogInstallFromDeepLink(action.name)

        return
      }

      if (action.type === 'plugin-install') {
        openPluginInstallRequest({
          repo: action.repo,
          enable: action.enable,
          force: action.force,
          legacyHint: action.legacyHint
        })

        return
      }

      if (action.type === 'skill-install') {
        void requestSkillInstallFromDeepLink(action.identifier)

        return
      }

      if (payload.kind === 'skill') {
        return
      }

      // Not a core action — treat as a plugin-scoped or open/ navigation deep
      // link (hermes://index-network/intent/1, hermes://open/…). The resolver
      // rejects reserved kinds and unsafe paths.
      const path = pathFromHermesDeepLink(payload.kind, payload.name || '', payload.params || {})

      if (path) {
        navigate(path)
      }
    })

    void window.hermesDesktop?.signalDeepLinkReady?.()

    return () => unsubscribe?.()
  }, [navigate, runtimeIdByStoredSessionId])

  // ⌘W via the macOS menu accelerator → close the focused tab; if nothing is
  // closeable, fall back to closing the window (so ⌘W still works as the
  // OS-standard window close, esp. secondary windows). The Win/Linux keyboard
  // path is the `view.closeTab` keybind (use-keybinds), sharing closeActiveTab.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onClosePreviewRequested?.(() => {
      // A focused user terminal owns the chord as the shell's word erase: main
      // claimed the keystroke (before-input-event), so re-deliver the ^W byte
      // to the PTY instead of closing the pane and killing the shell (#65457).
      // Read-only agent mirrors and everything else keep the close meaning.
      if (wordEraseFocusedTerminal()) {
        return
      }

      void closeActiveTab((id, owner) => promoteSessionToMain(id, navigate, owner))
    })

    return () => unsubscribe?.()
  }, [navigate])

  // Native browser gestures (⌘R, a mouse's back/forward buttons, a trackpad
  // swipe) that landed on the app's own chrome rather than inside a page — main
  // answers those against the focused guest and never asks. Only ⌘R has an
  // app-level meaning to fall back to; an unfocused swipe is a no-op.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onPreviewNav?.(command => {
      if (commandFocusedTerminal(command)) {
        return
      }

      if (!commandFocusedPreview(command) && command === 'reload') {
        window.location.reload()
      }
    })

    return () => unsubscribe?.()
  }, [])

  // File > Open Folder… — same open-folder-as-project upsert as the ⌘O keybind.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onOpenFolderRequested?.(() => {
      recordAction('workspace.openFolder', 'menu')
      void openFolderAsProject()
    })

    return () => unsubscribe?.()
  }, [])

  // Another window mutated the shared session list -> re-pull the sidebar.
  useEffect(() => {
    if (isSecondaryWindow() || isBrowserWindow()) {
      return
    }

    return onSessionsChanged(() => void refreshSessions())
  }, [refreshSessions])

  useSecondaryGatewaySessionRefresh(refreshSessions)
}
