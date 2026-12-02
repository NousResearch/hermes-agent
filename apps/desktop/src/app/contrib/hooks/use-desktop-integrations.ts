import { useEffect } from 'react'

import { resumeAccountConnect } from '@/app/capabilities/connectors/data/deep-link'
import { closeActiveTab } from '@/app/chat/close-tab'
import { commandFocusedPreview } from '@/app/chat/right-rail/preview-nav'
import { runUserChord } from '@/app/chat/right-rail/preview-page-commands'
import {
  mainChatOccupied,
  openSession,
  type OpenSessionNavigate,
  type OpenSessionWorkspaceScope,
  promoteSessionToMain
} from '@/app/open-session'
import { commandFocusedTerminal, wordEraseFocusedTerminal } from '@/app/right-sidebar/terminal/terminal-context-menu'
import { openConnectionDoneLink } from '@/components/assistant-ui/connector-tool'
import { sessionWindowKey } from '@/lib/browser-window'
import { type DeepLinkAction, resolveDeepLinkAction } from '@/lib/deeplink-routes'
import { pathFromHermesDeepLink, resolveHermesOpenPath } from '@/lib/hermes-open-target'
import { storedSessionIdForNotification } from '@/lib/session-ids'
import { recordAction } from '@/store/desktop-metrics'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  clearSecondaryConnectionsHydrating,
  markSecondaryConnectionsHydrating,
  onKeptRouteOpened,
  onSecondaryRouteOpened
} from '@/store/gateway-kept-routes'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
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
import { resolveActiveSourceOwnerRoute } from '@/store/profile'
import { openFolderAsProject } from '@/store/projects'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessions,
  lineageAliases,
  requestSessionResume
} from '@/store/session'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import {
  $botChatScopes,
  $sessionTiles,
  frontMainIfSelected,
  runtimeSessionOwner,
  type SessionTile,
  storedSessionIdForRuntimeId
} from '@/store/session-states'
import { onSessionsChanged } from '@/store/session-sync'
import { requestSkillInstallFromDeepLink } from '@/store/skill-deeplink-install'
import { openUpdatesWindow, startUpdatePoller, stopUpdatePoller } from '@/store/updates'
import { isBrowserWindow, isSecondaryWindow, openSessionInNewWindow } from '@/store/windows'

import { requestComposerFocus, requestComposerInsert } from '../../chat/composer/focus'
import { appViewForPath, isOverlayView, routeSessionId, sessionRoute } from '../../routes'
import { handleSettingsBack } from '../../settings/settings-back'

import { type RememberedSession, useRememberedNavigation } from './use-remembered-navigation'

// Trailing window that folds a burst of kept-route opens into one list refresh.
const KEPT_ROUTE_REFRESH_COALESCE_MS = 400

/**
 * hermes://chat/<stored id>?profile=<name> — an outside tracker's link to the agent's own
 * session for a task. Opened like a notification click (`stack`: never over the chat on
 * screen). The resume resolves the owner itself: when the profile is served by a registry
 * source that pair is captured as the route; on the plain local backend the cross-profile
 * ladder in resolveStoredSession finds the owning profile and swaps the gateway, so a
 * session opens on its own profile from any profile.
 */
function openSessionFromDeepLink(
  action: Extract<DeepLinkAction, { type: 'open-session' }>,
  locationPathname: string,
  navigate: OpenSessionNavigate
) {
  const ownerRoute = action.profile ? resolveActiveSourceOwnerRoute(action.profile) : null

  if (isOverlayView(appViewForPath(locationPathname))) {
    navigate(sessionRoute($selectedStoredSessionId.get() ?? ''), { replace: true })
  }

  requestSessionResume(action.sessionId, ownerRoute ?? undefined)
  openSession(action.sessionId, navigate, 'stack')
}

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

  useRememberedNavigation({
    activeProfile,
    creatingSessionRef,
    locationPathname,
    navigate,
    profileReady,
    resumeExhaustedSessionId,
    resumeLastSession,
    routedSessionId,
    sessions
  })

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
  //  - chat/<stored session id>?profile=<name> → open that saved chat (resume on its owner)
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

      if (action.type === 'open-session') {
        openSessionFromDeepLink(action, locationPathname, navigate)

        return
      }

      if (action.type === 'composer-blueprint') {
        const slots = Object.entries(action.params || {})
          .map(([k, v]) => {
            // shlex.split treats backslashes and both quote styles specially outside quotes.
            const sval = /[\s'"\\]/.test(v) ? `"${v.replace(/["\\]/g, '\\$&')}"` : v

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

      if (!path) {
        return
      }

      navigate(path)

      // A link to the chat main already holds changes no route, so the navigate above leaves a
      // tab parked in front of it (a Bot Chat, another chat) and the click looks dead. Front the
      // main pane the way openSession does for a roster click (#125899).
      const sessionId = routeSessionId(path)

      if (sessionId) {
        frontMainIfSelected(sessionId)
      }
    })

    void window.hermesDesktop?.signalDeepLinkReady?.()

    return () => unsubscribe?.()
  }, [locationPathname, navigate, runtimeIdByStoredSessionId])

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
  // answers those against the focused guest and never asks. Claim Settings Back here too,
  // before main walks the window's history for an otherwise unclaimed swipe.
  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.onPreviewNav?.(command => {
      if (command === 'hard-reload') {
        return runUserChord('mod+shift+r') || commandFocusedPreview(command)
      }

      if (commandFocusedTerminal(command)) {
        return true
      }

      const focusedPreview = commandFocusedPreview(command)

      if (!focusedPreview && command === 'reload') {
        window.location.reload()

        return true
      }

      return focusedPreview || (command === 'back' && handleSettingsBack(navigate))
    })

    return () => unsubscribe?.()
  }, [navigate])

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
