/**
 * Real-featureset wiring for the contrib (layout tree) root — the minimal
 * subset of DesktopController's hook chain that makes the REAL surfaces work:
 * gateway boot -> sessions list -> click-to-resume -> live transcript ->
 * composer send, plus the real terminal.
 *
 * The wired nodes (sidebar / chat routes / terminal) are exposed through
 * context; registered panes render `<WiredPane part="…"/>` to consume them.
 */

import { useStore } from '@nanostores/react'
import { useQueryClient } from '@tanstack/react-query'
import {
  type ComponentProps,
  type CSSProperties,
  lazy,
  type ReactNode,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router'

import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { StartupOverlay } from '@/components/boot-failure-overlay'
import { ExternalOpenFailedDialog } from '@/components/external-open-failed-dialog'
import { FindBar } from '@/components/find-bar'
import { GatewayConnectingOverlay } from '@/components/gateway-connecting-overlay'
import { NotificationStack } from '@/components/notifications'
import { $newSessionTabAction, registerPaneCloser } from '@/components/pane-shell/tree/store'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import { FloatingPet } from '@/components/pet/floating-pet'
import { RemoteDisplayBanner } from '@/components/remote-display-banner'
import { ShellModalHosts } from '@/components/shell-modal-hosts'
import { TipHost } from '@/components/tips'
import { UpdateHoldOverlay } from '@/components/update-hold-overlay'
import { emitGatewayEvent } from '@/contrib/events'
import { getLatestSessionMessages } from '@/hermes'
import { translateNow } from '@/i18n'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { isMessagingSource } from '@/lib/session-source'
import { clearAgentPluginRestartsForConnectionSwitch } from '@/store/agent-plugin-restart'
import { $billingSettingsRequest } from '@/store/billing-block'
import { $desktopBoot } from '@/store/boot'
import { $commandPaletteOpen } from '@/store/command-palette'
import { $activeConnectionId } from '@/store/connections'
import { $cronReviewRequest, setCronFocusJobId } from '@/store/cron'
import { $fileActionDialog } from '@/store/file-actions'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { $interfaceMode, $showsAdvancedChrome, shownInMode } from '@/store/interface-mode'
import { $pinnedSessionIds, pinSession, restoreWorktree, unpinSession } from '@/store/layout'
import { $mcpInstallRequest } from '@/store/mcp-deeplink-install'
import { $modelVisibilityOpen } from '@/store/model-visibility'
import { notifyError } from '@/store/notifications'
import { $petGenerateOpen } from '@/store/pet-generate'
import { $pluginInstallRequest } from '@/store/plugin-install-request'
import { $portalStatusBarOpen } from '@/store/portal-status-bar'
import { $previewTarget } from '@/store/preview'
import {
  $activeGatewayProfile,
  $profileScope,
  $sessionListProfileScope,
  type AgentProfileRoute,
  ALL_PROFILES,
  normalizeProfileKey
} from '@/store/profile'
import { $startWorkSessionRequest, followActiveSessionCwd } from '@/store/projects'
import { $backendRestartRequest, $routeRequest } from '@/store/recovery-requests'
import { $sendDiagnostics } from '@/store/send-diagnostics'
import {
  $activeSessionId,
  $connection,
  $currentCwd,
  $freshDraftReady,
  $gatewayState,
  $messages,
  $messagingSessions,
  $modelPickerOpen,
  $resumeExhaustedSessionId,
  $resumeFailedSessionId,
  $selectedStoredSessionId,
  $sessionPickerOpen,
  $sessionResumeRequest,
  $sessions,
  forgetSessionOwnerHintsForSession,
  ownerLookupSessionRows,
  requestSessionResume,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow,
  sessionPinId,
  setAwaitingResponse,
  setBusy,
  setMessages
} from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'
import { $sessionTiles, sessionOwnerOpenable } from '@/store/session-states'
import { $switcherOpen } from '@/store/session-switcher'
import { reportPendingUpdateRun } from '@/store/shared-metrics'
import { usePortalShell } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { $updateOverlayOpen } from '@/store/updates'
import { isAuxiliaryWindow, isBrowserWindow, isHudWindow } from '@/store/windows'
import { useSkinCommand } from '@/themes/use-skin-command'
import type { SessionInfo } from '@/types/hermes'

import { closeWorkspaceTab } from '../chat/close-tab'
import { requestComposerInsert } from '../chat/composer/focus'
import { useComposerActions } from '../chat/hooks/use-composer-actions'
import { openNewSessionTab as openNewSessionTabAction, openNewSessionTabFor } from '../chat/new-session-tab'
import { triggerAndRefreshCronJobs } from '../cron/cron-actions'
import { useHeldPromptRun } from '../discovery/held-prompt-run'
import { NewVersionNotice } from '../discovery/new-version-notice'
import { NotificationBell } from '../discovery/notification-tray'
import { useGatewayBoot } from '../gateway/hooks/use-gateway-boot'
import { useGatewayRequest } from '../gateway/hooks/use-gateway-request'
import { useHermesConfigRecord } from '../hooks/use-config-record'
import { useKeybinds } from '../hooks/use-keybinds'
import { useHudHandoff } from '../hud/handoff'
import type { ModelPickerOverlay } from '../model-picker-overlay'
import type { ModelVisibilityOverlay } from '../model-visibility-overlay'
import {
  mainChatOccupied,
  openSession,
  openSessionFromPicker,
  type OpenSessionNavigate,
  promoteSessionToMain
} from '../open-session'
import { AgentsFrameFallback, PageFrameFallback, SettingsFrameFallback } from '../overlays/page-frame-fallback'
import {
  AgentsView,
  CommandCenterView,
  CronView,
  preloadRailPagesInRedesign,
  ProfilesView,
  SettingsView,
  StarmapView,
  WebhooksView
} from '../page-views'
import { PortalFreeTierSignIn } from '../redesign/portal-free-tier-sign-in'
import { PortalStatusBar } from '../redesign/portal-status-bar'
import { RemoteFolderPicker } from '../right-sidebar/files/remote-picker'
import { resetProjectTreeState } from '../right-sidebar/files/use-project-tree'
import { closeAllTerminals } from '../right-sidebar/terminal/terminals'
import {
  CRON_ROUTE,
  routeSessionId,
  sessionRoute,
  SETTINGS_ROUTE,
  syncWorkspaceRoute
} from '../routes'
import { useBackgroundQueueDrain } from '../session/hooks/use-background-queue-drain'
import { useContextSuggestions } from '../session/hooks/use-context-suggestions'
import { useCwdActions } from '../session/hooks/use-cwd-actions'
import { useHermesConfig } from '../session/hooks/use-hermes-config'
import { useMessageStream } from '../session/hooks/use-message-stream'
import { useModelControls } from '../session/hooks/use-model-controls'
import { useOwnerQueueReconcile } from '../session/hooks/use-owner-queue-reconcile'
import { usePreviewRouting } from '../session/hooks/use-preview-routing'
import { usePromptActions } from '../session/hooks/use-prompt-actions'
import { retryManualRouteResume, useRouteResume } from '../session/hooks/use-route-resume'
import { useSessionActions } from '../session/hooks/use-session-actions'
import type { BranchTarget } from '../session/hooks/use-session-actions/options'
import { transcriptRestScope } from '../session/hooks/use-session-actions/provisional-transcript'
import { ambientResumeConnectionId } from '../session/hooks/use-session-actions/resume-owner'
import { useSessionListActions } from '../session/hooks/use-session-list-actions'
import { useSessionStateCache } from '../session/hooks/use-session-state-cache'
import { useTranscriptPeerSync } from '../session/hooks/use-transcript-peer-sync'
import { startWorkspaceSession } from '../session/workspace-session-target'
import { commandCenterRedirectTarget } from '../settings/command-center-redirect'
import { useTitlebarClusterCounts } from '../shell/band-tools'
import { useOverlayRouting } from '../shell/hooks/use-overlay-routing'
import { useWindowControlsOverlayWidth } from '../shell/hooks/use-window-controls-overlay-width'
import { useSessionHistoryReplay } from '../shell/session-history'
import {
  bandEndsAtWindow,
  TITLEBAR_CHROME_CHANGED_EVENT,
  titlebarControlsPosition,
  titlebarControlsYNudge,
  titlebarToolsRightCss,
  titlebarToolsWidthCss,
  TOUCH_TITLEBAR_HEIGHT
} from '../shell/titlebar'
import { TitlebarControls, TitlebarSessionTab } from '../shell/titlebar-controls'
import { useTouchTitlebar } from '../shell/use-touch-titlebar'
import { WindowControls } from '../shell/window-controls'
import { StableNavigateContext, useStableNavigateSource } from '../stable-navigate'

import { archiveSessionActions } from './archive-session-actions'
import { ContribWiringContext } from './context'
import {
  hydrateStoredSessionTranscript,
  profileScopeForTranscriptSession,
  reconcileActiveTranscript,
  resolveActiveTranscriptSession,
  useBackgroundSync
} from './hooks/use-background-sync'
import { useDesktopIntegrations } from './hooks/use-desktop-integrations'
import { useDesktopMetrics } from './hooks/use-desktop-metrics'
import { useFirstRunOnboarding } from './hooks/use-first-run-onboarding'
import { useNewProjectSessionRequest } from './hooks/use-new-project-session-request'
import { usePetBridge } from './hooks/use-pet-bridge'
import { PreviewSigninsBoot } from './hooks/use-preview-signins-boot'
import { useQuickEntryBridge } from './hooks/use-quick-entry-bridge'
import { useSessionTileDelegate } from './hooks/use-session-tile-delegate'
import { MainWindowOverlays } from './main-window-overlays'
import { useTitlebarToolContributions } from './panes'
import { type AmbientGatewayRequest, createSessionRpcDispatcher } from './session-rpc-dispatcher'
import { SimplifiedNavigationSurface } from './simplified-navigation-surface'
import { ChatRoutesSurface, SidebarSurface, StatusbarSurface, TerminalSurface } from './surfaces'
import { TerminalHostSurface } from './terminal-host'
import type { WiringActions, WiringApi } from './types'
import { routeWakeEvent, useWakeWordAutoArm } from './wake-routing'
import {
  useCreditsNoticeDemo,
  useFreshSessionSync,
  useGatewayScopeRefresh,
  useOpenKeybindsListener,
  usePublishRestartPreviewServer
} from './wiring-effects'

// Surfaces (the four wired panes), the render context + WiredPane, and the
// WiringActions/WiringApi contracts all live in sibling modules — this file is
// the controller that assembles them.
export { WiredPane } from './context'

// Generic in-app route intents raised by toast recovery buttons (Open Keys,
// Open Gateways, Maintenance …) fired from stores with no router context.
function useRouteRequestNavigation(navigate: ReturnType<typeof useNavigate>): void {
  const routeRequest = useStore($routeRequest)
  const routeRequestSeenRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot request-seen sentinel, not an atom mirror
  useEffect(() => {
    if (!routeRequest || routeRequest.seq === routeRequestSeenRef.current) {
      return
    }

    routeRequestSeenRef.current = routeRequest.seq
    navigate(routeRequest.path)
  }, [navigate, routeRequest])
}

/** The redesign's status bar: its toggle always, and the statusbar's data only while it is open (the
 *  status poll goes with it). */
function PortalStatusBarSource(props: {
  actions: WiringActions
  agentsOpen: boolean
  chatOpen: boolean
  commandCenterOpen: boolean
}) {
  const advanced = useStore($showsAdvancedChrome)
  const open = useStore($portalStatusBarOpen)

  return <PortalStatusBar>{advanced && open && <StatusbarSurface {...props} chatStatus />}</PortalStatusBar>
}

function useStatusbarSurfaces(
  actions: WiringActions,
  agentsOpen: boolean,
  chatOpen: boolean,
  commandCenterOpen: boolean
) {
  return useMemo(
    () => ({
      statusbarNode: (
        <StatusbarSurface
          actions={actions}
          agentsOpen={agentsOpen}
          chatOpen={chatOpen}
          commandCenterOpen={commandCenterOpen}
        />
      ),
      systemStatusNode: (
        <StatusbarSurface
          actions={actions}
          agentsOpen={agentsOpen}
          chatOpen={chatOpen}
          commandCenterOpen={commandCenterOpen}
          variant="system"
        />
      ),
      globalNavNode: (
        <SimplifiedNavigationSurface
          footer={
            <>
              <NotificationBell />
              <NewVersionNotice />
              <PortalFreeTierSignIn />
              <PortalStatusBarSource
                actions={actions}
                agentsOpen={agentsOpen}
                chatOpen={chatOpen}
                commandCenterOpen={commandCenterOpen}
              />
            </>
          }
          onNavigate={item => actions.onNavigate(item)}
        />
      )
    }),
    [actions, agentsOpen, chatOpen, commandCenterOpen]
  )
}
// Recovery actions raised by toast buttons (Restart Hermes, Open Billing, cron
// review) fire from stores with no router context. Each counter is
// consumed here: the ref skips the initial mount value, and only a fresh
// request navigates or recycles the backend.
function useRecoveryRequestToasts(): void {
  const navigate = useNavigate()
  const billingSettingsRequest = useStore($billingSettingsRequest)
  const backendRestartRequest = useStore($backendRestartRequest)
  const cronReviewRequest = useStore($cronReviewRequest)
  const billingSettingsSeenRef = useRef(0)
  const backendRestartSeenRef = useRef(0)
  const cronReviewSeenRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot request-seen sentinel, not an atom mirror
  useEffect(() => {
    if (backendRestartRequest === backendRestartSeenRef.current) {
      return
    }

    backendRestartSeenRef.current = backendRestartRequest

    if (backendRestartRequest > 0) {
      if ($connection.get()?.mode === 'remote') {
        void reconnectGateway().catch(err => notifyError(err, translateNow('notifications.errors.restartHermesFailed')))

        return
      }

      void window.hermesDesktop
        ?.recycleBackend?.(normalizeProfileKey($activeGatewayProfile.get()))
        .catch(err => notifyError(err, translateNow('notifications.errors.restartHermesFailed')))
    }
  }, [backendRestartRequest])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot request-seen sentinel, not an atom mirror
  useEffect(() => {
    if (billingSettingsRequest === billingSettingsSeenRef.current) {
      return
    }

    billingSettingsSeenRef.current = billingSettingsRequest

    if (billingSettingsRequest > 0) {
      navigate(`${SETTINGS_ROUTE}?tab=billing`)
    }
  }, [billingSettingsRequest, navigate])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot request-seen sentinel, not an atom mirror
  useEffect(() => {
    if (cronReviewRequest === cronReviewSeenRef.current) {
      return
    }

    cronReviewSeenRef.current = cronReviewRequest

    if (cronReviewRequest > 0) {
      navigate(CRON_ROUTE)
    }
  }, [cronReviewRequest, navigate])
}

// Where the fixed titlebar clusters sit (the same vars AppShell sets). Browser
// touch chrome pins them flush in its 44px band, at touch-target size.
function useTitlebarControlsVars(controlsPos: { left: number; top: number }): CSSProperties {
  const touchTitlebar = useTouchTitlebar()

  return {
    '--titlebar-controls-left': `${controlsPos.left}px`,
    '--titlebar-controls-top': `${touchTitlebar ? 0 : controlsPos.top}px`,
    ...(touchTitlebar
      ? {
          '--titlebar-control-size': `${TOUCH_TITLEBAR_HEIGHT}px`,
          '--titlebar-control-height': `${TOUCH_TITLEBAR_HEIGHT}px`
        }
      : {})
  } as CSSProperties
}

/** Classic keeps the Command Center overlay; the redesign redirects its deep links into Settings. */
function CommandCenterOverlay({
  portal,
  search,
  ...props
}: ComponentProps<typeof CommandCenterView> & { portal: boolean; search: string }) {
  if (portal) {
    return <Navigate replace to={commandCenterRedirectTarget(search)} />
  }

  return (
    <Suspense fallback={<PageFrameFallback frame="page" onClose={props.onClose} />}>
      <CommandCenterView {...props} />
    </Suspense>
  )
}

// One owner-aware door for "open a stored session from a list row" — the
// sessions sidebar, the Cron page's run history and the command center all
// funnel here. The clicked ROW is the identity, not its bare id: two
// profiles can hold twins with the same stored id (#92454), and an id-only
// resume resolves against whichever cached row is found first — the user
// clicks a row previewing profile A (or a cron run served by an SSH backend)
// and the resume dials the ambient backend instead, so the transcript never
// loads (#82527). Pin the row's own (connection, profile) as the resume owner
// before navigating; untagged rows (single-profile installs and the legacy
// primary-SSH path) keep the ambient/id-only path. Clear any stale explicit
// hint first: older builds incorrectly persisted those rows as `local`,
// which made a remote session click switch to the Mac backend and fail with
// "session not found".
function openStoredSessionFromWiring(
  sessionId: string,
  session: SessionInfo | undefined,
  navigate: OpenSessionNavigate,
  runtimeIdByStoredSessionId: Map<string, string>,
  intent: 'in-place' | 'sidebar' = 'in-place'
): void {
  // An omitted row still has durable metadata in the unified list; resolve it
  // before deciding the owner and whether a speculative read is safe.
  const listedRow = session ?? ownerLookupSessionRows().find(row => sessionMatchesStoredId(row, sessionId))
  const ownerRoute = sessionOwnerRouteFromRow(listedRow)
  const hasExplicitOwner = Boolean(ownerRoute)
  const alreadyWarm = runtimeIdByStoredSessionId.has(sessionId)
  const alreadyOpen = $sessionTiles.get().some(tile => tile.storedSessionId === sessionId)

  // Dispatch the newest-page read at click time, before React commits the
  // route transition (HADESK-427), but only for a row whose owner is proven
  // and whose transcript is not already in hand. A speculative untagged read
  // could poison another backend's tail.
  if (sessionId && hasExplicitOwner && !alreadyWarm && !alreadyOpen && sessionOwnerOpenable(sessionId, ownerRoute)) {
    void Promise.resolve()
      .then(() =>
        getLatestSessionMessages(
          sessionId,
          transcriptRestScope(ownerRoute, listedRow, ambientResumeConnectionId()),
          { handoff: 'seed' }
        )
      )
      .catch(() => undefined)
  }

  if (ownerRoute) {
    requestSessionResume(sessionId, ownerRoute)
  } else {
    forgetSessionOwnerHintsForSession(sessionId)
    requestSessionResume(sessionId)
  }

  openSession(
    sessionId,
    navigate,
    intent,
    ownerRoute ? { ownerRoute, workspaceMode: 'sessions' } : { workspaceMode: 'sessions' }
  )
}

export function ContribWiring({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const location = useLocation()
  const navigate = useStableNavigateSource()
  const portal = usePortalShell()
  const busyRef = useRef(false)
  const creatingSessionRef = useRef(false)
  const activeTranscriptSignatureRef = useRef(new Map<string, string>())
  const activeTranscriptRequestSequenceRef = useRef(0)
  // Stable identity for WiringActions; mutated in place each render so memoized surfaces never re-render on churn.
  const actionsRef = useRef<WiringActions | null>(null)
  const gatewayState = useStore($gatewayState)
  const activeSessionId = useStore($activeSessionId)
  const currentCwd = useStore($currentCwd)
  useRouteRequestNavigation(navigate)
  useRecoveryRequestToasts()
  useEffect(() => preloadRailPagesInRedesign(), [])
  const freshDraftReady = useStore($freshDraftReady)
  const resumeFailedSessionId = useStore($resumeFailedSessionId)
  const resumeExhaustedSessionId = useStore($resumeExhaustedSessionId)
  const sessionResumeRequest = useStore($sessionResumeRequest)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const messagingSessions = useStore($messagingSessions)
  const sessions = useStore($sessions)
  const activeConnectionId = useStore($activeConnectionId)
  const activeGatewayProfile = useStore($activeGatewayProfile)
  const profileScope = useStore($profileScope)
  const sessionListProfileScope = useStore($sessionListProfileScope)
  const boot = useStore($desktopBoot)

  const routedSessionId = routeSessionId(location.pathname)
  const routedSessionIdRef = useRef(routedSessionId)

  routedSessionIdRef.current = routedSessionId
  const routeToken = `${location.pathname}:${location.search}:${location.hash}`
  const routeTokenRef = useRef(routeToken)
  routeTokenRef.current = routeToken
  const getRouteToken = useCallback(() => routeTokenRef.current, [])

  const getRoutedStoredSessionId = useCallback(() => routedSessionIdRef.current, [])

  const clearRoutedSessionIntent = useCallback(() => {
    routedSessionIdRef.current = null
  }, [])

  // Point the workspace at the route: the pane contribution re-registers
  // headerVeto from $workspaceIsPage (so the main zone's tab bar stands down
  // on pages), and a page route fronts the pane so it can't stay stuck behind
  // a focused session tile.
  useEffect(() => {
    syncWorkspaceRoute(location.pathname)
  }, [location.pathname])
  useSessionHistoryReplay(navigate)

  const {
    agentsOpen,
    chatOpen,
    closeOverlayToPreviousRoute,
    commandCenterInitialSection,
    commandCenterOpen,
    cronOpen,
    currentView,
    openAgents,
    openCommandCenterSection,
    openStarmap,
    profilesOpen,
    resetOverlayReturnRoute,
    settingsOpen,
    starmapOpen,
    toggleCommandCenter,
    webhooksOpen
  } = useOverlayRouting()

  const {
    activeSessionIdRef,
    ensureSessionState,
    getRuntimeIdForStoredSession,
    holdSessionTranscriptView,
    resetViewSync,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    syncSessionStateToView,
    updateSessionState
  } = useSessionStateCache({
    activeSessionId,
    busyRef,
    selectedStoredSessionId,
    setAwaitingResponse,
    setBusy,
    setMessages
  })

  const { connectionRef, gateway, gatewayRef, requestGateway: ambientRequestGateway } = useGatewayRequest()

  // When chrome stays on the launch backend (Bot Mode / all-profiles
  // navigation), session-owned RPCs still have to hit the session's backend.
  // The routing itself lives in createSessionRpcDispatcher (routed by the
  // session the RPC targets, owner ladder in resolveSessionRpcOwner) so the
  // exact production dispatcher is what the integration tests drive.
  const dispatchSessionRpc = useMemo(
    () =>
      createSessionRpcDispatcher({
        ambientRequest: ambientRequestGateway,
        runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef,
        sessionStateByRuntimeIdRef
      }),
    [ambientRequestGateway, runtimeIdByStoredSessionIdRef, selectedStoredSessionIdRef, sessionStateByRuntimeIdRef]
  )

  const requestGateway = useCallback<AmbientGatewayRequest>(
    (method, params, timeoutMs, signal) => {
      return dispatchSessionRpc(method, params, timeoutMs, signal)
    },
    [dispatchSessionRpc]
  )

  const { loadMoreMessagingForPlatform, loadMoreSessions, refreshCronJobs, refreshMessagingSessions, refreshSessions } =
    useSessionListActions({ profileScope: sessionListProfileScope })

  const { changeSessionCwd, refreshProjectBranch } = useCwdActions({
    activeSessionIdRef,
    onSessionRuntimeInfo: useCallback(
      (sessionId: string, { branch, cwd }: { branch?: string; cwd?: string }) =>
        updateSessionState(sessionId, state => ({ ...state, branch: branch ?? state.branch, cwd: cwd ?? state.cwd })),
      [updateSessionState]
    ),
    requestGateway
  })

  const { refreshHermesConfig, sttEnabled } = useHermesConfig({ activeSessionIdRef })

  const { applySavedMainModel, followDefaultModel, refreshCurrentModel, selectModel } = useModelControls({
    cacheOwnerConnectionId: activeConnectionId || undefined,
    cacheProfile: activeGatewayProfile,
    queryClient,
    requestGateway
  })

  const openProviderSettings = useCallback(() => navigate(`${SETTINGS_ROUTE}?tab=providers`), [navigate])

  useOpenKeybindsListener(navigate)
  useCreditsNoticeDemo()

  // Post-turn rehydrate from stored history (same behavior as DesktopController,
  // including finished-todos restoration).
  const hydrateFromStoredSession = useCallback(
    async (
      attempts = 1,
      storedSessionId = selectedStoredSessionIdRef.current,
      runtimeSessionId = activeSessionIdRef.current
    ) => {
      if (!storedSessionId || !runtimeSessionId) {
        return
      }

      const storedProfile = profileScopeForTranscriptSession(
        resolveActiveTranscriptSession(storedSessionId, runtimeSessionId)
      )

      await hydrateStoredSessionTranscript({
        attempts,
        storedSessionId,
        runtimeSessionId,
        storedProfile,
        updateSessionState
      })
    },
    [activeSessionIdRef, selectedStoredSessionIdRef, updateSessionState]
  )

  // Refresh any active transcript changed by another process. Signature-gated
  // so a no-change event does not churn the thread.
  const refreshActiveTranscript = useCallback(
    () =>
      reconcileActiveTranscript({
        activeSessionIdRef,
        busyRef,
        requestSequenceRef: activeTranscriptRequestSequenceRef,
        resolveSession: resolveActiveTranscriptSession,
        selectedStoredSessionIdRef,
        signatureRef: activeTranscriptSignatureRef,
        updateSessionState
      }),
    [activeSessionIdRef, busyRef, selectedStoredSessionIdRef, updateSessionState]
  )

  const { handleGatewayEvent, handleServerRequest } = useMessageStream({
    activeGatewayProfile,
    activeSessionIdRef,
    hydrateFromStoredSession,
    queryClient,
    refreshHermesConfig,
    refreshSessions,
    sessionStateByRuntimeIdRef,
    updateSessionState
  })

  // Agent-driven preview routing (agent opens a URL/file -> the preview rail
  // follows) + the preview server restart handler, layered over the base
  // gateway event stream exactly like DesktopController.
  const { handleDesktopGatewayEvent, restartPreviewServer } = usePreviewRouting({
    baseHandleGatewayEvent: handleGatewayEvent,
    currentCwd,
    requestGateway
  })

  // Composer @-mention context suggestions (files/dirs under the cwd).
  useContextSuggestions({
    activeSessionId,
    activeSessionIdRef,
    currentCwd,
    gatewayState,
    requestGateway
  })

  usePublishRestartPreviewServer(restartPreviewServer)

  const {
    archiveSession,
    branchCurrentSession,
    branchLoadedSession,
    branchStoredSession,
    createBackendSessionForSend,
    openNewSessionTile,
    removeSession,
    resumeSession,
    selectSidebarItem,
    startFreshSessionDraft,
    submitTextToNewSession,
    unarchiveSession
  } = useSessionActions({
    activeSessionId,
    activeSessionIdRef,
    busyRef,
    creatingSessionRef,
    ensureSessionState,
    getRouteToken,
    getRoutedStoredSessionId,
    holdSessionTranscriptView,
    navigate,
    onFreshDraftRouteIntent: clearRoutedSessionIntent,
    requestGateway,
    resetViewSync,
    routedSessionId,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId,
    selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    syncSessionStateToView,
    updateSessionState
  })

  useFreshSessionSync(startFreshSessionDraft, navigate, location.pathname, selectedStoredSessionId, activeSessionId)
  useGatewayScopeRefresh(activeConnectionId, activeGatewayProfile, refreshCurrentModel, refreshHermesConfig)

  // New session anchored to a workspace. Seeds cwd + branch from the clicked
  // workspace; an explicit worktree path also drills the sidebar into that
  // project so the new lane is visible.
  //
  // `openTab` is the sidebar "+" behavior: once a chat is loaded, stack a new
  // tab instead of replacing it (see mainChatOccupied). The composer's
  // "branch off into a new worktree" flow keeps the fresh-draft path — it
  // prefills the MAIN composer right after, so it has to own that surface.
  const startSessionInWorkspace = useCallback(
    (path: null | string, options?: { openTab?: boolean; owner?: AgentProfileRoute }) => {
      const owner = options?.owner
      setWorkspaceScope('sessions')

      if (options?.openTab && mainChatOccupied(activeSessionIdRef.current, $selectedStoredSessionId.get())) {
        void openNewSessionTile('center', {
          cwd: path,
          listed: false,
          ...(owner && { profile: owner.profile, route: owner })
        })

        return
      }

      startWorkspaceSession({
        activeSessionIdRef,
        followActiveSessionCwd,
        onExplicitWorkspace: restoreWorktree,
        owner,
        path,
        requestGateway,
        startFreshSessionDraft
      })
    },
    [activeSessionIdRef, openNewSessionTile, requestGateway, startFreshSessionDraft]
  )

  // Composer "branch off into a new worktree": open a fresh session anchored
  // to the just-created tree, then prefill the task that kicked it off.
  const startWorkSessionRequest = useStore($startWorkSessionRequest)
  const lastStartWorkTokenRef = useRef(startWorkSessionRequest?.token ?? 0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!startWorkSessionRequest || startWorkSessionRequest.token === lastStartWorkTokenRef.current) {
      return
    }

    lastStartWorkTokenRef.current = startWorkSessionRequest.token
    startSessionInWorkspace(startWorkSessionRequest.path, {
      openTab: startWorkSessionRequest.openTab,
      owner: startWorkSessionRequest.owner
    })

    if (startWorkSessionRequest.draft) {
      requestComposerInsert(startWorkSessionRequest.draft, { target: 'main' })
    }
  }, [startSessionInWorkspace, startWorkSessionRequest])

  // Opens a stored chat on screen: resume it, then route to it (resume alone selects it, the route
  // stays where it was). Throws when the chat did not become the selected one.
  const adoptSessionRoute = useCallback(
    async (storedSessionId: string) => {
      creatingSessionRef.current = true

      try {
        await resumeSession(storedSessionId, true)

        if ($selectedStoredSessionId.get() !== storedSessionId) {
          throw new Error('The onboarding chat could not be opened.')
        }

        navigate(sessionRoute(storedSessionId), { replace: true })
      } finally {
        window.setTimeout(() => {
          creatingSessionRef.current = false
        }, 0)
      }
    },
    [navigate, resumeSession]
  )

  useFirstRunOnboarding(requestGateway, adoptSessionRoute, gatewayState === 'open')
  useWakeWordAutoArm(gatewayState)

  useNewProjectSessionRequest(openNewSessionTile)

  const composer = useComposerActions({ activeSessionId, currentCwd, requestGateway })

  const branchInNewChat = useCallback(
    async (messageId?: string, target?: BranchTarget, historyRowId?: null | number) => {
      const branched = await branchCurrentSession(messageId, target, historyRowId)

      if (branched) {
        await refreshSessions().catch(() => undefined)
      }

      return branched
    },
    [branchCurrentSession, refreshSessions]
  )

  const handleSkinCommand = useSkinCommand()

  const {
    cancelRun,
    editMessage,
    executeSlashCommand,
    handleThreadMessagesChange,
    reloadFromMessage,
    restoreToMessage,
    steerPrompt,
    injectHiddenPrompt,
    submitText,
    transcribeVoiceAudio
  } = usePromptActions({
    activeSessionId,
    activeSessionIdRef,
    branchCurrentSession: target => branchInNewChat(undefined, target),
    busyRef,
    createBackendSessionForSend,
    getRoutedStoredSessionId,
    getRuntimeIdForStoredSession,
    getRouteToken,
    handleSkinCommand,
    openMemoryGraph: openStarmap,
    refreshSessions,
    requestGateway,
    resumeStoredSession: resumeSession,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionIdRef,
    startFreshSessionDraft,
    sttEnabled,
    updateSessionState
  })

  // Runs outside the selected ChatBar so queues belonging to background
  // sessions continue once those sessions are idle. The session dispatcher
  // routes each send to its owner; a disconnected foreground is not a global gate.
  // Queues of chats not on screen: drain the local ones, re-read the owner-held ones on each gateway open.
  useBackgroundQueueDrain({ enabled: true, runtimeIdByStoredSessionIdRef, selectedStoredSessionId, submitText })
  useOwnerQueueReconcile(requestGateway)

  // Session-tile delegate (resume/submit/interrupt/slash + the session verbs
  // the tile TAB menu needs, without touching the primary view).
  useSessionTileDelegate({
    archiveSession,
    branchLoadedSession,
    branchStoredSession,
    executeSlashCommand,
    removeSession,
    requestGateway,
    runtimeIdByStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    updateSessionState
  })

  // The popped-out pet overlay's bridge back into the app.
  usePetBridge({ requestGateway, resumeSession, submitText })

  // The Quick Entry window's captured text, and a message held until sign up (held-prompt-run.ts),
  // ride the SAME submit machinery the normal composer uses (current chat / picked session / new
  // session), hearing gateway truth from this window.
  useQuickEntryBridge({ submitText, submitTextToNewSession })
  useHeldPromptRun(submitTextToNewSession)

  // Leaving HUD mode hands this window the session back (see hud/handoff).
  useHudHandoff({ navigate, resumeSession })

  // Clear a failed turn's red error banner. Errors are renderer-local (never
  // persisted): a bare error placeholder is dropped entirely; a partial-output
  // failure keeps its content and sheds the error. Both the runtime cache AND
  // the live $messages view must be updated — preserveLocalAssistantErrors
  // re-grafts any still-errored view message on the next session.info flush.
  const dismissError = useCallback(
    (messageId: string) => {
      const runtimeSessionId = activeSessionIdRef.current

      if (!runtimeSessionId) {
        return
      }

      const clearErrorIn = (messages: ChatMessage[]): ChatMessage[] =>
        messages.flatMap(message => {
          if (message.id !== messageId || !message.error) {
            return [message]
          }

          if (!chatMessageText(message).trim() && !message.parts.some(part => part.type !== 'text')) {
            return []
          }

          return [{ ...message, error: undefined, pending: false }]
        })

      // View first: the cache update below triggers a re-sync that reads
      // $messages as the error-preservation baseline.
      setMessages(clearErrorIn($messages.get()))

      updateSessionState(runtimeSessionId, state => ({
        ...state,
        messages: clearErrorIn(state.messages)
      }))
    },
    [activeSessionIdRef, updateSessionState]
  )

  useRouteResume({
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    freshDraftReady,
    gatewayState,
    locationPathname: location.pathname,
    locationSearch: location.search,
    resumeSession,
    resumeFailedSessionId,
    resumeExhaustedSessionId,
    sessionResumeRequest,
    routedSessionId,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId,
    selectedStoredSessionIdRef,
    startFreshSessionDraft
  })

  // Plugins hear the stream FIRST (isolated fan-out in contrib/events), then
  // the app dispatches as before — a plugin listener can't affect app flow.
  const handleGatewayEventWithPlugins = useCallback(
    (event: Parameters<typeof handleDesktopGatewayEvent>[0]) => {
      emitGatewayEvent(event)

      if (routeWakeEvent(event)) {
        return
      }

      handleDesktopGatewayEvent(event)
    },
    [handleDesktopGatewayEvent]
  )

  useGatewayBoot({
    beforeConnectionSwitch: () => {
      startFreshSessionDraft({ preserveRoute: true, workspaceTarget: null })
      resetOverlayReturnRoute()
      resetProjectTreeState()
      closeAllTerminals()
      clearAgentPluginRestartsForConnectionSwitch()
    },
    handleGatewayEvent: handleGatewayEventWithPlugins,
    handleServerRequest,
    onConnectionReady: c => {
      connectionRef.current = c
    },
    onGatewayReady: g => {
      gatewayRef.current = g
    },
    refreshHermesConfig,
    refreshSessions
  })

  useEffect(() => {
    if (gatewayState !== 'open' || isAuxiliaryWindow()) {
      return
    }

    const report = () => void reportPendingUpdateRun(requestGateway)
    report()

    return window.hermesDesktop?.updates?.onPendingRun?.(report)
  }, [gatewayState, requestGateway])

  useDesktopMetrics({
    enabled: !isAuxiliaryWindow(),
    gatewayOpen: gatewayState === 'open',
    pathname: location.pathname,
    profile: activeGatewayProfile
  })

  const activeIsMessaging =
    !!selectedStoredSessionId &&
    isMessagingSource(messagingSessions.find(s => sessionMatchesStoredId(s, selectedStoredSessionId))?.source)

  useTranscriptPeerSync({
    activeSessionIdRef,
    busyRef,
    selectedStoredSessionIdRef,
    updateSessionState
  })

  // sessions.changed refreshes every open transcript; only messaging retains
  // the periodic safety-net it already had before this fix.
  // Keep app data live while the gateway is open (on-connect reseed + the
  // cron / messaging / transcript visibility polls + fresh-draft reseed).
  useBackgroundSync({
    activeConnectionId,
    activeGatewayProfile,
    activeIsMessaging,
    activeSessionId,
    activeStoredSessionId: selectedStoredSessionId,
    freshDraftReady,
    gatewayState,
    refreshActiveTranscript,
    refreshCronJobs,
    refreshCurrentModel,
    refreshHermesConfig,
    refreshMessagingSessions,
    refreshSessions,
    requestGateway,
    updateSessionState
  })

  // Electron-main / OS / cross-window integrations: update polling, ⌘W close,
  // deep links, native-notification nav, preview-shortcut enablement,
  // remembered-session restore, and cross-window session-list sync.
  const previewTarget = useStore($previewTarget)

  // display.resume_last_session gates the cold-start restore. `undefined` while
  // the record is still loading holds the restore latch open; a failed fetch
  // falls back to the historical behavior (resume).
  const configRecord = useHermesConfigRecord()
  const resumeLastSession = configRecord.isPending
    ? undefined
    : (configRecord.data?.display as { resume_last_session?: unknown } | undefined)?.resume_last_session !== false

  useDesktopIntegrations({
    activeProfile: normalizeProfileKey(activeGatewayProfile),
    chatOpen,
    creatingSessionRef,
    hasPreview: Boolean(previewTarget),
    locationPathname: location.pathname,
    navigate,
    profileReady: boot.phase === 'renderer.ready',
    refreshSessions,
    resumeLastSession,
    resumeExhaustedSessionId,
    routedSessionId,
    runtimeIdByStoredSessionId: runtimeIdByStoredSessionIdRef,
    sessions
  })

  // Pin/unpin the selected session (statusbar keybind + chat header) — pinned
  // on the durable lineage-root id so it survives auto-compression.
  const toggleSelectedPin = useCallback(() => {
    const sessionId = $selectedStoredSessionId.get()

    if (!sessionId) {
      return
    }

    const session = ownerLookupSessionRows().find(s => sessionMatchesStoredId(s, sessionId))
    const pinId = session ? sessionPinId(session) : sessionId

    if ($pinnedSessionIds.get().includes(pinId)) {
      unpinSession(pinId)
    } else {
      pinSession(pinId)
    }
  }, [])

  // The tab-strip "+" and ⌘T share one action (see `openNewSessionTab`).
  const openNewSessionTab = useCallback(() => openNewSessionTabAction(openNewSessionTile), [openNewSessionTile])

  // Single global listener for every rebindable hotkey plus the on-screen
  // keybind editor's capture mode (same as DesktopController).
  useKeybinds({
    ...archiveSessionActions(archiveSession, unarchiveSession),
    openNewSessionTab,
    requestGateway,
    startFreshSession: startFreshSessionDraft,
    toggleCommandCenter,
    toggleSelectedPin
  })

  // Register the tab-strip "+" action (the generic renderer stays
  // session-agnostic; null until wired hides the glyph).
  useEffect(() => {
    $newSessionTabAction.set(openNewSessionTab)

    return () => $newSessionTabAction.set(null)
  }, [openNewSessionTab])

  // The MAIN tab's Close. The workspace pane can't leave the tree, so its
  // closer empties it instead: the next stacked session shifts in, else main
  // drops to a fresh draft. Registering it here is also what gives the tab its
  // close GESTURE (⌘-click / middle-click) — the strip reads the closer, not
  // the `uncloseable` flag, so the pane stays undismissable either way.
  useEffect(() => {
    registerPaneCloser('workspace', () => void closeWorkspaceTab((id, owner) => promoteSessionToMain(id, navigate, owner)))

    return () => registerPaneCloser('workspace')
  }, [navigate])

  const openStoredSession = (sessionId: string, session?: SessionInfo) =>
    openStoredSessionFromWiring(sessionId, session, navigate, runtimeIdByStoredSessionIdRef.current)

  // The controller's entire callback surface, gathered into the stable
  // `actions` bag. `nextActions` is TS-checked against WiringActions each
  // render; its fields are copied into the ref object so `actions` keeps one
  // identity for the app's life (memoized surfaces don't re-render on churn)
  // while every handler still closes over the latest values.
  const nextActions: WiringActions = {
    onAddContextRef: composer.addContextRefAttachment,
    onAddUrl: url => composer.addContextRefAttachment(`@url:${formatRefValue(url)}`, url),
    // The row menu reuses this verb on archived rows, so it restores there
    // (#98813). The clicked row's flag is what the menu showed, so it decides;
    // the caches are only a fallback for callers that pass no row. The row
    // also carries the owner, so either verb reaches the machine that owns it.
    onArchiveSession: (sessionId, row) => {
      const isArchived = row
        ? row.archived === true
        : ownerLookupSessionRows().some(r => r.archived === true && sessionMatchesStoredId(r, sessionId)) ||
          $archivedSessions.get().some(r => sessionMatchesStoredId(r, sessionId))

      void (isArchived ? unarchiveSession(sessionId, row) : archiveSession(sessionId, row))
    },
    onAttachDroppedItems: composer.attachDroppedItems,
    onAttachImageBlob: composer.attachImageBlob,
    onAttachPastedText: composer.attachPastedText,
    onBranchInNewChat: (messageId, historyRowId) => void branchInNewChat(messageId, undefined, historyRowId),
    onBranchSession: (sessionId, profile, row) => void branchStoredSession(sessionId, profile, row),
    onCancel: cancelRun,
    onDeleteSelectedSession: () => {
      const id = $selectedStoredSessionId.get()

      if (id) {
        void removeSession(id)
      }
    },
    onDeleteSession: (sessionId, row) => void removeSession(sessionId, row),
    onDismissError: dismissError,
    onEdit: editMessage,
    onLoadMoreMessaging: loadMoreMessagingForPlatform,
    onLoadMoreSessions: loadMoreSessions,
    onRetrySessions: () => refreshSessions().catch(() => undefined),
    onManageCronJob: jobId => {
      setCronFocusJobId(jobId)
      navigate(CRON_ROUTE)
    },
    onNavigate: item => {
      if (item.action === 'new-session') {
        noteUserSessionOpen()
      }

      selectSidebarItem(item)
    },
    onNewSessionInWorkspace: (path, owner) => {
      noteUserSessionOpen()
      startSessionInWorkspace(path, { openTab: true, owner })
    },
    onNewSessionSplit: (dir, opts) => {
      noteUserSessionOpen()
      // A CENTER drop or occupied-main "+" stacks a fresh TAB: the tab-strip
      // "+" draft-tab contract (unlisted until its first turn persists,
      // single-flight while session.create is pending). An EDGE drop SPLITS a
      // visible pane — list it like every other split.
      if (dir === 'center') {
        openNewSessionTabFor(openNewSessionTile, opts)
      } else {
        void openNewSessionTile(dir, opts)
      }
    },
    onPasteClipboardImage: opts => composer.pasteClipboardImage(opts),
    onPickFiles: () => void composer.pickContextPaths('file'),
    onPickFilesOrPhotos: () => void composer.pickContextPaths('file', { attachImages: true }),
    onPickFolders: () => void composer.pickContextPaths('folder'),
    onPickImages: () => void composer.pickImages(),
    onReload: reloadFromMessage,
    onRemoveAttachment: id => void composer.removeAttachment(id),
    onRestoreToMessage: restoreToMessage,
    // Only a sidebar row targets the last chat split; Cron and Command Center still open in main.
    onResumeSession: (id, row) =>
      openStoredSessionFromWiring(id, row, navigate, runtimeIdByStoredSessionIdRef.current, 'sidebar'),
    onRetryResume: sessionId => retryManualRouteResume(resumeSession, sessionId),
    onSteer: steerPrompt,
    onStartVoiceChat: said => createBackendSessionForSend(said, { voiceChat: said }),
    onSteerHidden: injectHiddenPrompt,
    onSubmit: submitText,
    onThreadMessagesChange: handleThreadMessagesChange,
    onToggleSelectedPin: toggleSelectedPin,
    onTranscribeAudio: transcribeVoiceAudio,
    onTriggerCronJob: jobId =>
      triggerAndRefreshCronJobs(jobId, profileScope === ALL_PROFILES ? 'all' : profileScope)
        .then(() => undefined)
        .catch(() => undefined),
    followDefaultModel,
    changeSessionCwd,
    getGateway: () => gatewayRef.current,
    openAgents,
    openCommandCenterSection,
    requestGateway,
    selectModel,
    toggleCommandCenter
  }

  if (actionsRef.current) {
    Object.assign(actionsRef.current, nextActions)
  } else {
    actionsRef.current = nextActions
  }

  const actions = actionsRef.current

  // Each pane node is memoized on ONLY the reactive inputs it truly consumes;
  // everything else reaches its surface through `actions` (stable) or the
  // surface's own atom subscriptions. A wiring tick that doesn't touch a
  // node's keys leaves its element reference intact, so `WiredPane` (memoized)
  // bails on that pane subtree — panes render independently of one another.
  const sidebarNode = useMemo(
    () => <SidebarSurface actions={actions} currentView={currentView} />,
    [actions, currentView]
  )

  const terminalNode = useMemo(() => <TerminalSurface />, [])

  const { statusbarNode, systemStatusNode, globalNavNode } = useStatusbarSurfaces(actions, agentsOpen, chatOpen, commandCenterOpen)

  // The gateway instance + all chat reactivity are subscribed inside
  // ChatRoutesSurface / ChatView.
  const chatRoutesNode = useMemo(() => <ChatRoutesSurface actions={actions} />, [actions])

  const api = useMemo<WiringApi>(
    () => ({
      globalNav: globalNavNode,
      chatRoutes: chatRoutesNode,
      sidebar: sidebarNode,
      statusbar: statusbarNode,
      terminal: terminalNode,
      terminalHost: <TerminalHostSurface onAddSelectionToChat={composer.addTerminalSelectionAttachment} />
    }),
    [composer.addTerminalSelectionAttachment, globalNavNode, chatRoutesNode, sidebarNode, statusbarNode, terminalNode]
  )

  // The REAL titlebar tool clusters (sidebar/flip toggles, haptics, keybinds,
  // settings gear) — fixed chrome positioned via the same CSS vars AppShell
  // sets, computed here from the live connection. Page-registered tools
  // (preview's monitor/devtools cluster, …) arrive as registry contributions.
  const leftTitlebarTools = useTitlebarToolContributions('left')
  const rightTitlebarTools = useTitlebarToolContributions('right')
  const connection = useStore($connection)
  const controlsPos = titlebarControlsPosition(connection?.windowButtonPosition, Boolean(connection?.isFullscreen))
  const controlsVars = useTitlebarControlsVars(controlsPos)
  // Windows/WSLg reserve native min/max/close on the right (AppShell parity:
  // prefer the live WCO measurement, fall back to the static reservation).
  const measuredOverlayWidth = useWindowControlsOverlayWidth()
  const nativeOverlayWidth = measuredOverlayWidth ?? connection?.nativeOverlayWidth ?? 0

  const titlebarChrome = {
    darwinMajor: connection?.darwinMajor ?? 0,
    isFullscreen: Boolean(connection?.isFullscreen),
    windowButtonPosition: connection?.windowButtonPosition
  }

  const customWindowControls = connection?.customWindowControls ?? window.hermesDesktop?.windowControls?.custom ?? false
  // Windows/Linux/WSLg: the window has no native caption buttons, so the
  // renderer paints its own min/max/close (main decides via customWindowControls).
  const titlebarToolsRight = titlebarToolsRightCss(nativeOverlayWidth, titlebarChrome, customWindowControls)
  const interfaceMode = useStore($interfaceMode)
  const shownTool = shownInMode(interfaceMode)
  const paneToolCount = rightTitlebarTools.filter(tool => !tool.hidden && shownTool(tool)).length
  const leftExtraCount = leftTitlebarTools.filter(tool => !tool.hidden && shownTool(tool)).length
  const clusters = useTitlebarClusterCounts(leftExtraCount, interfaceMode)

  const systemToolsWidth = titlebarToolsWidthCss(clusters.right)

  const titlebarToolsWidth =
    paneToolCount > 0 ? `calc(${systemToolsWidth} + ${titlebarToolsWidthCss(paneToolCount)})` : systemToolsWidth

  const leftToolsWidth = titlebarToolsWidthCss(clusters.left)

  // Native caption reservations can translate chrome without resizing it.
  useEffect(() => {
    window.dispatchEvent(new CustomEvent(TITLEBAR_CHROME_CHANGED_EVENT))
  }, [controlsPos.left, controlsPos.top, titlebarToolsRight])

  return (
    <StableNavigateContext value={navigate}>
      <ContribWiringContext.Provider value={api}>
        <div
          className="contents"
          data-band-end={bandEndsAtWindow(nativeOverlayWidth) ? 'window' : undefined}
          style={
            {
              ...controlsVars,
              '--titlebar-controls-width': leftToolsWidth,
              '--titlebar-controls-y-nudge': titlebarControlsYNudge(titlebarChrome),
              '--titlebar-tools-right': titlebarToolsRight,
              '--titlebar-tools-width': titlebarToolsWidth,
              '--shell-preview-toolbar-gap': systemToolsWidth
            } as CSSProperties
          }
        >
          {/* HUD and the popped-out Browser have no titlebar to hang these off —
            the clusters are `fixed`, so without this they'd float over the
            surface as orphaned buttons. */}
          {!isHudWindow() && !isBrowserWindow() && (
            <TitlebarControls
              leftTools={leftTitlebarTools}
              onOpenSettings={() => navigate(SETTINGS_ROUTE)}
              tools={rightTitlebarTools}
            />
          )}
          {children}
          {!isHudWindow() && !isBrowserWindow() && <TitlebarSessionTab />}
          {!isHudWindow() && customWindowControls && (
            <WindowControls
              isFullscreen={Boolean(connection?.isFullscreen)}
              isMaximized={Boolean(connection?.isMaximized)}
            />
          )}
        </div>

        {/* The full real overlay set (mirrors DesktopController's `overlays`). */}
        <RemoteDisplayBanner />
        <MainWindowOverlays
          enabled={gatewayState === 'open'}
          onCompleted={() => {
            void refreshHermesConfig()
            void refreshCurrentModel()
            void queryClient.invalidateQueries({ queryKey: ['model-options'] })
          }}
          onSelectModel={selectModel}
          profile={activeGatewayProfile}
          requestGateway={requestGateway}
        />
        <LazyModelPickerHost
          gateway={gateway || undefined}
          onSelect={selectModel}
          ownerConnectionId={activeConnectionId || undefined}
          profile={activeGatewayProfile}
          requestGateway={requestGateway}
        />
        <LazySessionPickerHost onResume={sessionId => openSessionFromPicker(sessionId, navigate)} />
        <LazyModelVisibilityHost
          gateway={gateway || undefined}
          onOpenProviders={openProviderSettings}
          ownerConnectionId={activeConnectionId || undefined}
          profile={activeGatewayProfile}
        />
        <LazyUpdatesOverlayHost />
        <GatewayConnectingOverlay />
        <StartupOverlay />
        <UpdateHoldOverlay />
        <LazyCommandPaletteHost />
        <LazyPluginInstallHost />
        <LazyPetGenerateHost />
        <LazySessionSwitcherHost />
        <LazyFileActionDialogsHost />
        <LazyMcpInstallDeepLinkHost />
        <RemoteFolderPicker />
        <FindBar />
        {settingsOpen && (
          <Suspense fallback={<SettingsFrameFallback onClose={closeOverlayToPreviousRoute} />}>
            <SettingsView
              gateway={gateway}
              onClose={closeOverlayToPreviousRoute}
              onConfigSaved={() => {
                void refreshHermesConfig()
                void refreshCurrentModel()
                void queryClient.invalidateQueries({ queryKey: ['model-options'] })
              }}
              onMainModelChanged={(provider, model) => {
                applySavedMainModel(provider, model)
                void refreshCurrentModel()
                void queryClient.invalidateQueries({ queryKey: ['model-options'] })
              }}
              statusItems={systemStatusNode}
            />
          </Suspense>
        )}

        {currentView === 'session-import' && (
          <Suspense fallback={<PageFrameFallback frame="page" onClose={closeOverlayToPreviousRoute} />}>
            <LazySessionImportView
              key={`${activeConnectionId}:${activeGatewayProfile}`}
              onClose={closeOverlayToPreviousRoute}
              onOpenSession={sessionId => {
                void closeOverlayToPreviousRoute()
                void openSession(sessionId, navigate, 'stack')
              }}
              owner={{ connectionId: activeConnectionId || 'local', profile: activeGatewayProfile }}
            />
          </Suspense>
        )}

        {commandCenterOpen && (
          <CommandCenterOverlay
            initialSection={commandCenterInitialSection}
            onClose={closeOverlayToPreviousRoute}
            onDeleteSession={removeSession}
            onLoadMoreSessions={loadMoreSessions}
            onOpenSession={openStoredSession}
            portal={portal}
            search={location.search}
          />
        )}

        {agentsOpen && (
          <Suspense fallback={<PageFrameFallback frame="page" onClose={closeOverlayToPreviousRoute} />}>
            <AgentsView onClose={closeOverlayToPreviousRoute} />
          </Suspense>
        )}

        {cronOpen && (
          <Suspense fallback={<PageFrameFallback frame="schedules" onClose={closeOverlayToPreviousRoute} />}>
            <CronView onClose={closeOverlayToPreviousRoute} onOpenSession={openStoredSession} />
          </Suspense>
        )}

        {webhooksOpen && (
          <Suspense fallback={<PageFrameFallback frame="page" onClose={closeOverlayToPreviousRoute} />}>
            <WebhooksView onClose={closeOverlayToPreviousRoute} />
          </Suspense>
        )}

        {profilesOpen && (
          <Suspense fallback={<AgentsFrameFallback onClose={closeOverlayToPreviousRoute} />}>
            <ProfilesView onClose={closeOverlayToPreviousRoute} />
          </Suspense>
        )}

        {starmapOpen && (
          <Suspense fallback={<PageFrameFallback frame="page" onClose={closeOverlayToPreviousRoute} />}>
            <StarmapView onClose={closeOverlayToPreviousRoute} />
          </Suspense>
        )}

        {/* Toasts above everything. */}
        <NotificationStack />

        {/* Shell modal hosts: confirm()'s question + the install gate's connect-to-existing step. */}
        <ShellModalHosts />
        <PreviewSigninsBoot />

        {/* Send Diagnostics consent/upload dialog — driven by $sendDiagnostics
          (error card action); renders nothing until requested. */}
        <LazySendDiagnosticsHost />

        {/* Fallback modal when opening an external URL fails — carries the URL
          so a dead system-browser click is never silent. */}
        <ExternalOpenFailedDialog />

        {/* Petdex floating mascot — renders nothing unless installed + enabled.
          Never in the HUD: that window is the chat bar and nothing else. */}
        {!isHudWindow() && !isBrowserWindow() && <FloatingPet />}

        {/* In-app tips. Renders nothing until the app is quiet and has something
          to point at, and nothing at all once they're off or all retired. The
          HUD and browser windows have none of the surfaces a tip talks about. */}
        {!isHudWindow() && !isBrowserWindow() && <TipHost />}
      </ContribWiringContext.Provider>
    </StableNavigateContext>
  )
}

const loadCommandPalette = () => import('../command-palette').then(mod => ({ default: mod.CommandPalette }))
const LazyCommandPalette = lazy(loadCommandPalette)

function LazyCommandPaletteHost() {
  const open = useStore($commandPaletteOpen)

  // Warm the command-palette chunk once the app is well past cold boot so
  // cold launch skips parsing ⌘K + settings-manifest + cmdk while the first
  // ⌘K press stays instant.
  useEffect(() => {
    if (open) {
      return
    }

    let idleId: number | null = null
    const idle = (window as unknown as { requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number })
      .requestIdleCallback

    const timer = window.setTimeout(() => {
      if (idle) {
        idleId = idle(() => void loadCommandPalette(), { timeout: 3000 })
      } else {
        void loadCommandPalette()
      }
    }, 5000)

    return () => {
      window.clearTimeout(timer)

      if (idleId !== null) {
        ;(window as unknown as { cancelIdleCallback?: (handle: number) => void }).cancelIdleCallback?.(idleId)
      }
    }
  }, [open])

  if (!open) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyCommandPalette />
    </Suspense>
  )
}

const LazyModelPickerOverlay = lazy(() =>
  import('../model-picker-overlay').then(mod => ({ default: mod.ModelPickerOverlay }))
)
const LazyModelVisibilityOverlay = lazy(() =>
  import('../model-visibility-overlay').then(mod => ({ default: mod.ModelVisibilityOverlay }))
)
const LazySessionPickerOverlay = lazy(() =>
  import('../session-picker-overlay').then(mod => ({ default: mod.SessionPickerOverlay }))
)
const LazyUpdatesOverlay = lazy(() => import('../updates-overlay').then(mod => ({ default: mod.UpdatesOverlay })))
const LazyPluginInstallModal = lazy(() =>
  import('../settings/plugin-install-modal').then(mod => ({ default: mod.PluginInstallModal }))
)
const LazyPetGenerateOverlay = lazy(() =>
  import('../pet-generate/pet-generate-overlay').then(mod => ({ default: mod.PetGenerateOverlay }))
)
const LazySessionSwitcher = lazy(() => import('../session-switcher').then(mod => ({ default: mod.SessionSwitcher })))
const LazyMcpInstallDeepLinkDialog = lazy(() =>
  import('./mcp-install-deeplink-dialog').then(mod => ({ default: mod.McpInstallDeepLinkDialog }))
)
const LazySendDiagnosticsDialog = lazy(() =>
  import('@/components/send-diagnostics-dialog').then(mod => ({ default: mod.SendDiagnosticsHost }))
)
const LazySessionImportView = lazy(() =>
  import('../session-import').then(mod => ({ default: mod.SessionImportView }))
)

function LazyModelPickerHost(props: ComponentProps<typeof ModelPickerOverlay>) {
  const open = useStore($modelPickerOpen)
  const gatewayOpen = useStore($gatewayState) === 'open'

  if (!open || !gatewayOpen) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyModelPickerOverlay {...props} />
    </Suspense>
  )
}

function LazyModelVisibilityHost(props: ComponentProps<typeof ModelVisibilityOverlay>) {
  const open = useStore($modelVisibilityOpen)
  const gatewayOpen = useStore($gatewayState) === 'open'

  if (!open || !gatewayOpen) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyModelVisibilityOverlay {...props} />
    </Suspense>
  )
}

function LazySessionPickerHost({ onResume }: { onResume: (sessionId: string) => void }) {
  const open = useStore($sessionPickerOpen)
  const gatewayOpen = useStore($gatewayState) === 'open'

  if (!open || !gatewayOpen) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazySessionPickerOverlay onResume={onResume} />
    </Suspense>
  )
}

function LazyUpdatesOverlayHost() {
  const open = useStore($updateOverlayOpen)
  const [mounted, setMounted] = useState(open)

  useEffect(() => {
    if (open) {
      setMounted(true)
    }
  }, [open])

  if (!mounted) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyUpdatesOverlay />
    </Suspense>
  )
}

function LazyPluginInstallHost() {
  const request = useStore($pluginInstallRequest)
  const [mounted, setMounted] = useState(Boolean(request))

  useEffect(() => {
    if (request) {
      setMounted(true)
    }
  }, [request])

  if (!mounted) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyPluginInstallModal />
    </Suspense>
  )
}

function LazyPetGenerateHost() {
  const open = useStore($petGenerateOpen)

  if (!open) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyPetGenerateOverlay />
    </Suspense>
  )
}

function LazySessionSwitcherHost() {
  const open = useStore($switcherOpen)

  if (!open) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazySessionSwitcher />
    </Suspense>
  )
}

function LazyMcpInstallDeepLinkHost() {
  const request = useStore($mcpInstallRequest)

  if (!request) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyMcpInstallDeepLinkDialog />
    </Suspense>
  )
}

const LazyFileActionDialogs = lazy(async () => ({
  default: (await import('../right-sidebar/file-actions')).FileActionDialogs
}))

function LazyFileActionDialogsHost() {
  const dialog = useStore($fileActionDialog)

  if (!dialog) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyFileActionDialogs />
    </Suspense>
  )
}

function LazySendDiagnosticsHost() {
  const state = useStore($sendDiagnostics)

  if (!state || state.inline) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazySendDiagnosticsDialog />
    </Suspense>
  )
}
