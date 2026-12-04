/**
 * Wiring surfaces — each pane is its own memoized component. Every surface
 * reads the reactive state it renders from at the leaf (its own atom
 * subscriptions) and reaches the controller's callbacks through the stable
 * `actions` bag, so a state change scoped to one surface (or a bare
 * wiring-controller tick) never re-renders another. This is what keeps the
 * layout tree's zones independently rendered — the whole point of the shell.
 */

import { useStore } from '@nanostores/react'
import { type ComponentProps, memo, type ReactNode, Suspense, useMemo, useState } from 'react'
import { Navigate, Route, Routes, useLocation, useNavigate, useParams } from 'react-router'

import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { $activeConnectionId } from '@/store/connections'
import { $gateway } from '@/store/gateway'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { $activeGatewayProfile } from '@/store/profile'
import { $freshDraftReady, $gatewayState } from '@/store/session'
import { $focusedSessionIsTile } from '@/store/session-focus'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { $statusbarVisible } from '@/store/statusbar-prefs'

import { ChatView } from '../chat'
import { ChatSidebar } from '../chat/sidebar'
import { PortalSidebar } from '../chat/sidebar/portal/portal-sidebar'
import { SplashCoveredRoutes } from '../discovery/splash-layer'
import { type PageFrameKind, WorkspacePageFallback } from '../overlays/page-header-skeleton'
import {
  ArtifactsView,
  CapabilitiesView,
  ConnectionsView,
  DesignSystemView,
  InboxView,
  MessagingView
} from '../page-views'
import { PortalGatewayMenuPanel } from '../redesign/portal-gateway-menu-panel'
import { PortalStatusBarItems, PortalSystemStatus } from '../redesign/portal-status-bar'
import { TerminalPaneChrome } from '../right-sidebar/terminal/chrome'
import {
  CAPABILITIES_ROUTE,
  CONNECTIONS_ROUTE,
  contributedRoutes,
  isOverlayView,
  MESSAGING_ROUTE,
  NEW_CHAT_ROUTE,
  ROUTES_AREA,
  sessionRoute,
  SETTINGS_ROUTE
} from '../routes'
import { backupSettingsHrefForLegacy } from '../settings/backup-palette'
import { useStatusSnapshot } from '../shell/hooks/use-status-snapshot'
import { useStatusbarItems } from '../shell/hooks/use-statusbar-items'
import { ModelMenuPanel } from '../shell/model-menu-panel'
import { ReasoningMenuPanel } from '../shell/reasoning-menu-panel'
import { type SetStatusbarItemGroup, StatusbarControls } from '../shell/statusbar-controls'

import { latestChatActions, latestSidebarActions } from './latest-actions'
import { setStatusbarItemGroup, useStatusbarContributions } from './panes'
import { useStatusRequester } from './status-requester'
import type { SidebarActions, WiringActions } from './types'


export function LegacySessionRedirect() {
  const { sessionId } = useParams()

  return <Navigate replace to={sessionId ? sessionRoute(sessionId) : NEW_CHAT_ROUTE} />
}

/** The retired Move to Hermes Cloud page, which the portal's link still opens. */
function MoveToCloudRedirect() {
  return <Navigate replace to={backupSettingsHrefForLegacy(useLocation().search)} />
}

/** The rail split Capabilities into Connections and Capabilities. In the redesign, a deep link or
 *  bookmark to the connector or messaging tab of the old page belongs on Connections; classic keeps
 *  its single four-tab page exactly as it was. */
function CapabilitiesWorkspacePage({
  setStatusbarItemGroup,
  surface
}: {
  setStatusbarItemGroup?: SetStatusbarItemGroup
  surface?: 'all' | 'capabilities' | 'connections'
}) {
  const portal = usePortalShell()
  const { hash, search } = useLocation()
  const tab = new URLSearchParams(search).get('tab')

  if (portal && (tab === 'connectors' || tab === 'messaging')) {
    return <Navigate replace to={`${CONNECTIONS_ROUTE}${search}${hash}`} />
  }
  return <CapabilitiesView setStatusbarItemGroup={setStatusbarItemGroup} surface={surface} />
}

/** Classic shell keeps its single four-tab Capabilities page and separate Messaging route; if a
 *  user flips out of the redesign while on `/connections`, land them back on the classic equivalent. */
function ConnectionsWorkspacePage({ setStatusbarItemGroup }: { setStatusbarItemGroup?: SetStatusbarItemGroup }) {
  const portal = usePortalShell()
  const { hash, search } = useLocation()

  if (!portal) {
    const params = new URLSearchParams(search)
    const tab = params.get('tab')

    if (tab === 'messaging') {
      params.delete('tab')
      const qs = params.toString()

      return <Navigate replace to={`${MESSAGING_ROUTE}${qs ? `?${qs}` : ''}${hash}`} />
    }

    params.set('tab', 'connectors')

    return <Navigate replace to={`${CAPABILITIES_ROUTE}?${params}${hash}`} />
  }

  return <ConnectionsView setStatusbarItemGroup={setStatusbarItemGroup} />
}
export const SidebarSurface = memo(function SidebarSurface({
  actions,
  currentView
}: {
  actions: SidebarActions
  currentView: ComponentProps<typeof ChatSidebar>['currentView']
}) {
  const latestActions = useMemo(() => latestSidebarActions(actions), [actions])

  const portal = usePortalShell()
  const Sidebar = portal ? PortalSidebar : ChatSidebar
  // Under a route overlay the redesign's sidebar is covered, and beside a page it is collapsed, but
  // never gone (route-cover.tsx, NavigationWithChatSidebar): it keeps the view it was showing, so moving
  // between pages and overlays never re-renders it.
  const focusedTile = useStore($focusedSessionIsTile)
  const covered = portal && (isOverlayView(currentView) || (currentView !== 'chat' && !focusedTile))
  const [shownView, setShownView] = useState(currentView)

  if (!covered && shownView !== currentView) {
    setShownView(currentView)
  }

  return <Sidebar currentView={covered ? shownView : currentView} {...latestActions} />
})

export const TerminalSurface = memo(function TerminalSurface() {
  return (
    <div className="relative flex h-full min-h-0 flex-col overflow-hidden bg-(--ui-terminal-surface-background)">
      <TerminalPaneChrome />
    </div>
  )
})

/** Owns the statusbar's own data hooks (status snapshot poll, contributed
 *  items) so its 15s refresh — and any statusbar-only churn — re-renders the
 *  bar alone, never the chat/sidebar/terminal. */
export const StatusbarSurface = memo(function StatusbarSurface({
  actions,
  agentsOpen,
  chatOpen,
  chatStatus,
  commandCenterOpen,
  onClose
}: {
  actions: WiringActions
  agentsOpen: boolean
  chatOpen: boolean
  /** The redesign's status bar chips, in place of the classic bar. */
  chatStatus?: boolean
  commandCenterOpen: boolean
  onClose?: () => void
}) {
  const portal = usePortalShell()
  const advanced = useStore($showsAdvancedChrome)
  // The mode-resolved bar visibility: in Simple it is up exactly when the bar carries something
  // that must stay reachable (the free tier's Sign in, onboarding progress).
  const statusbarVisible = useStore($statusbarVisible)
  const activeConnectionId = useStore($activeConnectionId)
  const activeGatewayProfile = useStore($activeGatewayProfile)
  const gatewayState = useStore($gatewayState)
  const setupGuide = useStore($setupGuideOnboarding)
  // The classic first run's demo layout hides the bar: behaviour, so it follows the preference.
  const demoLayout = useStore($chatOnboardingSolo) && !setupGuide
  const freshDraftReady = useStore($freshDraftReady)
  const gatewayScope = `${activeConnectionId ?? ''}\0${activeGatewayProfile}`

  const requestStatus = useStatusRequester(actions.requestGateway)
  const navigate = useNavigate()

  const { inferenceStatus, statusSnapshot } = useStatusSnapshot(gatewayState, requestStatus, gatewayScope)
  const extraLeftItems = useStatusbarContributions('left')
  const extraRightItems = useStatusbarContributions('right')

  const { leftStatusbarItems, statusbarItems } = useStatusbarItems({
    agentsOpen,
    changeSessionCwd: actions.changeSessionCwd,
    chatOpen,
    commandCenterOpen,
    extraLeftItems,
    extraRightItems,
    freshDraftReady,
    gatewayState,
    inferenceStatus,
    openAgents: actions.openAgents,
    openCommandCenterSection: actions.openCommandCenterSection,
    requestGateway: actions.requestGateway,
    statusSnapshot,
    toggleCommandCenter: actions.toggleCommandCenter
  })

  if (demoLayout) {
    return null
  }

  const portalItems = [...leftStatusbarItems, ...statusbarItems]
  const contributed = new Set([...extraLeftItems, ...extraRightItems].map(item => item.id))

  if (chatStatus) {
    return <PortalStatusBarItems contributed={contributed} items={portalItems} />
  }

  if (onClose) {
    return (
      <>
        <PortalGatewayMenuPanel
          gatewayState={gatewayState}
          inferenceStatus={inferenceStatus}
          key={gatewayScope}
          onClose={onClose}
          onOpenLogs={() =>
            portal ? navigate(`${SETTINGS_ROUTE}?tab=system#logs`) : actions.openCommandCenterSection('system')
          }
          onOpenSystem={() =>
            portal ? navigate(`${SETTINGS_ROUTE}?tab=system`) : actions.openCommandCenterSection('system')
          }
          statusSnapshot={statusSnapshot}
        />
        {(advanced || statusbarVisible) && (
          <PortalSystemStatus contributed={contributed} items={portalItems} />
        )}
      </>
    )
  }

  return <StatusbarControls items={statusbarItems} leftItems={leftStatusbarItems} sidebar={portal} />
})

/** The workspace pane: the real route table (chat + full-page views + plugin
 *  routes). Subscribes to the gateway instance/state and ROUTES_AREA itself;
 *  the voice cap arrives as a prop. ChatView subscribes to its own session
 *  atoms, so streaming never round-trips through the controller. */
export const ChatRoutesSurface = memo(function ChatRoutesSurface({
  actions,
  maxVoiceRecordingSeconds
}: {
  actions: WiringActions
  maxVoiceRecordingSeconds?: number
}) {
  const activeConnectionId = useStore($activeConnectionId)
  const activeGatewayProfile = useStore($activeGatewayProfile)
  const gateway = useStore($gateway)
  const gatewayState = useStore($gatewayState)
  const routeSnapshot = useContributions(ROUTES_AREA)
  const routeContributions = contributedRoutes(routeSnapshot)

  const modelMenuContent = useMemo(
    () =>
      gatewayState === 'open' ? (
        <ModelMenuPanel
          gateway={gateway || undefined}
          onFollowDefaultModel={actions.followDefaultModel}
          onSelectModel={actions.selectModel}
          ownerConnectionId={activeConnectionId || undefined}
          profile={activeGatewayProfile}
          requestGateway={actions.requestGateway}
        />
      ) : null,
    [actions, activeConnectionId, activeGatewayProfile, gateway, gatewayState]
  )

  const reasoningMenuContent = useMemo(
    () =>
      gatewayState === 'open' ? (
        <ReasoningMenuPanel
          gateway={gateway || undefined}
          onSelectModel={actions.selectModel}
          ownerConnectionId={activeConnectionId || undefined}
          profile={activeGatewayProfile}
          requestGateway={actions.requestGateway}
        />
      ) : null,
    [actions, activeConnectionId, activeGatewayProfile, gateway, gatewayState]
  )

  const chatActions = useMemo(() => latestChatActions(actions), [actions])
  const portal = usePortalShell()

  const chatView = (
    <ChatView
      gateway={gateway}
      maxVoiceRecordingSeconds={maxVoiceRecordingSeconds}
      modelMenuContent={modelMenuContent}
      modelOptionsOwnerConnectionId={activeConnectionId || undefined}
      modelOptionsProfile={activeGatewayProfile}
      onChangeCwd={actions.changeSessionCwd}
      reasoningMenuContent={reasoningMenuContent}
      requestModelOptionsForOwner={actions.requestGateway}
      {...chatActions}
    />
  )

  // FULL-PAGE views (not chat): a page is not a tab-able surface, so the zone's
  // tab strip stands down while one is showing. That is `paneChrome.headerVeto`
  // on the contribution, not a DOM marker — the `data-zone-no-header` attribute
  // that used to ride this wrapper gated a body double-click toggle that no
  // longer exists, and nothing has read it since.
  // A built-in page waits in its own frame; a contributed page's layout is its own business.
  const page = (view: ReactNode, frame?: PageFrameKind) => (
    <div className="contents">
      <Suspense fallback={frame && <WorkspacePageFallback frame={frame} />}>{view}</Suspense>
    </div>
  )

  // Everything the router reads as a chat location (appViewForPath), redirects included.
  const chatRoutes = (
    <>
      <Route element={chatView} index />
      <Route element={chatView} path=":sessionId" />
      <Route element={<Navigate replace to={NEW_CHAT_ROUTE} />} path="new" />
      <Route element={<LegacySessionRedirect />} path="sessions/:sessionId" />
      <Route element={<MoveToCloudRedirect />} path="move-to-cloud" />
      <Route element={<Navigate replace to={NEW_CHAT_ROUTE} />} path="*" />
    </>
  )

  const pageRoutes = (
    <>
      <Route
        element={page(<ConnectionsWorkspacePage setStatusbarItemGroup={setStatusbarItemGroup} />, 'capabilities')}
        path="connections"
      />
      <Route
        element={page(
          <CapabilitiesWorkspacePage setStatusbarItemGroup={setStatusbarItemGroup} surface="capabilities" />,
          'capabilities'
        )}
        path="capabilities"
      />
      <Route
        element={page(<MessagingView setStatusbarItemGroup={setStatusbarItemGroup} />, 'messaging')}
        path="messaging"
      />
      <Route
        element={page(<ArtifactsView setStatusbarItemGroup={setStatusbarItemGroup} />, 'library')}
        path="artifacts"
      />
      <Route element={page(<InboxView />, 'page')} path="inbox" />
      <Route element={page(<DesignSystemView />, 'page')} path="design-system" />
      <Route element={null} path="agents" />
      <Route element={null} path="command-center" />
      <Route element={null} path="cron" />
      <Route element={null} path="profiles" />
      <Route element={null} path="settings" />
      <Route element={null} path="starmap" />
      <Route element={null} path="webhooks" />
      {/* Registry-contributed pages (core features + plugins) render in the
            workspace pane like any built-in view — behind the same blast wall
            as every other contribution mount. */}
      {routeContributions.map(route => (
        <Route
          element={page(
            <ContribBoundary id={route.key}>
              <ContribRender render={route.render} />
            </ContribBoundary>
          )}
          key={route.key}
          path={route.path.slice(1)}
        />
      ))}
    </>
  )

  // The redesign paints pages over a kept chat (route-cover.tsx); classic swaps them in place.
  if (portal) {
    return <SplashCoveredRoutes chat={chatRoutes} pages={pageRoutes} />
  }

  return (
    <Routes>
      {chatRoutes}
      {pageRoutes}
    </Routes>
  )
})
