/**
 * A plugin page route registered AFTER the workspace surface mounts must
 * become navigable. Regression for late-loaded desktop plugins (disk plugins
 * load async): the route table was compiled into a memo slot keyed on
 * unrelated props, so a late `routes`-area registration never entered the
 * table — the sidebar row rendered but navigating to the path fell through
 * to the `:sessionId` chat route. Uses the REAL useContributions + registry
 * (unlike surfaces.test.tsx) because the reactive flow is the subject.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { useRef } from 'react'
import { HashRouter, MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $diskPluginsScanPending } from '@/contrib/plugin-discovery-state'
import { useContributions } from '@/contrib/react/use-contributions'
import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { appViewForPath, ROUTES_AREA, routeSessionId } from '../routes'
import { useRouteResume } from '../session/hooks/use-route-resume'

import { ChatRoutesSurface } from './surfaces'
import type { WiringActions } from './types'

vi.mock('@/store/session-states', () => ({ markSelectionRestore: vi.fn() }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom('local') }))
vi.mock('@/store/gateway', () => ({ $gateway: atom<unknown>(null) }))
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default') }))
// The sidebar surface reads whether a chat tile has focus (store/session-focus derives it from the
// session store mocked below).
vi.mock('@/store/session-focus', () => ({
  $focusedSessionIsTile: atom(false),
  $focusedStoredSessionId: atom(null)
}))
vi.mock('@/store/session', () => ({
  $freshDraftReady: atom(false),
  $gatewayState: atom('open'),
  $resumeReattachSessionId: atom(null),
  setResumeExhaustedSessionId: vi.fn()
}))
vi.mock('../page-views', () => ({
  ArtifactsView: () => null,
  CapabilitiesView: () => null,
  ConnectionsView: () => null,
  DesignSystemView: () => null,
  InboxView: () => null,
  MessagingView: () => null
}))
vi.mock('../chat', () => ({ ChatView: () => <div data-testid="chat-view" /> }))
vi.mock('../chat/sidebar', () => ({ ChatSidebar: () => null }))
// The splash reads the live session store this file mocks; with no splash the pane is its routes.
vi.mock('../discovery/splash-layer', async () => ({
  SplashCoveredRoutes: (await import('./route-cover')).KeptChatRoutes
}))
vi.mock('../chat/sidebar/portal/portal-sidebar', () => ({ PortalSidebar: () => null }))
vi.mock('../right-sidebar/terminal/chrome', () => ({ TerminalPaneChrome: () => null }))
vi.mock('../shell/hooks/use-status-snapshot', () => ({ useStatusSnapshot: () => ({}) }))
vi.mock('../shell/hooks/use-statusbar-items', () => ({
  useStatusbarItems: () => ({ leftStatusbarItems: [], statusbarItems: [] })
}))
vi.mock('../shell/statusbar-controls', () => ({ StatusbarControls: () => null }))
vi.mock('../shell/approval-owner', () => ({
  useApprovalOwnerSync: () => {},
  useFocusedApprovalOwner: () => ({ connectionId: 'local', profile: 'default' })
}))
vi.mock('./latest-actions', () => ({ latestChatActions: () => ({}), latestSidebarActions: () => ({}) }))
vi.mock('./panes', () => ({ setStatusbarItemGroup: vi.fn(), useStatusbarContributions: () => [] }))
vi.mock('../shell/model-menu-panel', () => ({ ModelMenuPanel: () => null }))
vi.mock('../shell/reasoning-menu-panel', () => ({ ReasoningMenuPanel: () => null }))

// These routes are the classic shell's; the redesign has its own surface tests.
beforeEach(() => $shellChoice.set(false))
afterEach(() => $shellChoice.set(null))

afterEach(() => {
  cleanup()
})

describe('ChatRoutesSurface late-registered plugin routes', () => {
  it('renders a page whose route registers after mount', () => {
    const actions = {} as unknown as WiringActions

    render(
      <MemoryRouter initialEntries={['/late-plugin']}>
        <ChatRoutesSurface actions={actions} />
      </MemoryRouter>
    )

    // Before registration the path falls through to the chat catch-all.
    expect(screen.queryByTestId('late-page')).toBeNull()
    expect(screen.getByTestId('chat-view')).toBeTruthy()

    let dispose = () => {}
    act(() => {
      dispose = registry.register({
        area: 'routes',
        id: 'late-plugin:page',
        data: { path: '/late-plugin' },
        render: () => <div data-testid="late-page" />
      })
    })

    // The late registration must reach the route table and win over the
    // `:sessionId` dynamic route.
    expect(screen.getByTestId('late-page')).toBeTruthy()
    expect(screen.queryByTestId('chat-view')).toBeNull()

    act(() => dispose())
  })
})

describe('cold Webapp links during disk plugin discovery', () => {
  const resumeSession = vi.fn(async () => undefined)
  const startFreshSessionDraft = vi.fn()
  const actions = {} as WiringActions

  function StartupRoute() {
    const { pathname, search } = useLocation()
    const routes = useContributions(ROUTES_AREA)
    const activeSessionIdRef = useRef<string | null>(null)
    const creatingSessionRef = useRef(false)
    const runtimeIdByStoredSessionIdRef = useRef(new Map<string, string>())
    const selectedStoredSessionIdRef = useRef<string | null>(null)

    useRouteResume({
      activeSessionId: null,
      activeSessionIdRef,
      creatingSessionRef,
      currentView: appViewForPath(pathname, routes),
      freshDraftReady: false,
      gatewayState: 'open',
      locationPathname: pathname,
      locationSearch: search,
      resumeFailedSessionId: null,
      resumeExhaustedSessionId: null,
      resumeSession,
      routedSessionId: routeSessionId(pathname, routes),
      runtimeIdByStoredSessionIdRef,
      selectedStoredSessionId: null,
      selectedStoredSessionIdRef,
      sessionResumeRequest: null,
      startFreshSessionDraft
    })

    return <ChatRoutesSurface actions={actions} />
  }

  const url = () => `${window.location.pathname}${window.location.search}${window.location.hash}`
  let priorUrl: string
  let priorHost: string | undefined

  beforeEach(() => {
    priorUrl = url()
    priorHost = window.document.documentElement.dataset.hermesDesktopHost
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    resumeSession.mockClear()
    startFreshSessionDraft.mockClear()
    $diskPluginsScanPending.set(true)
    $shellChoice.set(true)
  })

  afterEach(() => {
    cleanup()
    $diskPluginsScanPending.set(false)
    window.history.replaceState(null, '', priorUrl)

    if (priorHost === undefined) {
      delete window.document.documentElement.dataset.hermesDesktopHost
    } else {
      window.document.documentElement.dataset.hermesDesktopHost = priorHost
    }
  })

  function renderLink(link: string) {
    window.history.replaceState(null, '', link)
    render(
      <HashRouter>
        <StartupRoute />
      </HashRouter>
    )
  }

  it('mounts the late plugin page without resuming a chat or changing the link', () => {
    const link = '/?profile=zf-reviewer#/late-board'
    renderLink(link)

    expect(url()).toBe(link)
    expect(resumeSession).not.toHaveBeenCalled()

    let dispose = () => {}
    act(() => {
      dispose = registry.register({
        area: ROUTES_AREA,
        id: 'late-board',
        data: { path: '/late-board' },
        render: () => <h1>Late plugin board</h1>
      })
    })

    try {
      expect(screen.getByRole('heading', { name: 'Late plugin board' })).toBeTruthy()

      act(() => $diskPluginsScanPending.set(false))

      expect(screen.getByRole('heading', { name: 'Late plugin board' })).toBeTruthy()
      expect(url()).toBe(link)
      expect(resumeSession).not.toHaveBeenCalled()
      expect(startFreshSessionDraft).not.toHaveBeenCalled()
    } finally {
      cleanup()
      dispose()
    }
  })

  it('resumes a genuine cold chat link once discovery settles without claiming the route', () => {
    renderLink('/#/stored-chat?profile=default')
    expect(resumeSession).not.toHaveBeenCalled()

    act(() => $diskPluginsScanPending.set(false))

    expect(resumeSession).toHaveBeenCalledExactlyOnceWith('stored-chat', true, {
      connectionId: 'local',
      profile: 'default'
    })
  })
})
