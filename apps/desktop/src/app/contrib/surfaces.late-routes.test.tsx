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
import { HashRouter, MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { ROUTES_AREA } from '../routes'
import { useRouteResume } from '../session/hooks/use-route-resume'
import { useRouteResumeLocation } from '../session/hooks/use-route-resume-location'
import { useOverlayRouting } from '../shell/hooks/use-overlay-routing'

import { ChatRoutesSurface } from './surfaces'
import type { WiringActions } from './types'

vi.mock('@/store/connections', () => ({ $activeConnectionId: atom('local') }))
vi.mock('@/store/gateway', () => ({ $gateway: atom<unknown>(null) }))
vi.mock('@/store/machine-status', () => ({ useMachineState: () => 'open' }))
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default') }))
vi.mock('@/store/session-states', () => ({ markSelectionRestore: vi.fn() }))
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
    const latePage = screen.getByTestId('late-page')
    expect(latePage).toBeTruthy()
    // Contributed plugin pages mount inside a [data-plugin-page] shell with a relative inner host
    // so Windows/Linux caption controls clear both flow headers and position:absolute top-right pills.
    const pluginFrame = latePage.closest('[data-plugin-page]')
    expect(pluginFrame).toBeTruthy()
    expect(latePage.parentElement?.className).toContain('relative')
    expect(screen.queryByTestId('chat-view')).toBeNull()
    act(() => dispose())
  })
})

describe('cold Webapp links during disk plugin discovery', () => {
  const resumeSession = vi.fn(async () => undefined)
  const startFreshSessionDraft = vi.fn()
  const actions = {} as WiringActions

  function StartupRoute() {
    const { currentView, routedSessionId } = useOverlayRouting()
    const activeSessionIdRef = useRef<string | null>(null)
    const creatingSessionRef = useRef(false)
    const runtimeIdByStoredSessionIdRef = useRef(new Map<string, string>())
    const selectedStoredSessionIdRef = useRef<string | null>(null)

    useRouteResume({
      ...useRouteResumeLocation(),
      activeSessionId: null,
      activeSessionIdRef,
      creatingSessionRef,
      currentView,
      freshDraftReady: false,
      gatewayState: 'open',
      resumeExhaustedSessionId: null,
      resumeFailedSessionId: null,
      resumeSession,
      routedSessionId,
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
  let priorHistoryState: unknown
  let priorHost: string | undefined

  beforeEach(() => {
    priorUrl = url()
    priorHistoryState = window.history.state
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
    window.history.replaceState(priorHistoryState, '', priorUrl)

    if (priorHost === undefined) {
      delete window.document.documentElement.dataset.hermesDesktopHost
    } else {
      window.document.documentElement.dataset.hermesDesktopHost = priorHost
    }
  })

  function renderLink(link: string) {
    window.history.replaceState(null, '', link)

    return render(
      <HashRouter>
        <StartupRoute />
      </HashRouter>
    )
  }

  it.each([
    ['canonical', 'late-board'],
    ['case-insensitive', 'LATE-BOARD'],
    ['trailing-slash', 'late-board/'],
    ['percent-encoded', '%6Cate-board']
  ])('opens a %s late plugin link without rewriting its URL or resuming a chat', (_, pathname) => {
    const link = `/?profile=zf-reviewer#/${pathname}?profile=default`
    const { unmount } = renderLink(link)

    expect(url()).toBe(link)
    expect(screen.queryByRole('heading', { name: 'Late plugin board' })).toBeNull()
    expect(resumeSession).not.toHaveBeenCalled()

    let dispose: (() => void) | undefined
    try {
      act(() => {
        dispose = registry.register({
          area: ROUTES_AREA,
          id: 'late-board',
          data: { path: '/late-board' },
          render: () => <h1>Late plugin board</h1>
        })
      })

      expect(screen.getByRole('heading', { name: 'Late plugin board' })).toBeTruthy()
      expect(url()).toBe(link)

      act(() => $diskPluginsScanPending.set(false))

      expect(screen.getByRole('heading', { name: 'Late plugin board' })).toBeTruthy()
      expect(url()).toBe(link)
      expect(resumeSession).not.toHaveBeenCalled()
      expect(startFreshSessionDraft).not.toHaveBeenCalled()
    } finally {
      unmount()
      dispose?.()
    }
  })

  it('resumes a genuine chat link once the scan settles without a plugin claiming it', () => {
    const link = '/#/stored-chat?profile=default'
    renderLink(link)

    expect(resumeSession).not.toHaveBeenCalled()

    act(() => $diskPluginsScanPending.set(false))

    expect(resumeSession).toHaveBeenCalledExactlyOnceWith('stored-chat', true, {
      connectionId: 'local',
      profile: 'default'
    })
    expect(url()).toBe(link)
    expect(startFreshSessionDraft).not.toHaveBeenCalled()
  })
})
