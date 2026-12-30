import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { APP_ROUTES, isOverlayView } from '../routes'

import { ChatRoutesSurface } from './surfaces'
import type { WiringActions } from './types'

vi.mock('@/contrib/react/use-contributions', () => ({ useContributions: vi.fn() }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom('local') }))
vi.mock('@/store/gateway', () => ({ $gateway: atom<unknown>(null) }))
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default'), $showAllProfiles: atom(false) }))
// The sidebar surface reads whether a chat tile has focus (store/session-focus derives it from the
// session store mocked below).
vi.mock('@/store/session-focus', () => ({
  $focusedSessionIsTile: atom(false),
  $focusedStoredSessionId: atom(null)
}))
vi.mock('@/store/session', () => ({
  $freshDraftReady: atom(false),
  $gatewayState: atom('open')
}))
vi.mock('../chat', () => ({ ChatView: () => <div data-testid="chat-view" /> }))
vi.mock('../page-views', () => ({
  ArtifactsView: () => null,
  CapabilitiesView: () => <div data-testid="capabilities-view" />,
  ConnectionsView: () => <div data-testid="connections-view" />,
  DesignSystemView: () => null,
  InboxView: () => null,
  MessagingView: () => null,
  MissionsView: () => null
}))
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

afterEach(cleanup)

// The route table (`APP_ROUTES`) and the `<Route>` list are kept by hand in two
// files. A workspace page whose path is missing from the `<Route>` list matches
// `:sessionId`, so the app opens a chat for a session named after the page.
// Overlays are exempt: they are modal cards over whatever the shell shows.
describe('ChatRoutesSurface and APP_ROUTES', () => {
  const pages = APP_ROUTES.filter(route => route.view !== 'chat' && !isOverlayView(route.view))

  it.each(pages.map(route => [route.path]))('%s has its own route and never opens as a session', path => {
    const actions = { getGateway: () => null } as unknown as WiringActions

    render(
      <MemoryRouter initialEntries={[path]}>
        <ChatRoutesSurface actions={actions} />
      </MemoryRouter>
    )

    expect(screen.queryByTestId('chat-view')).toBeNull()
  })
})

describe('the Capabilities split keeps old links alive', () => {
  const actions = { getGateway: () => null } as unknown as WiringActions

  function renderAt(path: string) {
    render(
      <MemoryRouter initialEntries={[path]}>
        <ChatRoutesSurface actions={actions} />
      </MemoryRouter>
    )
  }

  it.each(['/capabilities?tab=connectors', '/capabilities?tab=messaging&profile=ops'])(
    'sends the redesign’s legacy tab link %s to Connections with its query intact',
    async path => {
      $shellChoice.set(true)
      renderAt(path)

      expect(await screen.findByTestId('connections-view')).toBeTruthy()
      expect(screen.queryByTestId('capabilities-view')).toBeNull()
    }
  )

  it('keeps the connector tab on Capabilities in classic', async () => {
    renderAt('/capabilities?tab=connectors')

    expect(await screen.findByTestId('capabilities-view')).toBeTruthy()
    expect(screen.queryByTestId('connections-view')).toBeNull()
  })

  it('sends classic users on /connections back to Capabilities', async () => {
    renderAt('/connections')

    expect(await screen.findByTestId('capabilities-view')).toBeTruthy()
    expect(screen.queryByTestId('connections-view')).toBeNull()
  })
})
