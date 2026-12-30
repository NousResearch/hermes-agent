/**
 * A plugin page route registered AFTER the workspace surface mounts must
 * become navigable. Regression for late-loaded desktop plugins (disk plugins
 * load async): the route table was compiled into a memo slot keyed on
 * unrelated props, so a late `routes`-area registration never entered the
 * table — the sidebar row rendered but navigating to the path fell through
 * to the `:sessionId` chat route. Uses the REAL useContributions + registry
 * (unlike surfaces.test.tsx) because the reactive flow is the subject.
 */
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { Link, MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { ROUTES_AREA } from '@/app/routes'
import { useOverlayRouting } from '@/app/shell/hooks/use-overlay-routing'
import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { ChatRoutesSurface } from './surfaces'
import type { WiringActions } from './types'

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
  $gatewayState: atom('open')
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

it.each(['classic', 'portal'])('closes a contributed page to the current chat in the %s shell', shell => {
  $shellChoice.set(shell === 'portal')
  const dispose = registry.register({
    area: ROUTES_AREA,
    id: 'test-board',
    data: { path: '/test-board' },
    render: ({ onClose }: { onClose?: () => void } = {}) => (
      <button onClick={onClose} type="button">
        Close board
      </button>
    )
  })
  onTestFinished(dispose)

  const actions = {} as WiringActions

  function Workspace() {
    const { pathname, search, hash } = useLocation()
    // ContribWiring updates actions in place so memoized surfaces can stay mounted.
    actions.closeContributedRoute = useOverlayRouting().closeOverlayToPreviousRoute

    return (
      <>
        <Link to="/test-board">Open board</Link>
        <output data-testid="location">{`${pathname}${search}${hash}`}</output>
        <ChatRoutesSurface actions={actions} />
      </>
    )
  }

  const chatRoute = '/conversation?profile=default#message'
  render(
    <MemoryRouter initialEntries={[chatRoute]}>
      <Workspace />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('link', { name: 'Open board' }))
  expect(screen.getByTestId('location').textContent).toBe('/test-board')
  fireEvent.click(screen.getByRole('button', { name: 'Close board' }))
  expect(screen.getByTestId('location').textContent).toBe(chatRoute)
})
