import { act, cleanup, createEvent, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useEffect } from 'react'
import { HashRouter, MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { findGroup, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { en } from '@/i18n/en'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $connection, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { _resetUserSessionOpenForTests } from '@/store/session-open-intent'
import { $removedSessionIds } from '@/store/session-removal'
import { $sessionTiles, type SessionTile } from '@/store/session-states'
import { SIDEBAR_NAV_PREFS_AREA } from '@/store/sidebar-nav'

import { AppContextMenu } from '../../context-menu/app-context-menu'
import { $contextMenu } from '../../context-menu/store'
import { openSession } from '../../open-session'
import { navigateToWorkspacePage, ROUTES_AREA, sessionRoute, SIDEBAR_NAV_AREA, syncWorkspaceRoute } from '../../routes'
import { SESSION_VISIT_STATE_KEY, useSessionHistoryReplay } from '../../shell/session-history'

import { SimplifiedGlobalNav } from './simplified-global-nav'

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
})

it('keeps plugin pages reachable and respects visibility, preferences, and unloading', () => {
  const previousMode = $interfaceMode.get()
  setInterfaceMode('simple')

  const dispose = registry.registerMany([
    { area: ROUTES_AREA, id: 'test-board-route', data: { path: '/board' }, render: () => null },
    {
      area: SIDEBAR_NAV_AREA,
      id: 'test-board',
      source: 'plugin:test-plugin',
      data: { label: 'Test board', path: '/board' }
    },
    {
      area: SIDEBAR_NAV_AREA,
      id: 'test-advanced',
      data: { label: 'Advanced page', path: '/advanced', tier: 'advanced' }
    },
    { area: SIDEBAR_NAV_AREA, id: 'test-hidden', data: { label: 'Hidden page', path: '/hidden' } },
    { area: SIDEBAR_NAV_AREA, id: 'test-invalid', data: { label: 'Invalid page', path: 'invalid' } },
    { area: SIDEBAR_NAV_PREFS_AREA, id: 'test-prefs', data: { hide: ['test-hidden'] } }
  ])

  try {
    const onNavigate = vi.fn()
    render(
      <MemoryRouter initialEntries={['/board']}>
        <RootTooltipProvider>
          <SimplifiedGlobalNav onNavigate={onNavigate} />
        </RootTooltipProvider>
      </MemoryRouter>
    )
    const capabilities = screen.getByRole('button', { name: 'Hermes Market' })
    expect(capabilities.hasAttribute('aria-current')).toBe(false)
    expect(screen.queryByRole('button', { name: 'Advanced page' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Hidden page' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Invalid page' })).toBeNull()
    const board = screen.getByRole('button', { name: 'Test board' })
    expect(board.getAttribute('aria-current')).toBe('page')
    expect(screen.getByRole('button', { name: 'Chats' }).hasAttribute('aria-current')).toBe(false)
    act(() => {
      $layoutTree.set(
        split('row', [
          group(['workspace'], { id: 'workspace-group' }),
          group(['session-tile:chat-one'], { id: 'chat-group' })
        ])
      )
      noteActiveTreeGroup('chat-group')
    })
    expect(board.hasAttribute('aria-current')).toBe(false)
    act(() => noteActiveTreeGroup('workspace-group'))
    expect(board.getAttribute('aria-current')).toBe('page')
    fireEvent.click(board)
    expect(onNavigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/board' }))
    act(dispose)
    expect(screen.queryByRole('button', { name: 'Test board' })).toBeNull()
  } finally {
    cleanup()
    dispose()
    setInterfaceMode(previousMode)
  }
})

it('right-clicking a rail destination opens no menu, not even the app-wide one', () => {
  const dispose = registry.register({
    area: SIDEBAR_NAV_AREA,
    id: 'plain:page',
    source: 'plugin:plain',
    data: { label: 'Plain', path: '/plain' }
  })

  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
  const previousBridge = desktopWindow.hermesDesktop

  desktopWindow.hermesDesktop = {
    openExternal: vi.fn().mockResolvedValue(undefined),
    writeClipboard: vi.fn().mockResolvedValue(true)
  } as unknown as Window['hermesDesktop']

  try {
    render(
      <MemoryRouter>
        <RootTooltipProvider>
          <AppContextMenu />
          <SimplifiedGlobalNav onNavigate={vi.fn()} />
        </RootTooltipProvider>
      </MemoryRouter>
    )

    for (const name of ['Plain', en.simplifiedAgents.library, en.simplifiedAgents.chats]) {
      const event = createEvent.contextMenu(screen.getByRole('button', { name }))

      fireEvent(screen.getByRole('button', { name }), event)
      expect(event.defaultPrevented).toBe(true)
    }

    expect($contextMenu.get()).toBeNull()
    expect(screen.queryByRole('menu')).toBeNull()
  } finally {
    cleanup()
    dispose()
    desktopWindow.hermesDesktop = previousBridge
  }
})

const railLabels = () =>
  [
    ...screen
      .getByRole('navigation')
      .querySelectorAll('[data-slot="rail-core"] button, [data-slot="rail-plugins"] button, .portal-rail-foot button')
  ].map(button => button.getAttribute('aria-label'))

it('applies nav preferences to the rail’s core destinations as classic does to its nav rows', () => {
  const dispose = registry.registerMany([
    { area: SIDEBAR_NAV_AREA, id: 'mgr:board', source: 'plugin:mgr', data: { label: 'Board', path: '/board' } },
    {
      area: SIDEBAR_NAV_PREFS_AREA,
      id: 'mgr:prefs',
      source: 'plugin:mgr',
      // `chat`, `profiles` and `settings` name no movable row: inert, like ids classic has no row for.
      data: { hide: ['cron', 'capabilities', 'chat', 'profiles', 'settings'], order: ['mgr:board', 'artifacts'] }
    }
  ])

  try {
    render(
      <MemoryRouter>
        <RootTooltipProvider>
          <SimplifiedGlobalNav onNavigate={vi.fn()} />
        </RootTooltipProvider>
      </MemoryRouter>
    )

    expect(railLabels()).toEqual([
      en.simplifiedAgents.chats,
      en.profiles.title,
      'Board',
      en.simplifiedAgents.library,
      // Connections and Hermes Market both host setup surfaces; Hermes Market is never hidden.
      'Connections',
      'Hermes Market',
      'Mail',
      en.commandCenter.settings
    ])
    act(dispose)
    expect(railLabels()).toEqual([
      en.simplifiedAgents.chats,
      en.profiles.title,
      'Connections',
      'Hermes Market',
      en.simplifiedAgents.library,
      'Mail',
      en.cron.title,
      en.commandCenter.settings
    ])
  } finally {
    cleanup()
    dispose()
  }
})

it('marks a plugin destination open on its nested routes, not on a sibling prefix', () => {
  const dispose = registry.register({
    area: SIDEBAR_NAV_AREA,
    id: 'nested:board',
    source: 'plugin:nested',
    data: { label: 'Board', path: '/board' }
  })

  try {
    for (const [path, open] of [
      ['/board/cards/42', true],
      ['/boardroom', false]
    ] as const) {
      render(
        <MemoryRouter initialEntries={[path]}>
          <RootTooltipProvider>
            <SimplifiedGlobalNav onNavigate={vi.fn()} />
          </RootTooltipProvider>
        </MemoryRouter>
      )
      expect(screen.getByRole('button', { name: 'Board' }).getAttribute('aria-current')).toBe(open ? 'page' : null)
      cleanup()
    }
  } finally {
    dispose()
  }
})

it('separates plugin destinations behind a horizontal divider and scrollable plugin group', () => {
  const mountNav = () =>
    render(
      <MemoryRouter initialEntries={['/']}>
        <RootTooltipProvider>
          <SimplifiedGlobalNav onNavigate={vi.fn()} />
        </RootTooltipProvider>
      </MemoryRouter>
    )

  // Without plugins: no plugin divider and no plugin scroll container.
  const initial = mountNav()
  expect(initial.container.querySelector("[data-slot='rail-divider']")).toBeNull()
  expect(initial.container.querySelector("[data-slot='rail-plugins']")).toBeNull()
  cleanup()

  const dispose = registry.registerMany([
    {
      area: SIDEBAR_NAV_AREA,
      id: 'p:board',
      source: 'plugin:p',
      data: { codicon: 'project', label: 'Board', path: '/board' }
    },
    {
      area: SIDEBAR_NAV_AREA,
      id: 'p:notes',
      source: 'plugin:p',
      data: { codicon: 'note', label: 'Notes', path: '/notes' }
    }
  ])

  try {
    const { container } = mountNav()
    const divider = container.querySelector<HTMLElement>("[data-slot='rail-divider']")!
    const core = container.querySelector<HTMLElement>("[data-slot='rail-core']")
    const plugins = container.querySelector<HTMLElement>("[data-slot='rail-plugins']")

    expect(core).toBeTruthy()
    expect(plugins).toBeTruthy()
    expect(within(core!).queryByRole('button', { name: 'Board' })).toBeNull()
    expect(
      within(plugins!)
        .getAllByRole('button')
        .map(b => b.getAttribute('aria-label'))
    ).toEqual(['Board', 'Notes'])
    expect(core!.compareDocumentPosition(divider) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(divider.compareDocumentPosition(plugins!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  } finally {
    cleanup()
    dispose()
  }
})

// ── Chats return: the chat you left, not the primary selection ───────────────

const BOARD_ROUTE = '/board'
const MAIN_OWNER = { connectionId: 'remote', profile: 'work' }
const MAIN_ROUTE = sessionRoute('main', MAIN_OWNER)

const boardContributions = () => [
  { area: ROUTES_AREA, id: 'return-board-route', data: { path: BOARD_ROUTE }, render: () => null },
  { area: SIDEBAR_NAV_AREA, id: 'return-board', source: 'plugin:return', data: { label: 'Board', path: BOARD_ROUTE } }
]

let goTo: ((to: string) => void) | null = null

/** HashRouter so the router state and Back/Forward are the window's own history, wired the way the
 *  shell wires them: every route change syncs the workspace, and POP replays session visits. */
function ReturnHarness() {
  const navigate = useNavigate()
  const { pathname, search, hash } = useLocation()

  goTo = navigate
  useEffect(() => syncWorkspaceRoute(pathname), [pathname])
  useSessionHistoryReplay(navigate)

  return (
    <>
      <SimplifiedGlobalNav onNavigate={item => item.route && navigateToWorkspacePage(navigate, item.route)} />
      <output data-testid="route">{pathname + search + hash}</output>
    </>
  )
}

const routeText = () => screen.getByTestId('route').textContent

/** Point the window at `route` before mounting HashRouter. */
function at(route: string) {
  window.history.replaceState(null, '', `#${route}`)
}

const section = (id: string) => {
  const tree = $layoutTree.get()

  return tree && findGroup(tree, id)
}

function resetChatReturn() {
  $activeGatewayProfile.set('default')
  $activeSessionId.set(null)
  $connection.set(null)
  $layoutTree.set(null)
  $primaryGatewayGeneration.set(0)
  $removedSessionIds.set(new Set())
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  _resetUserSessionOpenForTests()
  noteActiveTreeGroup(null)
}

function seedChat(tree: LayoutNode, tiles: SessionTile[] = []) {
  $activeSessionId.set('main-runtime')
  $selectedStoredSessionId.set('main')
  $sessionTiles.set(tiles)
  $layoutTree.set(tree)
}

const tileTab = (extra: Partial<SessionTile> = {}): SessionTile => ({
  runtimeId: 'ideation-runtime',
  storedSessionId: 'ideation',
  ...extra
})

const splitChat = (tile: SessionTile = tileTab()) =>
  split('row', [
    group(['workspace'], { id: 'primary' }),
    group([`session-tile:${tile.storedSessionId}`], { id: 'side' })
  ])

const stackedChat = () =>
  group(['workspace', 'session-tile:ideation'], { active: 'session-tile:ideation', id: 'main-zone' })

const mountReturn = () =>
  render(
    <HashRouter>
      <RootTooltipProvider>
        <ReturnHarness />
      </RootTooltipProvider>
    </HashRouter>
  )

beforeEach(resetChatReturn)

it('returns from a plugin page to the split tab it left, one entry, and replays it on Back and Forward', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(tileTab({ openedIn: 'conn:studio::default' })), [tileTab({ openedIn: 'conn:studio::default' })])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')

    const entries = window.history.length
    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    // The visit rides the return's own entry: Back must land on the page, not on a state-only copy.
    expect(window.history.length).toBe(entries + 1)
    expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toMatchObject({ sessionId: 'ideation' })
    expect($focusedStoredSessionId.get()).toBe('ideation')
    expect(section('side')?.active).toBe('session-tile:ideation')

    act(() => window.history.back())
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('main'))

    act(() => window.history.forward())
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('ideation'))
    expect(routeText()).toBe(MAIN_ROUTE)
  } finally {
    dispose()
  }
})

it('fronts a stacked tab in the main zone, not just its zone', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(stackedChat(), [tileTab()])
    noteActiveTreeGroup('main-zone')
    at(MAIN_ROUTE)
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(section('main-zone')?.active).toBe('workspace'))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect(section('main-zone')?.active).toBe('session-tile:ideation')
    expect($focusedStoredSessionId.get()).toBe('ideation')
  } finally {
    dispose()
  }
})

it('returns from a page opened by the palette or a plugin SDK call, with no rail press', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    act(() => {
      goTo?.(BOARD_ROUTE)
      syncWorkspaceRoute(BOARD_ROUTE)
    })
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('ideation')
  } finally {
    dispose()
  }
})

it('keeps the tab return through an overlay that never fronted the workspace', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()
    fireEvent.click(screen.getByRole('button', { name: en.commandCenter.settings }))
    await waitFor(() => expect(routeText()).toBe('/settings'))
    expect($focusedStoredSessionId.get()).toBe('ideation')

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('ideation')
  } finally {
    dispose()
  }
})

it('never restores a tab that was closed while the page was open', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    act(() => {
      $sessionTiles.set([])
      $layoutTree.set(split('row', [group(['workspace'], { id: 'primary' })]))
      noteActiveTreeGroup('primary')
    })

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
  } finally {
    dispose()
  }
})

it('never restores a tab whose deletion is pending', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))
    act(() => $removedSessionIds.set(new Set(['ideation'])))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
  } finally {
    dispose()
  }
})

it('drops the remembered tab when the sidebar picks main without moving the URL', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    act(() => openSession('main', goTo!, 'sidebar', { workspaceMode: 'sessions' }))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('main'))
    expect(routeText()).toBe(MAIN_ROUTE)

    act(() => {
      goTo?.(BOARD_ROUTE)
      syncWorkspaceRoute(BOARD_ROUTE)
    })
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
    expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toBeUndefined()
  } finally {
    dispose()
  }
})

it('drops the remembered tab when the user clicks back into the main chat', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    // Clicking the main chat changes the pane, not the route: the split tab is no longer the choice.
    act(() => noteActiveTreeGroup('primary'))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('main'))

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
    expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toBeUndefined()
  } finally {
    dispose()
  }
})

it('drops the remembered tab when main was clicked before a non-rail page visit', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    act(() => noteActiveTreeGroup('primary'))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('main'))

    act(() => goTo?.(BOARD_ROUTE))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
  } finally {
    dispose()
  }
})

it('keeps a re-selected split tab through a page visit', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    seedChat(splitChat(), [tileTab()])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    // Re-selecting the tab already in front moves neither pane nor route; only its open revision
    // moves, and that must not read as a different chat choice.
    act(() => openSession('ideation', goTo!, 'sidebar', { workspaceMode: 'sessions' }))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('ideation'))
    expect(routeText()).toBe(MAIN_ROUTE)

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('ideation')
  } finally {
    dispose()
  }
})

it('restores a cross-machine tab with an exact owner when the foreground machine changes', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    $connection.set({ connectionId: 'studio', mode: 'remote', profile: 'work' } as never)
    $activeGatewayProfile.set('work')
    seedChat(splitChat(tileTab({ ownerRoute: { connectionId: 'lab', profile: 'work' } })), [
      tileTab({ ownerRoute: { connectionId: 'lab', profile: 'work' } })
    ])
    noteActiveTreeGroup('side')
    at(sessionRoute('main', { connectionId: 'studio', profile: 'work' }))
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))

    // Same profile name, another machine: the ambient foreground moves, the tab's owner does not.
    act(() => $connection.set({ connectionId: 'orbit', mode: 'remote', profile: 'work' } as never))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect($focusedStoredSessionId.get()).toBe('ideation'))
    // The main URL is fenced against the backend change; the rail's own route is the fallback.
    expect(routeText()).toBe(sessionRoute('main'))
  } finally {
    dispose()
  }
})

it('rejects an ownerless replacement tab opened in another backend scope', async () => {
  const dispose = registry.registerMany(boardContributions())

  try {
    const opened = tileTab({ openedIn: 'conn:studio::default' })

    seedChat(splitChat(opened), [opened])
    noteActiveTreeGroup('side')
    at(MAIN_ROUTE)
    mountReturn()

    fireEvent.click(screen.getByRole('button', { name: 'Board' }))
    await waitFor(() => expect(routeText()).toBe(BOARD_ROUTE))
    act(() => $sessionTiles.set([{ ...opened, openedIn: 'conn:orbit::default' }]))

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    await waitFor(() => expect(routeText()).toBe(MAIN_ROUTE))
    expect($focusedStoredSessionId.get()).toBe('main')
  } finally {
    dispose()
  }
})
