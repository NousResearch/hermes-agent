import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { Link, MemoryRouter, Route, useLocation } from 'react-router'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { KeptChatRoutes } from '@/app/contrib/route-cover'
import { WorkspacePageHeaderHostContext } from '@/app/contrib/workspace-page-header'
import { $workspaceIsPage, syncWorkspaceRoute } from '@/app/routes'
import { $openSheet, closeOpenSheet } from '@/app/shell/shell-sheet'
import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import {
  $activeTreeGroup,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $newSessionTabAction,
  moveTreePane,
  registerPaneCloser
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { $simpleChatChipHosts } from '@/lib/simple-chat-chip-host'
import { setInterfaceMode } from '@/store/interface-mode'
import {
  $sidebarOpen,
  $sidebarWidth,
  CHAT_SIDEBAR_PANE_ID,
  setSidebarOpen,
  setSidebarWidth,
  SIDEBAR_DEFAULT_WIDTH
} from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $previewTabs, closeRightRail, newBrowserTab } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles, discardSessionTile } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { $tabStripDefault, setTabStripDefault } from '@/store/tabstrip-prefs'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { $widthClass } from './breakpoints'
import { PageStickyBar } from './page-header'
import { usePortalZoneHeader } from './portal-conversation-header'
import { $portalConversationZones, classifyPortalZone, isPortalZoneStripless } from './portal-zone-stripless'

// The contrib controller installs this at boot; TreeGroup alone draws only the shared strip.
beforeAll(() => provideZoneHeader(usePortalZoneHeader))

const panes = () => {
  const disposers = [
    registry.register({
      area: 'panes',
      id: 'workspace',
      title: 'My chat',
      data: { placement: 'main' },
      render: () => null
    }),
    registry.register({ area: 'panes', id: 'test-tool', title: 'Tool', data: { placement: 'main' }, render: () => null })
  ]

  return () => act(() => disposers.forEach(dispose => dispose()))
}

afterEach(() => {
  cleanup()
  $connection.set(null)
  $newSessionTabAction.set(null)
  $widthClass.set('wide')
  $narrowViewport.set(false)
  $workspaceIsPage.set(false)
  closeOpenSheet()
  $shellChoice.set(null)
  setInterfaceMode('advanced')
  delete globalThis.document.documentElement.dataset.hermesDesktopHost
})

function renderZone(node = group(['workspace'], { id: 'main' })) {
  stubMenuDomApis()
  stubResizeObserver()

  return render(
    <MemoryRouter>
      <TreeGroup node={node} parentAxis="column" topEdge />
    </MemoryRouter>
  )
}

const header = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-panel-header]')

it('Engineer mode: the chat bar is a 48px in-flow row with the chat tab strip, a + that opens a chat tab, and top-right controls', () => {
  const dispose = panes()
  const openTab = vi.fn()
  $shellChoice.set(true)
  setInterfaceMode('advanced')
  $newSessionTabAction.set(openTab)

  try {
    const { container } = renderZone()

    expect(header(container)).not.toBeNull()
    // The lone chat tab now lives in the bar (the band pill is gone).
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    // The bar's "+" mints another chat tab (the strip's own action, openNewSessionTab).
    const newTab = screen.getByRole('button', { name: /New (chat|session) tab/ })
    fireEvent.click(newTab)
    expect(openTab).toHaveBeenCalledTimes(1)

    // The strip is window-drag chrome (tabs and tools carve themselves out); the tablist keeps
    // inheriting that region so the bar's empty space, gaps and vertical padding move the window.
    const strip = container.querySelector<HTMLElement>('[data-zone-tabstrip]')!
    expect(strip.getAttribute('data-window-drag')).toBe('')
    expect(strip.style.cursor).toBe('')
    expect(screen.getByRole('tablist').className).not.toContain('[-webkit-app-region:no-drag]')
  } finally {
    dispose()
  }
})

it('reserves a fixed window-drag handle between the tab strip and the bar tools', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  try {
    const { container } = renderZone()
    const bar = header(container)!
    const handle = bar.querySelector<HTMLElement>('[data-window-drag-handle="portal"]')
    const strip = container.querySelector<HTMLElement>('[data-zone-tabstrip]')!
    const tools = container.querySelector<HTMLElement>('[data-slot="portal-chat-bar-tools"]')!

    // Classic's 48px square lives in the header; Portal replaces it with a CSS-sized reserve the
    // container query can drop, so a narrow panel no longer overflows.
    expect(handle).not.toBeNull()
    expect(handle!.closest('[role="tablist"]')).toBeNull()
    expect(handle!.style.minWidth).toBe('')
    expect(handle!.className).toContain('portal-header-drag-handle')
    expect(handle!.className).toContain('[-webkit-app-region:drag]')
    expect(bar.querySelectorAll('[data-window-drag-handle="portal"]')).toHaveLength(1)

    // The bar is the drag band and the handle sits between its tabs and its controls; both keep
    // their own carve-out, so the pointer still gets the tab and button on click and drag.
    expect(bar.getAttribute('data-window-drag')).toBe('')
    expect(bar.className).toContain('[-webkit-app-region:drag]')
    expect(strip.getAttribute('data-window-drag')).toBe('')
    expect(strip.className).toContain('[-webkit-app-region:drag]')
    expect(tools).not.toBeNull()
    expect(screen.getByRole('tab', { name: /My chat/ }).className).toContain('[-webkit-app-region:no-drag]')
    expect(strip.compareDocumentPosition(handle!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(handle!.compareDocumentPosition(tools!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  } finally {
    dispose()
  }
})

it('puts a side panel\'s drag reserve before its trailing + and ⋯', () => {
  const dispose = panes()
  const disposeOverview = registry.register({
    area: 'panes',
    data: { placement: 'right' },
    id: OVERVIEW_PANE_ID,
    render: () => null,
    title: 'Overview'
  })
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  const side = group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), side]))

  try {
    const { container } = renderZone(side)
    const bar = container.querySelector<HTMLElement>('[data-panel-header]')!
    const handles = bar.querySelectorAll<HTMLElement>('[data-window-drag-handle="portal"]')
    const strip = container.querySelector<HTMLElement>('[data-zone-tabstrip]')!
    const tools = container.querySelector<HTMLElement>('[data-slot="portal-panel-tools"]')!

    // The square is a strip slot, outside the scroller, and it must come BEFORE the panel's buttons:
    // a reserve after them left a dead 48px hole at the bar's trailing edge.
    expect(handles).toHaveLength(1)
    expect(handles[0]!.closest('[role="tablist"]')).toBeNull()
    expect(strip.contains(handles[0]!)).toBe(true)
    expect(handles[0]!.compareDocumentPosition(tools) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(tools!.compareDocumentPosition(handles[0]!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeFalsy()
    expect(container.querySelector('[data-slot="portal-panel-add-tool"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-panel-more-tool"]')).not.toBeNull()
  } finally {
    $layoutTree.set(null)
    disposeOverview()
    dispose()
  }
})

it('Classic mode renders no Portal drag reserve', () => {
  const dispose = panes()
  $shellChoice.set(false)
  setInterfaceMode('advanced')

  try {
    const { container } = renderZone()

    expect(container.querySelector('[data-window-drag-handle="portal"]')).toBeNull()
  } finally {
    dispose()
  }
})

it('Simple mode: hides the 48px chat bar and keeps only the floating right-sidebar toggle', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container, unmount } = renderZone()

    expect(header(container)).toBeNull()
    expect(screen.queryByRole('tab', { name: /My chat/ })).toBeNull()
    expect(container.querySelector('[data-window-drag-handle="portal"]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()

    // The floating band is the window's drag strip; its chip and toggles stay interactive.
    const wrap = container.querySelector<HTMLElement>('[data-slot="portal-simple-panel-toggle"]')!
    expect(wrap.getAttribute('data-window-drag')).toBe('')
    expect(
      wrap.querySelector<HTMLElement>('[data-slot="portal-simple-chip-host"]')!.className
    ).toContain('[-webkit-app-region:no-drag]')
    for (const toggle of wrap.querySelectorAll('.portal-simple-panel-toggle')) {
      expect(toggle.className).toContain('[-webkit-app-region:no-drag]')
    }

    // The band publishes its chip slot for as long as it is up: that is how the chat chip docks.
    const slot = wrap.querySelector<HTMLElement>('[data-slot="portal-simple-chip-host"]')!
    expect($simpleChatChipHosts.get()[slot.id]).toBe(slot)
    unmount()
    expect($simpleChatChipHosts.get()[slot.id]).toBeUndefined()
  } finally {
    dispose()
  }
})

it('Simple mode at wide widths keeps its own Hide chats toggle beside the right-sidebar toggle', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')
  act(() => setSidebarOpen(true))

  try {
    const { container } = renderZone()

    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    const chats = screen.getByRole('button', { name: en.simplifiedAgents.hideChats })
    expect(chats.getAttribute('data-slot')).toBe('portal-simple-chats-toggle')
    expect(chats.getAttribute('aria-expanded')).toBe('true')
  } finally {
    dispose()
  }
})

it('Simple mode below wide: the chats toggle opens the left sheet (HADESK-318, HADESK-602)', () => {
  const dispose = panes()
  $shellChoice.set(true)
  $widthClass.set('medium')
  setInterfaceMode('simple')
  const reveals: Array<{ id: string; mode?: string }> = []
  const onReveal = (event: Event) => reveals.push((event as CustomEvent<{ id: string; mode?: string }>).detail)
  window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)

  try {
    const { container } = renderZone()
    const nav = container.querySelector<HTMLButtonElement>('[data-slot="portal-simple-chats-toggle"]')

    expect(nav).not.toBeNull()
    expect(nav?.getAttribute('aria-label')).toBe(en.simplifiedAgents.showChats)
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()

    fireEvent.click(nav!)
    expect(reveals).toEqual([{ id: CHAT_SIDEBAR_PANE_ID, mode: 'open' }])
  } finally {
    window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)
    dispose()
  }
})

it('Simple mode at compact leads with the one navigation button before the chat identity chip', () => {
  const dispose = panes()
  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  setInterfaceMode('simple')
  act(() => $narrowOverlayPaneIds.set(new Set()))

  try {
    const { container } = renderZone()
    const band = container.querySelector<HTMLElement>('[data-slot="portal-simple-panel-toggle"]')!
    const nav = band.querySelector<HTMLButtonElement>('[data-slot="compact-nav-toggle"]')!
    const chip = band.querySelector<HTMLElement>('[data-slot="portal-simple-chip-host"]')!

    // One trigger, before the identity chip, and no second pill-style toggle beside it.
    expect(band.querySelectorAll('[data-slot="compact-nav-toggle"]')).toHaveLength(1)
    expect(nav).not.toBeNull()
    expect(nav.getAttribute('aria-label')).toBe(en.simplifiedAgents.showChats)
    expect(nav.getAttribute('aria-expanded')).toBe('false')
    expect(nav.compareDocumentPosition(chip) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(band.querySelector('[data-slot="portal-simple-chats-toggle"]')).toBeNull()

    act(() => $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID])))
    expect(nav.getAttribute('aria-label')).toBe(en.simplifiedAgents.hideChats)
    expect(nav.getAttribute('aria-expanded')).toBe('true')
  } finally {
    act(() => $narrowOverlayPaneIds.set(new Set()))
    dispose()
  }
})

it('Advanced mode keeps the chats toggle in the conversation header and restores the docked width', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('advanced')
  act(() => {
    setSidebarOpen(true)
    setSidebarWidth(300)
  })

  try {
    renderZone()
    const hide = screen.getByRole('button', { name: en.simplifiedAgents.hideChats })
    expect(hide.getAttribute('aria-expanded')).toBe('true')
    expect(hide.getAttribute('data-slot')).toBe('portal-chats-toggle')

    fireEvent.click(hide)
    expect($sidebarOpen.get()).toBe(false)
    const show = screen.getByRole('button', { name: en.simplifiedAgents.showChats })
    expect(show.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(show)
    expect($sidebarOpen.get()).toBe(true)
    expect($sidebarWidth.get()).toBe(300)
    expect(screen.queryAllByRole('button', { name: en.simplifiedAgents.hideChats })).toHaveLength(1)
  } finally {
    act(() => {
      setSidebarOpen(true)
      setSidebarWidth(SIDEBAR_DEFAULT_WIDTH)
    })
    dispose()
  }
})

it('below wide the chat bar reuses its one chats sheet control, never two', () => {
  const dispose = panes()
  $shellChoice.set(true)
  $widthClass.set('medium')
  setInterfaceMode('advanced')
  act(() => $narrowOverlayPaneIds.set(new Set()))

  try {
    const { container } = renderZone()
    expect(container.querySelectorAll('[data-slot="portal-chats-toggle"]')).toHaveLength(1)
    const show = screen.getByRole('button', { name: en.simplifiedAgents.showChats })
    expect(show.getAttribute('aria-expanded')).toBe('false')

    act(() => $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID])))
    const hide = screen.getByRole('button', { name: en.simplifiedAgents.hideChats })
    expect(hide.getAttribute('aria-expanded')).toBe('true')
    expect(container.querySelectorAll('[data-slot="portal-chats-toggle"]')).toHaveLength(1)
  } finally {
    act(() => $narrowOverlayPaneIds.set(new Set()))
    dispose()
  }
})

it('a second side-panel tab opens its own tab row in Simple mode', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    // A tool zone (not a chat column): its strip is the side panel's own tab row.
    const { container } = renderZone(group(['test-tool', 'workspace'], { id: 'tools', active: 'test-tool' }))

    expect(header(container)).not.toBeNull()
    expect(screen.getByRole('tab', { name: /Tool/ })).toBeTruthy()
  } finally {
    dispose()
  }
})

it('switches between Simple and Engineer bar controls without remounting the zone', () => {
  const dispose = panes()
  $shellChoice.set(true)

  try {
    renderZone()
    act(() => setInterfaceMode('simple'))
    expect(window.document.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(window.document.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    act(() => setInterfaceMode('advanced'))
    expect(window.document.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(window.document.querySelector('[data-slot="portal-side-panel-toggle"]')).not.toBeNull()
  } finally {
    dispose()
  }
})

it('keeps a visible chat switcher in Simple mode for stacked group chat tabs and restores the 48px bar in Engineer mode', () => {
  const groupPaneId = 'plugin-workspace:hermes-bots:group:design-team'
  const dispose = panes()
  const disposeGroup = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: groupPaneId,
    render: () => <div data-testid="group-room" />,
    title: 'Design Team'
  })
  $shellChoice.set(true)

  try {
    act(() => setInterfaceMode('simple'))
    const { container, rerender } = renderZone(group(['workspace', groupPaneId], { active: groupPaneId, id: 'main' }))

    // Two tabs are stacked in the chat column: the narrow strip is the only way to switch
    // between them or close the active one, so it stays even in the chat's Simple layout.
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(screen.getByRole('tab', { name: /Design Team/ })).toBeTruthy()
    expect(header(container)).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-side-panel-toggle"]')).not.toBeNull()

    act(() => setInterfaceMode('advanced'))
    rerender(
      <MemoryRouter>
        <TreeGroup node={group(['workspace', groupPaneId], { active: groupPaneId, id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    expect(header(container)).not.toBeNull()
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
  } finally {
    disposeGroup()
    dispose()
  }
})

it('keeps a visible chat switcher in Simple mode for stacked session tabs and restores the 48px bar in Engineer mode', () => {
  const dispose = panes()
  const disposeSession = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'session-tile:one',
    render: () => <div data-testid="second-chat" />,
    title: 'Second chat'
  })
  $shellChoice.set(true)

  try {
    act(() => setInterfaceMode('simple'))
    const { container, rerender } = renderZone(
      group(['workspace', 'session-tile:one'], { active: 'session-tile:one', id: 'main' })
    )

    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(screen.getByRole('tab', { name: /Second chat/ })).toBeTruthy()
    expect(header(container)).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-side-panel-toggle"]')).not.toBeNull()

    act(() => setInterfaceMode('advanced'))
    rerender(
      <MemoryRouter>
        <TreeGroup
          node={group(['workspace', 'session-tile:one'], { active: 'session-tile:one', id: 'main' })}
          parentAxis="column"
          topEdge
        />
      </MemoryRouter>
    )
    expect(header(container)).not.toBeNull()
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
  } finally {
    disposeSession()
    dispose()
  }
})

it('Engineer mode at compact: leading left Menu button replaces trailing sidebar button and prunes Layout editor (HADESK-367)', () => {
  const dispose = panes()
  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  setInterfaceMode('advanced')
  const reveals: Array<{ id: string; mode?: string }> = []
  const onReveal = (event: Event) => reveals.push((event as CustomEvent<{ id: string; mode?: string }>).detail)
  window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)

  try {
    const { container } = renderZone()
    const bar = header(container)!
    const leading = bar.querySelector<HTMLButtonElement>('[data-slot="compact-nav-toggle"]')
    const strip = bar.querySelector('[data-zone-tabstrip]')
    const tools = bar.querySelector('[data-slot="portal-chat-bar-tools"]')

    expect(leading).not.toBeNull()
    expect(leading?.getAttribute('aria-label')).toBe(en.simplifiedAgents.showChats)
    expect(leading?.getAttribute('aria-expanded')).toBe('false')
    expect(strip).not.toBeNull()
    expect(tools).not.toBeNull()
    // Leading Menu takes the sheet footer: compact keeps no trailing chats toggle.
    expect(leading!.compareDocumentPosition(strip!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(tools?.querySelector('[data-slot="portal-chats-toggle"]')).toBeNull()

    fireEvent.click(leading!)
    expect(reveals).toEqual([{ id: CHAT_SIDEBAR_PANE_ID, mode: 'open' }])

    // The open chats sheet names the same control Hide chats, with a real expanded state on the
    // native window too (no browser-host-only `expanded` to fall back to).
    act(() => $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID])))
    expect(leading?.getAttribute('aria-label')).toBe(en.simplifiedAgents.hideChats)
    expect(leading?.getAttribute('aria-expanded')).toBe('true')
    act(() => $narrowOverlayPaneIds.set(new Set()))

    // Compact View menu hides desktop-only Layout editor.
    const viewTrigger = screen.getByRole('button', { name: en.keybinds.categories.view })
    fireEvent.pointerDown(viewTrigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    expect(screen.getByRole('menuitem', { name: en.rightSidebar.aria })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: en.titlebar.layoutEditor })).toBeNull()

    // Crossing back to medium restores the trailing chats toggle and removes leading compact Menu.
    act(() => $widthClass.set('medium'))
    expect(bar.querySelector('[data-slot="compact-nav-toggle"]')).toBeNull()
    expect(bar.querySelector('[data-slot="portal-chat-bar-tools"] [data-slot="portal-chats-toggle"]')).not.toBeNull()
  } finally {
    window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)
    dispose()
  }
})

function PageVisit() {
  const { pathname } = useLocation()

  useLayoutEffect(() => syncWorkspaceRoute(pathname), [pathname])

  return <output data-testid="address">{pathname}</output>
}

it.each(['workspace', 'session-tile:second'])('Always: a page leaves the strip available to return to %s', async target => {
  const previous = $tabStripDefault.get()
  const tree = $layoutTree.get()
  const selected = $selectedStoredSessionId.get()
  const tiles = $sessionTiles.get()
  const ids = ['workspace', 'session-tile:second']
  const node = group(ids, { id: 'main' })
  const dispose = registry.registerMany([
    {
      area: 'panes',
      data: {
        get headerContent() {
          return $workspaceIsPage.get() ? () => <button>Board</button> : undefined
        },
        get headerVeto() {
          return $workspaceIsPage.get()
        },
        placement: 'main'
      },
      id: 'workspace',
      title: 'First',
      render: () => (
        <KeptChatRoutes
          chat={<Route element={<textarea aria-label="Draft" />} path="/:sessionId" />}
          pages={<Route element={<p>Library</p>} path="/artifacts" />}
        />
      )
    },
    { area: 'panes', id: ids[1], title: 'Second', data: { placement: 'main' }, render: () => null }
  ])

  try {
    stubMenuDomApis()
    stubResizeObserver()
    $shellChoice.set(true)
    setTabStripDefault('always')
    $selectedStoredSessionId.set('first')
    $sessionTiles.set([{ storedSessionId: 'second', runtimeId: 'runtime' }])
    $layoutTree.set(node)
    render(
      <MemoryRouter initialEntries={['/first']}>
        <PageVisit />
        <Link to="/artifacts">Open page</Link>
        <LayoutTreeRoot titlebar />
      </MemoryRouter>
    )
    const order = () => screen.getAllByRole('tab').map(tab => tab.dataset.treeTab)

    expect(order()).toEqual(ids)
    fireEvent.change(screen.getByLabelText('Draft'), { target: { value: 'Unsent' } })
    fireEvent.click(screen.getByText('Open page'))
    expect(await screen.findByText('Library')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Board' })).toBeTruthy()
    const tabs = screen.getAllByRole('tab')

    expect(tabs.map(tab => tab.dataset.treeTab)).toEqual(ids)
    expect(tabs.every(tab => tab.getAttribute('aria-selected') === 'false' && tab.dataset.active !== 'true')).toBe(true)
    const tab = tabs[ids.indexOf(target)]

    fireEvent.pointerDown(tab, { button: 0, pointerId: 1 })
    fireEvent.pointerUp(tab, { button: 0, pointerId: 1 })
    expect(screen.getByTestId('address').textContent).toBe('/first')
    expect(findGroupOfPane($layoutTree.get()!, 'workspace')).toMatchObject({ active: target, panes: ids })
    expect(order()).toEqual(ids)
    expect(screen.queryByRole('button', { name: 'Board' })).toBeNull()
    expect(screen.getByDisplayValue('Unsent')).toBeTruthy()
  } finally {
    cleanup()
    dispose()
    $sessionTiles.set(tiles)
    $selectedStoredSessionId.set(selected)
    $layoutTree.set(tree)
    setTabStripDefault(previous)
  }
})

it.each([true, false])('Always on a single workspace page respects the shell (Portal: %s)', portal => {
  const previous = $tabStripDefault.get()
  const dispose = registry.register({
    area: 'panes', id: 'workspace', title: 'First', data: { headerVeto: true, placement: 'main' }, render: () => null
  })

  try {
    $shellChoice.set(portal)
    $workspaceIsPage.set(true)
    setTabStripDefault('auto')
    renderZone()
    expect(screen.queryByRole('tab')).toBeNull()
    act(() => setTabStripDefault('always'))
    expect(Boolean(screen.queryByRole('tab'))).toBe(portal)
  } finally {
    cleanup()
    dispose()
    setTabStripDefault(previous)
  }
})

it('every compact workspace page opens with one navigation row, with or without PageStickyBar (HADESK-367, HADESK-999)', () => {
  const disposeKanban = registry.register({
    area: 'panes',
    data: {
      headerContent: () => <div data-testid="kanban-switcher">Board</div>,
      headerVeto: true,
      placement: 'main'
    },
    id: 'workspace',
    render: () => <div data-testid="kanban-body" />,
    title: 'Kanban'
  })

  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  $workspaceIsPage.set(true)
  setInterfaceMode('simple')

  try {
    const { container, rerender } = render(
      <MemoryRouter initialEntries={['/kanban']}>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    const bar = header(container)!
    const toggle = bar.querySelector<HTMLButtonElement>('[data-slot="compact-nav-toggle"]')
    const pageHdr = bar.querySelector('[data-panel-page-header]')

    expect(toggle).not.toBeNull()
    expect(pageHdr).not.toBeNull()
    expect(toggle!.compareDocumentPosition(pageHdr!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    fireEvent.click(toggle!)
    expect($openSheet.get()).toBe('nav')

    // A workspace page that scrolls its own title does not add a second trigger: the zone row is it.
    rerender(
      <MemoryRouter initialEntries={['/capabilities']}>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="column" topEdge />
        <WorkspacePageHeaderHostContext.Provider value={true}>
          <PageStickyBar title="Capabilities" />
        </WorkspacePageHeaderHostContext.Provider>
      </MemoryRouter>
    )
    expect(container.querySelectorAll('[data-slot="compact-nav-toggle"]')).toHaveLength(1)
    expect(container.querySelector('[data-slot="page-nav-toggle"]')).toBeNull()

    // Medium and wide widths keep the rail and never draw a compact row.
    rerender(
      <MemoryRouter initialEntries={['/kanban']}>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    act(() => {
      $widthClass.set('wide')
      $narrowViewport.set(false)
    })
    expect(container.querySelector('[data-slot="compact-nav-toggle"]')).toBeNull()
  } finally {
    act(() => disposeKanban())
  }
})

it('a route tile kept mounted behind the workspace leaves the active page its compact navigation row (HADESK-367)', () => {
  const disposers = [
    registry.register({
      area: 'panes',
      data: { headerVeto: true, placement: 'main' },
      id: 'workspace',
      render: () => <div data-testid="kanban-body" />,
      title: 'Kanban'
    }),
    // Route tiles render their page outside WorkspacePageHeaderHostContext (route-tile.tsx).
    registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'route-tile:/capabilities',
      render: () => <PageStickyBar title="Capabilities" />,
      title: 'Capabilities'
    })
  ]

  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  $workspaceIsPage.set(true)

  const zone = (active: string) => (
    <MemoryRouter initialEntries={['/kanban']}>
      <TreeGroup
        node={group(['workspace', 'route-tile:/capabilities'], { active, id: 'main' })}
        parentAxis="column"
        topEdge
      />
    </MemoryRouter>
  )

  try {
    // Visiting the tile once keeps it mounted (hidden) in the zone after the workspace is active again.
    const { container, rerender } = render(zone('route-tile:/capabilities'))

    rerender(zone('workspace'))

    expect(container.querySelector('[data-slot="page-sticky-bar"]')).not.toBeNull()
    expect(container.querySelectorAll('[data-slot="compact-nav-toggle"]')).toHaveLength(1)
  } finally {
    act(() => disposers.forEach(dispose => dispose()))
  }
})

it('compact workspace pages with neither headerContent nor PageStickyBar still render a leading Menu toggle (HADESK-367)', () => {
  const disposePluginPage = registry.register({
    area: 'panes',
    data: { headerVeto: true, placement: 'main' },
    id: 'workspace',
    render: () => <div data-testid="plugin-page" />,
    title: 'Plugin Page'
  })

  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  $workspaceIsPage.set(true)

  try {
    const { container } = render(
      <MemoryRouter initialEntries={['/custom-plugin']}>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    const toggle = container.querySelector<HTMLButtonElement>('[data-slot="compact-nav-toggle"]')

    expect(toggle).not.toBeNull()
    fireEvent.click(toggle!)
    expect($openSheet.get()).toBe('nav')
  } finally {
    act(() => disposePluginPage())
  }
})

it('Portal CompactTabPicker hides the count for 1 tab and shows a concise count badge for multiple tabs (HADESK-367)', () => {
  const disposers = [
    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'workspace', render: () => null, title: 'Primary chat' }),
    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'session-tile:two', render: () => null, title: 'Second chat' })
  ]
  const origMatchMedia = window.matchMedia

  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
  window.matchMedia = (() => ({ addEventListener: () => {}, matches: true, removeEventListener: () => {} })) as unknown as typeof window.matchMedia
  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  setInterfaceMode('advanced')

  try {
    const { container, rerender } = renderZone(group(['workspace'], { id: 'main' }))
    const singlePicker = container.querySelector<HTMLButtonElement>('[data-slot="compact-tab-picker"]')!

    expect(singlePicker).not.toBeNull()
    expect(singlePicker.textContent).not.toContain('1 tab')

    rerender(
      <MemoryRouter>
        <TreeGroup node={group(['workspace', 'session-tile:two'], { active: 'workspace', id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    const multiPicker = container.querySelector<HTMLButtonElement>('[data-slot="compact-tab-picker"]')!
    const badge = multiPicker.querySelector('[data-slot="compact-tab-count"]')

    expect(badge?.textContent).toBe('2')
    expect(multiPicker.getAttribute('aria-labelledby')).toBeTruthy()
  } finally {
    window.matchMedia = origMatchMedia
    act(() => disposers.forEach(dispose => dispose()))
  }
})

it('Portal CompactTabPicker keeps the full "1 tab" count once a touch window crosses to medium (HADESK-367)', () => {
  const dispose = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'workspace',
    render: () => null,
    title: 'Primary chat'
  })

  const origMatchMedia = window.matchMedia

  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
  window.matchMedia = (() => ({ addEventListener: () => {}, matches: true, removeEventListener: () => {} })) as unknown as typeof window.matchMedia
  $shellChoice.set(true)
  $widthClass.set('compact')
  $narrowViewport.set(true)
  setInterfaceMode('advanced')

  try {
    const { container } = renderZone(group(['workspace'], { id: 'main' }))
    const picker = () => container.querySelector<HTMLButtonElement>('[data-slot="compact-tab-picker"]')

    expect(picker()).not.toBeNull()
    expect(picker()?.textContent).not.toContain(en.zones.tabCount(1))

    // Portal stays narrow (and keeps the picker) through 1023px; medium keeps the shared count.
    act(() => $widthClass.set('medium'))
    expect(picker()).not.toBeNull()
    expect(picker()?.textContent).toContain(en.zones.tabCount(1))
    expect(picker()?.querySelector('[data-slot="compact-tab-count"]')).toBeNull()
  } finally {
    window.matchMedia = origMatchMedia
    act(() => dispose())
  }
})

it('Classic CompactTabPicker keeps its "N tabs" count at compact touch widths (HADESK-367)', () => {
  const disposers = [
    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'workspace', render: () => null, title: 'Primary chat' }),
    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'session-tile:two', render: () => null, title: 'Second chat' })
  ]

  const origMatchMedia = window.matchMedia

  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
  window.matchMedia = (() => ({ addEventListener: () => {}, matches: true, removeEventListener: () => {} })) as unknown as typeof window.matchMedia
  $shellChoice.set(false)
  $widthClass.set('compact')
  $narrowViewport.set(true)

  try {
    const { container } = renderZone(group(['workspace', 'session-tile:two'], { active: 'workspace', id: 'main' }))
    const picker = container.querySelector<HTMLButtonElement>('[data-slot="compact-tab-picker"]')

    expect(picker).not.toBeNull()
    expect(picker?.textContent).toContain(en.zones.tabCount(2))
    expect(picker?.querySelector('[data-slot="compact-tab-count"]')).toBeNull()
  } finally {
    window.matchMedia = origMatchMedia
    act(() => disposers.forEach(dispose => dispose()))
  }
})

// The side panel's strip follows its content in the redesign, never the zone's strip mode, so the
// body menu of a lone Overview has no strip toggle or disabled close rows to offer.
it('a lone Simple-mode Overview body menu offers no strip toggle or dead close rows', () => {
  const dispose = registry.register({
    area: 'panes',
    data: { uncloseable: true },
    id: OVERVIEW_PANE_ID,
    render: () => <div>Overview</div>,
    title: 'Overview'
  })
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container } = renderZone(group([OVERVIEW_PANE_ID], { id: 'side' }))

    expect(container.querySelector('[data-zone-tabstrip]')).toBeNull()
    fireEvent.contextMenu(container.querySelector('[data-zone-body="side"] .relative.min-h-0')!, { button: 2 })

    const rows = screen.getAllByRole('menuitem')

    expect(rows.some(row => /^(show|hide) tabs/i.test(row.textContent?.trim() ?? ''))).toBe(false)
    expect(rows.filter(row => row.hasAttribute('data-disabled')).map(row => row.textContent?.trim())).toEqual([])
  } finally {
    act(() => dispose())
  }
})

it('does not append a duplicate WCO flex spacer beside Engineer controls on Windows/Linux (HADESK-401)', () => {
  const dispose = panes()
  const disposeOverview = registry.register({
    area: 'panes',
    data: { uncloseable: true },
    id: OVERVIEW_PANE_ID,
    render: () => <div>Overview</div>,
    title: 'Overview'
  })

  $shellChoice.set(true)
  setInterfaceMode('advanced')
  $connection.set({
    isFullscreen: false,
    nativeChrome: { end: 138, start: 0, top: 60 },
    nativeOverlayWidth: 138,
    windowButtonPosition: null
  } as HermesConnection)

  stubMenuDomApis()
  stubResizeObserver()

  try {
    // Right panel closed: workspace touches window top + end, relying solely on CSS --window-controls-right padding.
    const { container, rerender } = render(
      <MemoryRouter>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="row" rightEdge topEdge />
      </MemoryRouter>
    )
    const zone = container.querySelector<HTMLElement>('[data-tree-group="main"]')!
    const bar = header(container)!
    const tools = bar.querySelector<HTMLElement>('[data-slot="portal-chat-bar-tools"]')!

    expect(zone.dataset.windowTop).toBe('true')
    expect(zone.dataset.windowEnd).toBe('true')
    expect(bar.lastElementChild).toBe(tools)
    // Only the fixed drag handle is aria-hidden in the bar: no WCO reservation spacer (HADESK-401).
    expect(bar.querySelector('div[aria-hidden="true"]:not([data-window-drag-handle])')).toBeNull()

    // Right panel open: workspace drops data-window-end; tools remain last child of header.
    rerender(
      <MemoryRouter>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="row" rightEdge={false} topEdge />
      </MemoryRouter>
    )
    expect(zone.dataset.windowEnd).toBeUndefined()
    expect(bar.lastElementChild).toBe(tools)

    // Open side panel touches window end and must not double-offset its header either.
    rerender(
      <MemoryRouter>
        <TreeGroup node={group([OVERVIEW_PANE_ID, 'test-tool'], { active: OVERVIEW_PANE_ID, id: 'side' })} parentAxis="row" rightEdge topEdge />
      </MemoryRouter>
    )
    const sideZone = container.querySelector<HTMLElement>('[data-tree-group="side"]')!
    const sideBar = header(container)!

    expect(sideZone.dataset.windowTop).toBe('true')
    expect(sideZone.dataset.windowEnd).toBe('true')
    expect(sideBar.querySelector(':scope > div[aria-hidden="true"]:not([data-window-drag-handle])')).toBeNull()
  } finally {
    act(() => disposeOverview())
    dispose()
  }
})

it('marks Simple mode chat zone with data-window-end only when it touches the right edge (HADESK-401)', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')
  stubMenuDomApis()
  stubResizeObserver()

  try {
    const { container, rerender } = render(
      <MemoryRouter>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="row" rightEdge topEdge />
      </MemoryRouter>
    )
    const zone = container.querySelector<HTMLElement>('[data-tree-group="main"]')!
    const wrap = container.querySelector<HTMLElement>('[data-slot="portal-simple-panel-toggle"]')!

    expect(zone.dataset.windowTop).toBe('true')
    expect(zone.dataset.windowEnd).toBe('true')
    expect(wrap.parentElement).toBe(zone)

    rerender(
      <MemoryRouter>
        <TreeGroup node={group(['workspace'], { id: 'main' })} parentAxis="row" rightEdge={false} topEdge />
      </MemoryRouter>
    )
    expect(zone.dataset.windowTop).toBe('true')
    expect(zone.dataset.windowEnd).toBeUndefined()
    expect(wrap.parentElement).toBe(zone)
  } finally {
    dispose()
  }
})

it('updates a mounted non-fixed zone strip live when tabStripDefault changes', () => {
  const dispose = panes()
  const disposeSecond = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'test-tool-2',
    render: () => null,
    title: 'Tool 2'
  })
  const originalDefault = $tabStripDefault.get()
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  try {
    act(() => setTabStripDefault('auto'))
    const { container } = renderZone(group(['test-tool', 'test-tool-2'], { active: 'test-tool', id: 'dock' }))

    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()

    act(() => setTabStripDefault('never'))
    expect(container.querySelector('[data-zone-tabstrip]')).toBeNull()

    act(() => setTabStripDefault('always'))
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
  } finally {
    act(() => setTabStripDefault(originalDefault))
    act(() => disposeSecond())
    dispose()
  }
})

it('does not attach right-sidebar controls to a dedicated bottom-row terminal zone (HADESK-461)', () => {
  const dispose = panes()
  const disposeTools = registry.registerMany([
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' },
    { area: 'panes', data: { placement: 'bottom' }, id: 'terminal', render: () => null, title: 'Terminal' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  const rightGroup = group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  const bottomGroup = group(['terminal'], { active: 'terminal', id: 'grp-bottom-terminal' })
  $layoutTree.set(
    split('column', [
      split('row', [group(['sessions'], { id: 'grp-sessions' }), group(['workspace'], { id: 'grp-main' }), rightGroup]),
      bottomGroup
    ])
  )

  try {
    const bottom = renderZone(bottomGroup)
    expect(bottom.container.querySelector('[data-slot="portal-panel-add-tool"]')).toBeNull()
    expect(bottom.container.querySelector('[data-slot="portal-panel-more-tool"]')).toBeNull()
    bottom.unmount()

    const right = renderZone(rightGroup)
    expect(right.container.querySelector('[data-slot="portal-panel-add-tool"]')).not.toBeNull()
    expect(right.container.querySelector('[data-slot="portal-panel-more-tool"]')).not.toBeNull()
  } finally {
    $layoutTree.set(null)
    disposeTools()
    dispose()
  }
})

it('keeps usePortalZoneHeader stripless state in lockstep with classifyPortalZone across every Portal zone kind', () => {
  const dispose = panes()
  const disposeExtra = registry.registerMany([
    { area: 'panes', data: { placement: 'left', uncloseable: true }, id: 'sessions', render: () => null, title: 'Chats' },
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  const sessionsGroup = group(['sessions'], { active: 'sessions', id: 'grp-sessions' })
  const mainGroup = group(['workspace'], { active: 'workspace', id: 'grp-main' })
  const sideGroup = group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  const dockGroup = group(['test-tool'], { active: 'test-tool', id: 'grp-dock' })
  const tree = split('column', [split('row', [sessionsGroup, mainGroup, sideGroup]), dockGroup])
  $layoutTree.set(tree)

  const inspectStripless = (node: ReturnType<typeof group>, active: string, workspaceIsPage: boolean) => {
    $workspaceIsPage.set(workspaceIsPage)
    let result: ReturnType<typeof usePortalZoneHeader> | null = null

    function Probe() {
      result = usePortalZoneHeader(node, {
        active,
        isCollapsePane: () => false,
        paneFor: id => registry.getArea('panes').find(c => c.id === id),
        shown: node.panes
      })

      return null
    }

    const rendered = render(
      <MemoryRouter>
        <Probe />
      </MemoryRouter>
    )
    rendered.unmount()

    return Boolean(result!.stripless)
  }

  try {
    const cases = [
      { active: 'workspace', expectedKind: 'page', node: mainGroup, workspaceIsPage: true },
      { active: 'sessions', expectedKind: 'sessions', node: sessionsGroup, workspaceIsPage: false },
      { active: OVERVIEW_PANE_ID, expectedKind: 'side-panel', node: sideGroup, workspaceIsPage: false },
      { active: 'workspace', expectedKind: 'conversation', node: mainGroup, workspaceIsPage: false },
      { active: 'test-tool', expectedKind: 'standard', node: dockGroup, workspaceIsPage: false }
    ] as const

    for (const c of cases) {
      const opts = { active: c.active, headerVeto: false, tree, workspaceIsPage: c.workspaceIsPage }

      expect(classifyPortalZone(c.node, opts)).toBe(c.expectedKind)
      expect(inspectStripless(c.node, c.active, c.workspaceIsPage)).toBe(isPortalZoneStripless(c.node, opts))
    }
  } finally {
    $layoutTree.set(null)
    disposeExtra()
    dispose()
  }
})

// Simple mode had no "+" in the side panel at all, so keeping a second page
// meant leaving for the external browser.
it('gives the Simple-mode side panel a "+" that opens a new Browser tab', () => {
  const dispose = panes()
  const disposeTools = registry.registerMany([
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('simple')

  const side = group([OVERVIEW_PANE_ID, 'test-tool'], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), side]))

  try {
    const { container } = renderZone(side)
    const plus = container.querySelector<HTMLButtonElement>('[data-slot="portal-panel-new-tab"]')

    expect(plus).not.toBeNull()
    act(() => plus!.click())
    expect($previewTabs.get().filter(tab => tab.target.kind === 'url')).toHaveLength(1)
  } finally {
    closeRightRail()
    $layoutTree.set(null)
    disposeTools()
    dispose()
  }
})

// Simple mode hides the side panel strip while Overview is its only tab, and
// the "+" lived inside that strip: the panel's first page was unreachable.
it('keeps the Simple-mode "+" reachable when Overview is the side panel only tab', () => {
  const dispose = panes()
  const disposeTools = registry.registerMany([
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('simple')

  const side = group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), side]))

  try {
    const { container } = renderZone(side)

    expect(container.querySelector('[data-zone-tabstrip]')).toBeNull()

    const plus = container.querySelector<HTMLButtonElement>('[data-slot="portal-panel-new-tab"]')

    expect(plus).not.toBeNull()
    act(() => plus!.click())
    expect($previewTabs.get().filter(tab => tab.target.kind === 'url')).toHaveLength(1)
  } finally {
    closeRightRail()
    $layoutTree.set(null)
    disposeTools()
    dispose()
  }
})

// "+ → Browser" with a Browser already a tab in the panel is a request for a
// second page. It used to check only whether that Browser was the ACTIVE tab,
// so with Overview in front it fronted the old page instead.
it('opens a second Browser from Engineer "+ → Browser" while Overview is the active tab', () => {
  const dispose = panes()

  act(() => newBrowserTab())

  const first = $previewTabs.get().find(tab => tab.target.kind === 'url')!
  const browserPane = `${PREVIEW_TILE_PREFIX}:${first.id}`
  const disposeTools = registry.registerMany([
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' },
    { area: 'panes', data: { placement: 'right' }, id: browserPane, render: () => null, title: 'Browser' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  const side = group([OVERVIEW_PANE_ID, browserPane], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), side]))

  try {
    const { container } = renderZone(side)
    const trigger = container.querySelector<HTMLButtonElement>('[data-slot="portal-panel-add-tool"]')!

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(screen.getByRole('menuitem', { name: /browser/i }))

    expect($previewTabs.get().filter(tab => tab.target.kind === 'url')).toHaveLength(2)
  } finally {
    closeRightRail()
    $layoutTree.set(null)
    disposeTools()
    dispose()
  }
})

// The side panel's empty header is the shell's, not the zone's: with Overview
// the only tab on the strip there is nothing to close, hide or minimize from
// its empty space (the right-click used to open an empty or dead menu), so the
// gap press now serves the panel's OWN shared rows — the ⋮ menu's Hide/Show
// right sidebar and Layout editor — and no tab verbs ride along.
it.each([
  ['Overview alone', [OVERVIEW_PANE_ID]],
  ['a hidden tool tab beside it', [OVERVIEW_PANE_ID, 'test-tool']]
])('opens the panel menu, not the zone menu, from the Engineer side panel strip gap with %s', (_label, sidePanes) => {
  const dispose = panes()
  const disposeTools = registry.registerMany([
    { area: 'panes', data: { placement: 'right', uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('advanced')
  $hiddenTreePanes.set(new Set(['test-tool']))

  const side = group(sidePanes, { active: OVERVIEW_PANE_ID, id: 'grp-side' })
  $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), side]))

  try {
    stubMenuDomApis()
    const { container } = renderZone(side)
    const strip = container.querySelector('[data-zone-tabstrip]')!

    expect(strip).not.toBeNull()
    fireEvent.contextMenu(strip, { button: 2 })

    const rows = screen.getAllByRole('menuitem').map(row => row.textContent ?? '')
    expect(rows.some(row => /right sidebar/i.test(row))).toBe(true)
    expect(rows.some(row => /layout editor/i.test(row))).toBe(true)
    // The zone's own tab verbs stay off the empty header.
    expect(rows.some(row => /close/i.test(row))).toBe(false)
    expect(rows.some(row => /reload/i.test(row))).toBe(false)
  } finally {
    $hiddenTreePanes.set(new Set())
    $layoutTree.set(null)
    disposeTools()
    dispose()
  }
})

it('Simple mode: a page or plugin workspace tab keeps the right-sidebar toggle in its zone; a tool zone does not', () => {
  const pagePane = 'route-tile:/capabilities'
  const pluginPane = 'plugin-workspace:probe:board'
  const dispose = panes()

  const disposeExtra = [pagePane, pluginPane].map(id =>
    registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null, title: id })
  )

  $shellChoice.set(true)
  setInterfaceMode('simple')
  const toggle = () => screen.queryByRole('button', { name: en.titlebar.showRightSidebar })

  try {
    // A page tabbed into the chat's own zone and selected: the chat's floating toggle goes with the
    // chat, so the zone's strip carries it.
    renderZone(group(['workspace', pagePane], { active: pagePane, id: 'main' }))
    expect(toggle()).not.toBeNull()
    cleanup()

    // A plugin workspace in a zone whose tabs are hidden: the floating band carries it.
    renderZone(group([pluginPane, pagePane], { active: pluginPane, id: 'plugin', tabStrip: 'never' }))
    expect(globalThis.document.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    expect(toggle()).not.toBeNull()
    cleanup()

    renderZone(group(['test-tool', 'workspace'], { active: 'test-tool', id: 'tools' }))
    expect(toggle()).toBeNull()
    cleanup()

    // A narrow touch window trades the chat zone's strip for the compact tab picker.
    const origMatchMedia = window.matchMedia

    window.matchMedia = (() => ({ addEventListener: () => {}, matches: true, removeEventListener: () => {} })) as unknown as typeof window.matchMedia
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $narrowViewport.set(true)

    try {
      const { container } = renderZone(group(['workspace', pagePane], { active: pagePane, id: 'main' }))
      expect(container.querySelector('[data-slot="compact-tab-picker"]')).not.toBeNull()
      expect(toggle()).not.toBeNull()
    } finally {
      window.matchMedia = origMatchMedia
    }
  } finally {
    act(() => disposeExtra.forEach(dispose => dispose()))
    dispose()
  }
})

it('Simple mode: one unsplit conversation keeps the floating toggle and draws no bar', () => {
  const dispose = panes()
  const main = group(['workspace'], { id: 'grp-main' })
  $shellChoice.set(true)
  setInterfaceMode('simple')
  $layoutTree.set(main)

  try {
    const { container } = renderZone(main)

    expect(header(container)).toBeNull()
    expect(container.querySelector('[data-zone-tabstrip]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-stacked-tools"]')).toBeNull()
  } finally {
    $layoutTree.set(null)
    dispose()
  }
})

it('Simple mode: both panes of a split chat show their closeable tab; the window toggles stay top-right only', () => {
  const dispose = panes()
  const disposeTile = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'session-tile:split',
    render: () => null,
    title: 'Split chat'
  })
  $shellChoice.set(true)
  setInterfaceMode('simple')

  const left = group(['workspace'], { active: 'workspace', id: 'grp-left' })
  const right = group(['session-tile:split'], { active: 'session-tile:split', id: 'grp-right' })
  $layoutTree.set(split('row', [left, right]))

  try {
    const leftView = renderZone(left)

    expect(header(leftView.container)).not.toBeNull()
    expect(leftView.container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(leftView.container.querySelector('[data-slot="pane-tab-close"]')).not.toBeNull()
    // Window-level controls belong to the top-right chat panel only.
    expect(leftView.container.querySelector('[data-slot="portal-simple-stacked-tools"]')).toBeNull()
    expect(leftView.container.querySelector('[data-slot="portal-simple-panel-toggle"]')).toBeNull()
    leftView.unmount()

    const rightView = renderZone(right)

    expect(header(rightView.container)).not.toBeNull()
    expect(rightView.container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /Split chat/ })).toBeTruthy()
    expect(rightView.container.querySelector('[data-slot="pane-tab-close"]')).not.toBeNull()
    expect(rightView.container.querySelector('[data-slot="portal-simple-stacked-tools"]')).not.toBeNull()
  } finally {
    $layoutTree.set(null)
    disposeTile()
    dispose()
  }
})

it.each(['simple', 'advanced'] as const)('%s: closes split panes back to one stack without closing any chat', mode => {
  stubMenuDomApis()
  stubResizeObserver()
  $shellChoice.set(true)
  setInterfaceMode(mode)
  const first = 'session-tile:first'
  const second = 'session-tile:second'
  const closeTab = vi.fn()
  const dispose = registry.registerMany([
    { area: 'panes', data: { placement: 'main', uncloseable: true }, id: 'workspace', render: () => null, title: 'Main' },
    { area: 'panes', data: { placement: 'main' }, id: first, render: () => null, title: 'First' },
    { area: 'panes', data: { placement: 'main' }, id: second, render: () => null, title: 'Second' }
  ])
  registerPaneCloser(first, closeTab)
  registerPaneCloser(second, closeTab)
  $sessionTiles.set([
    { anchor: 'workspace', dir: 'right', runtimeId: 'live-1', storedSessionId: 'first' },
    { anchor: first, dir: 'bottom', runtimeId: 'live-2', storedSessionId: 'second' }
  ])
  $layoutTree.set(group(['workspace', first, second], { id: 'main' }))
  moveTreePane(first, { groupId: 'main', pos: 'right' })
  moveTreePane(second, { groupId: findGroupOfPane($layoutTree.get()!, first)!.id, pos: 'bottom' })

  try {
    render(
      <MemoryRouter>
        <LayoutTreeRoot titlebar />
      </MemoryRouter>
    )
    const buttons = () => screen.queryAllByRole('button', { name: en.zones.closePane })

    expect(buttons()).toHaveLength(3)
    // Close both dragged-out panes in Simple. In Engineer close main itself,
    // then the resulting two-tab stack. The destination always keeps its chat.
    const closeMain = mode === 'advanced'
    fireEvent.click(buttons()[closeMain ? 0 : 1])
    expect(buttons()).toHaveLength(2)
    const stack = findGroupOfPane($layoutTree.get()!, first)!
    expect(stack).toMatchObject({ active: closeMain ? first : 'workspace', panes: ['workspace', first] })
    expect($activeTreeGroup.get()).toBe(stack.id)

    fireEvent.click(buttons()[closeMain ? 0 : 1])
    expect(buttons()).toHaveLength(0)
    expect($layoutTree.get()).toMatchObject({
      type: 'group',
      active: closeMain ? second : 'workspace',
      panes: ['workspace', first, second]
    })
    expect($sessionTiles.get()).toMatchObject([
      { anchor: 'workspace', dir: 'center', runtimeId: 'live-1', storedSessionId: 'first' },
      { anchor: 'workspace', dir: 'center', runtimeId: 'live-2', storedSessionId: 'second' }
    ])
    expect(closeTab).not.toHaveBeenCalled()
    fireEvent.click(within(screen.getByRole('tab', { name: 'First' })).getByRole('button', { name: en.common.close }))
    expect(closeTab).toHaveBeenCalledTimes(1)
  } finally {
    cleanup()
    registerPaneCloser(first)
    registerPaneCloser(second)
    discardSessionTile('first')
    discardSessionTile('second')
    $activeTreeGroup.set(null)
    $layoutTree.set(null)
    dispose()
  }
})

it('Engineer mode: a row of split chats plus a stacked right column renders the top-bar controls only top-right', () => {
  const dispose = panes()
  const disposeTiles = registry.registerMany([
    { area: 'panes', data: { placement: 'main' }, id: 'session-tile:top-right', render: () => null, title: 'Top right' },
    { area: 'panes', data: { placement: 'main' }, id: 'session-tile:bottom-right', render: () => null, title: 'Bottom right' }
  ])
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  const left = group(['workspace'], { active: 'workspace', id: 'grp-left' })
  const topRight = group(['session-tile:top-right'], { active: 'session-tile:top-right', id: 'grp-top-right' })
  const bottomRight = group(['session-tile:bottom-right'], {
    active: 'session-tile:bottom-right',
    id: 'grp-bottom-right'
  })
  $layoutTree.set(split('row', [left, split('column', [topRight, bottomRight])]))

  try {
    const leftView = renderZone(left)
    expect(leftView.container.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(leftView.container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    leftView.unmount()

    const topView = renderZone(topRight)
    expect(topView.container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(topView.container.querySelector('[data-slot="portal-chats-toggle"]')).not.toBeNull()
    topView.unmount()

    const bottomView = renderZone(bottomRight)
    // The bottom-right zone is not the window's top-right corner even though it
    // is last in reading order — its header must not duplicate the window controls.
    expect(bottomView.container.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(bottomView.container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
  } finally {
    $layoutTree.set(null)
    disposeTiles()
    dispose()
  }
})

it('keeps the conversation-zone summary identical across sash-drag weight rewrites (no pane re-render churn)', () => {
  const dispose = panes()
  const disposeTile = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'session-tile:split',
    render: () => null,
    title: 'Split chat'
  })
  $shellChoice.set(true)

  const left = group(['workspace'], { active: 'workspace', id: 'grp-left' })
  const right = group(['session-tile:split'], { active: 'session-tile:split', id: 'grp-right' })

  try {
    $layoutTree.set(split('row', [left, right], [1, 1], 'root'))
    const before = $portalConversationZones.get()

    expect(before.count).toBe(2)
    expect(before.leadingId).toBe('grp-left')
    expect(before.trailingId).toBe('grp-right')

    // A sash drag rewrites only `weights` (fresh nodes, same ids/panes): the summary
    // must come back as the very same object or every zone would re-render on each frame.
    $layoutTree.set(split('row', [left, right], [3, 1], 'root'))

    expect($portalConversationZones.get()).toBe(before)
  } finally {
    $layoutTree.set(null)
    disposeTile()
    dispose()
  }
})

it('recomputes the conversation zones when a persisted pane registers late, without a layout write', () => {
  const dispose = panes()
  $shellChoice.set(true)

  const left = group(['workspace'], { active: 'workspace', id: 'grp-left' })
  const right = group(['session-tile:late'], { active: 'session-tile:late', id: 'grp-right' })
  const tree = split('row', [left, right], [1, 1], 'root')

  try {
    $layoutTree.set(tree)

    // Relaunch order: the persisted tree loads before the session/plugin panes exist in the
    // registry, so the right zone currently displays no pane and is not a conversation.
    expect($portalConversationZones.get().count).toBe(1)

    const disposeLate = registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'session-tile:late',
      render: () => null,
      title: 'Late chat'
    })

    try {
      // Registration alone must rebuild `{ count, leadingId, trailingId }`; the layout tree is
      // untouched and stays referentially identical.
      const zones = $portalConversationZones.get()

      expect(zones.count).toBe(2)
      expect(zones.leadingId).toBe('grp-left')
      expect(zones.trailingId).toBe('grp-right')
      expect($layoutTree.get()).toBe(tree)
    } finally {
      disposeLate()
    }

    // Unregistering a plugin pane must shrink the summary the same way.
    expect($portalConversationZones.get().count).toBe(1)
  } finally {
    $layoutTree.set(null)
    dispose()
  }
})

it('Simple mode: a lone session chat beside a full page keeps its 48px bar, closeable tab and window toggles', () => {
  const dispose = panes()
  const disposeTile = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'session-tile:x',
    render: () => null,
    title: 'Side chat'
  })
  $shellChoice.set(true)
  setInterfaceMode('simple')
  $workspaceIsPage.set(true)

  const workspace = group(['workspace'], { active: 'workspace', id: 'grp-main' })
  const chat = group(['session-tile:x'], { active: 'session-tile:x', id: 'grp-chat' })
  $layoutTree.set(split('row', [workspace, chat], [1, 1], 'root'))

  try {
    // Settings/Kanban replace the chat column, so the session beside it is the only
    // conversation zone left even though the canvas is split.
    const zones = $portalConversationZones.get()

    expect(zones.count).toBe(1)
    expect(zones.trailingId).toBe('grp-chat')

    const { container } = renderZone(chat)

    expect(header(container)).not.toBeNull()
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /Side chat/ })).toBeTruthy()
    expect(container.querySelector('[data-slot="pane-tab-close"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-stacked-tools"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).toBeNull()
  } finally {
    $layoutTree.set(null)
    $workspaceIsPage.set(false)
    disposeTile()
    dispose()
  }
})
