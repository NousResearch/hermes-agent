// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  dismissTreePane,
  isPaneVisible
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { CHAT_ITEMS_PANE_ID } from '@/store/chat-items'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import {
  $fileBrowserOpen,
  $leftSideOpen,
  $sidebarOpen,
  CHAT_SIDEBAR_PANE_ID,
  FILE_BROWSER_PANE_ID,
  setSidebarOpen
} from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { REVIEW_PANE_ID } from '@/store/review'
import { $shellChoice, usePortalShell } from '@/store/shell-variant'
import { setTitlebarAppActionsSide } from '@/store/titlebar-app-actions'

import { PortalChatsToggle, PortalSidePanelToggle } from '../redesign/portal-conversation-header'
import { ROUTES_AREA } from '../routes'

import { TITLEBAR_CHROME_CHANGED_EVENT } from './titlebar'
import { TitlebarControls, type TitlebarTool } from './titlebar-controls'

const PLUGIN_TOOL: TitlebarTool = { icon: <span />, id: 'plugin-tool', label: 'plugin tool' }

let navigateTo: (to: string) => void = () => {}

function NavigateProbe() {
  navigateTo = useNavigate()

  return null
}

/** In the redesign the band's fixed clusters are parked; these are the chat bar's visible toggles.
 *  Classic keeps its band untouched, so nothing extra is mounted there. */
function ChatToolsProbe() {
  return usePortalShell() ? (
    <>
      <PortalChatsToggle />
      <PortalSidePanelToggle />
    </>
  ) : null
}

function renderControls(pathname: string, props?: { leftTools?: TitlebarTool[]; tools?: TitlebarTool[] }) {
  return render(
    <MemoryRouter initialEntries={[pathname]}>
      <I18nProvider configClient={null} initialLocale="en">
        <NavigateProbe />
        <TitlebarControls leftTools={props?.leftTools} onOpenSettings={() => {}} tools={props?.tools} />
        <ChatToolsProbe />
      </I18nProvider>
    </MemoryRouter>
  )
}

/** The redesign's chat bar carries the sidebar and side-panel toggles now (its fixed clusters are
 *  parked — there is no window band). */
function renderChatTools() {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <PortalChatsToggle />
        <PortalSidePanelToggle />
      </I18nProvider>
    </MemoryRouter>
  )
}

const windowControls = () => screen.queryByLabelText('Window controls')
const appControls = () => screen.queryByLabelText('App controls')
const pluginChrome = () => screen.queryByText('plugin-chrome')
const pluginTool = () => screen.queryByLabelText('plugin tool')

describe('TitlebarControls fixed clusters', () => {
  let dispose: () => void

  beforeEach(() => {
    dispose = registry.registerMany([
      {
        area: ROUTES_AREA,
        data: { path: '/kanban' },
        id: 'test-kanban-route',
        render: () => null
      },
      {
        area: ROUTES_AREA,
        data: { path: '/plain' },
        id: 'test-plain-route',
        render: () => null
      }
    ])
  })

  afterEach(() => {
    dispose()
    cleanup()
  })

  it('keeps the app clusters on a contributed page that mounts no titlebar chrome', () => {
    renderControls('/plain')

    expect(windowControls()).not.toBeNull()
    expect(appControls()).not.toBeNull()
  })

  it('hides the app clusters on an overlay', () => {
    $shellChoice.set(false)
    renderControls('/settings')

    expect(windowControls()).toBeNull()
    expect(appControls()).toBeNull()
    $shellChoice.set(null)
  })

  it('parks the redesign’s clusters on its overlay destinations, keeping titleBar slots mounted', () => {
    const life = { cleanups: 0, mounts: 0 }

    function PluginRight() {
      useEffect(() => {
        life.mounts += 1

        return () => {
          life.cleanups += 1
        }
      }, [])

      return <span>plugin-right</span>
    }

    $shellChoice.set(true)

    const disposeRight = registry.register({
      area: 'titleBar.right',
      id: 'test-plugin-right',
      render: () => <PluginRight />
    })

    try {
      renderControls('/')
      expect(life).toEqual({ cleanups: 0, mounts: 1 })

      for (const page of ['/settings', '/profiles', '/cron']) {
        act(() => navigateTo(page))
        // Out of sight and out of reach while the destination owns the band, but never torn down.
        expect(windowControls()?.hidden).toBe(true)
        expect(screen.getByText('plugin-right').closest('[data-titlebar-cluster]')?.hasAttribute('hidden')).toBe(true)
      }

      act(() => navigateTo('/'))
      // The redesign has no band on any route: the clusters stay parked (mounted, out of reach).
      expect(windowControls()?.hidden).toBe(true)
      expect(life).toEqual({ cleanups: 0, mounts: 1 })
    } finally {
      act(disposeRight)
      $shellChoice.set(null)
    }
  })

  it('a titleBar.tools item alone does not claim the band', () => {
    renderControls('/plain', { leftTools: [PLUGIN_TOOL] })

    expect(windowControls()).not.toBeNull()
    expect(pluginTool()).not.toBeNull()
  })

  it('keeps a titleBar.center component mounted across a chat -> page -> chat round trip', () => {
    // Plugins tear down global side effects (style tags, observers) in their
    // effect cleanup; a remount on navigation ran the OLD cleanup after the
    // NEW setup and left the plugin dead until reload (#114290).
    const life = { cleanups: 0, mounts: 0 }

    function PluginCenter() {
      useEffect(() => {
        life.mounts += 1

        return () => {
          life.cleanups += 1
        }
      }, [])

      return <span>plugin-center</span>
    }

    const disposeTitle = registry.register({
      area: 'titleBar.center',
      id: 'test-plugin-center',
      render: () => <PluginCenter />
    })

    try {
      renderControls('/')
      expect(life).toEqual({ cleanups: 0, mounts: 1 })

      act(() => navigateTo('/skills'))
      expect(screen.getByText('plugin-center')).not.toBeNull()
      expect(windowControls()).not.toBeNull()
      expect(appControls()).not.toBeNull()

      act(() => navigateTo('/'))
      expect(life).toEqual({ cleanups: 0, mounts: 1 })
    } finally {
      act(disposeTitle)
    }
  })

  describe('when the page projects titlebar chrome', () => {
    let disposeChrome: () => void

    beforeEach(() => {
      disposeChrome = registry.register({
        area: 'titleBar.left',
        id: 'test-plugin-chrome',
        render: () => <span>plugin-chrome</span>
      })
    })

    afterEach(() => {
      // The mounted controls subscribe to titleBar.* areas — dispose inside
      // act so the unmount-time registry update doesn't warn.
      act(() => disposeChrome())
    })

    it('parks plugin titlebar contributions on a contributed full-page route too (no window band)', () => {
      renderControls('/kanban')

      expect(pluginChrome()).not.toBeNull()
      expect(pluginChrome()?.closest('[data-titlebar-cluster]')?.hasAttribute('hidden')).toBe(true)
      expect(windowControls()?.hidden).toBe(true)
      expect(appControls()?.hidden).toBe(true)
    })

    it('keeps contributed titlebar tools on a chrome-owning page', () => {
      renderControls('/kanban', { leftTools: [PLUGIN_TOOL] })

      expect(pluginTool()).not.toBeNull()
    })

    it('hides plugin titlebar contributions on an overlay: unmounted in classic, parked in the redesign', () => {
      $shellChoice.set(false)
      renderControls('/settings')
      expect(pluginChrome()).toBeNull()
      cleanup()

      $shellChoice.set(true)
      renderControls('/settings')
      expect(pluginChrome()?.closest('[data-titlebar-cluster]')?.hasAttribute('hidden')).toBe(true)
      $shellChoice.set(null)
    })

    it('keeps measurable titlebar clusters on a chrome-owning contributed page', () => {
      // usePanelTitlebar positions the sessions tab strip from these hooks;
      // without them the tabs keep their stale chat-view offset and slide
      // under the page's switcher (kanban's board switcher).
      const { container } = renderControls('/kanban')

      expect(container.querySelector('[data-titlebar-cluster="left"]')).not.toBeNull()
      expect(container.querySelector('[data-titlebar-cluster="right"]')).not.toBeNull()
    })

    it('announces its chrome so the sessions tab reservation re-measures', () => {
      const listener = vi.fn()
      window.addEventListener(TITLEBAR_CHROME_CHANGED_EVENT, listener)

      try {
        renderControls('/kanban')

        expect(listener).toHaveBeenCalled()
      } finally {
        window.removeEventListener(TITLEBAR_CHROME_CHANGED_EVENT, listener)
      }
    })
  })
})

describe('titlebar app-action cluster', () => {
  beforeEach(() => {
    vi.stubGlobal('hermesDesktop', { ...window.hermesDesktop, hud: { open: vi.fn() } })
  })

  afterEach(() => {
    $narrowViewport.set(false)
    $narrowOverlayPaneIds.set(new Set())
    setTitlebarAppActionsSide('right')
    cleanup()
    $shellChoice.set(null)
    vi.unstubAllGlobals()
    delete window.document.documentElement.dataset.hermesDesktopHost
  })

  // A narrow native CLASSIC window keeps main's titlebar: the side buttons read
  // the docked sides and flip the overlay through the shared ⌘B/⌘J toggle,
  // whatever the overlay shows, and carry no aria-expanded.
  it('names and toggles the sides from docked state in a narrow native classic window, as on main', () => {
    $shellChoice.set(false)
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })
    )
    $narrowViewport.set(true)
    $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID, REVIEW_PANE_ID]))
    const intents: unknown[] = []
    const listener = (event: Event) => intents.push((event as CustomEvent).detail)
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      const sidebar = screen.getByRole('button', { name: $leftSideOpen.get() ? 'Hide sidebar' : 'Show sidebar' })

      const rightSidebar = screen.getByRole('button', {
        name: $fileBrowserOpen.get() ? 'Hide right sidebar' : 'Show right sidebar'
      })

      expect(sidebar.hasAttribute('aria-expanded')).toBe(false)
      expect(rightSidebar.hasAttribute('aria-expanded')).toBe(false)
      fireEvent.click(sidebar)
      fireEvent.click(rightSidebar)
      expect(intents).toEqual([
        { id: CHAT_SIDEBAR_PANE_ID, mode: 'toggle' },
        { id: FILE_BROWSER_PANE_ID, mode: 'toggle' }
      ])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
    }
  })

  // HADESK-90: the redesign shows its narrow panes as sheets on every host, so
  // its NATIVE window's sides read and drive the overlay too — docked state names
  // panes those sheets never show, and the sheet on screen keeps its labelled Hide.
  it('reads and drives the narrow sheets in a native redesign window', () => {
    $shellChoice.set(true)
    $narrowViewport.set(true)
    const intents: unknown[] = []
    const listener = (event: Event) => intents.push((event as CustomEvent).detail)
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      expect(screen.getByRole('button', { name: 'Show chats' })).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()

      // The chat sidebar's sheet names the left button (first revealed pane, whether sessions or a
      // left-zone mate such as bots); the right side stays clear.
      act(() => $narrowOverlayPaneIds.set(new Set(['sessions', CHAT_SIDEBAR_PANE_ID, 'bots'])))
      expect(screen.getByRole('button', { name: 'Hide chats' })).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: 'Hide chats' }))

      act(() => $narrowOverlayPaneIds.set(new Set(['bots', 'sessions', CHAT_SIDEBAR_PANE_ID])))
      fireEvent.click(screen.getByRole('button', { name: 'Hide chats' }))
      // The band publishes the tool zone's ids revealed-first (narrow-overlays.tsx), so the set
      // below is Review fronted, then the whole zone: the right button names Review, and Hide closes
      // the sheet rather than switching the panel to Files.
      act(() => $narrowOverlayPaneIds.set(new Set([REVIEW_PANE_ID, 'files', FILE_BROWSER_PANE_ID, 'terminal'])))
      expect(screen.getByRole('button', { name: 'Show chats' })).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

      // A tool without an id of its own in the band (Terminal) still names itself.
      act(() => $narrowOverlayPaneIds.set(new Set(['terminal', 'files', FILE_BROWSER_PANE_ID, REVIEW_PANE_ID])))
      fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

      // The chat's items dock in a zone of their own: the button names and closes that sheet.
      act(() => $narrowOverlayPaneIds.set(new Set([CHAT_ITEMS_PANE_ID])))
      fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

      // Both sides clear: the labelled Show reveals the sheet's Files.
      act(() => $narrowOverlayPaneIds.set(new Set()))
      expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }))

      expect(intents).toEqual([
        { id: 'sessions', mode: 'close' },
        { id: 'bots', mode: 'close' },
        { id: REVIEW_PANE_ID, mode: 'close' },
        { id: 'terminal', mode: 'close' },
        { id: CHAT_ITEMS_PANE_ID, mode: 'close' },
        { id: FILE_BROWSER_PANE_ID, mode: 'open' }
      ])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
    }
  })

  // HADESK-90: a dismissed Files pane has LEFT the tree (dismissal = removed + remembered), so the
  // overlay's reveal event had nothing to match and the labelled Show opened no sheet. The button
  // heals the dismissal, the same restore the developer rail's tiles make, before revealing.
  it('restores a dismissed Files pane from the narrow right-sidebar Show', () => {
    const dispose = registry.register({
      area: 'panes',
      data: {
        collapsible: true,
        dock: { pane: 'workspace', pos: 'right' },
        placement: 'right',
        revealAliases: [FILE_BROWSER_PANE_ID]
      },
      id: 'files',
      render: () => null,
      title: 'files'
    })
    $shellChoice.set(true)
    $narrowViewport.set(true)
    $narrowOverlayPaneIds.set(new Set())
    $layoutTree.set(split('row', [group(['workspace']), group(['files'])]))
    act(() => dismissTreePane('files'))
    const intents: unknown[] = []
    const listener = (event: Event) => intents.push((event as CustomEvent).detail)
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      expect($dismissedPanes.get().has('files')).toBe(true)
      expect(findGroupOfPane($layoutTree.get()!, 'files')).toBeNull()

      fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }))

      expect($dismissedPanes.get().has('files')).toBe(false)
      expect(findGroupOfPane($layoutTree.get()!, 'files')).not.toBeNull()
      expect(intents).toEqual([{ id: FILE_BROWSER_PANE_ID, mode: 'open' }])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
      dispose()
      $dismissedPanes.set(new Set())
      $layoutTree.set(null)
    }
  })

  // HADESK-90: Files' DEFAULT closed state is `$fileBrowserOpen === false`, which
  // `bindPaneVisibility` records as a chrome HIDE, not a dismissal. The pane stays in the tree, so
  // the dismissal-only heal skipped it — and the overlay's reveal event refuses a hidden pane
  // outright (narrow-overlays.tsx), leaving the labelled Show opening no sheet. The button heals the
  // hide first, through the same restore (owning store's opener, then reveal) the dismissed case uses.
  it('restores a chrome-hidden Files pane from the narrow right-sidebar Show', () => {
    const dispose = registry.register({
      area: 'panes',
      data: {
        collapsible: true,
        dock: { pane: 'workspace', pos: 'right' },
        placement: 'right',
        revealAliases: [FILE_BROWSER_PANE_ID]
      },
      id: 'files',
      render: () => null,
      title: 'files'
    })
    $shellChoice.set(true)
    $narrowViewport.set(true)
    $narrowOverlayPaneIds.set(new Set())
    $collapsedTreeSides.set(new Set())
    $layoutTree.set(split('row', [group(['workspace']), group(['files'])]))
    // Closed the normal way: chrome-hidden, still in the tree and never dismissed.
    $hiddenTreePanes.set(new Set(['files']))
    const hiddenAtReveal: boolean[] = []
    const intents: unknown[] = []
    const listener = (event: Event) => {
      // The overlay's matcher reads the hidden set synchronously as the event fires.
      hiddenAtReveal.push($hiddenTreePanes.get().has('files'))
      intents.push((event as CustomEvent).detail)
    }
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      expect($dismissedPanes.get().has('files')).toBe(false)
      expect(findGroupOfPane($layoutTree.get()!, 'files')).not.toBeNull()

      fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }))

      expect(hiddenAtReveal).toEqual([false])
      expect($hiddenTreePanes.get().has('files')).toBe(false)
      expect(isPaneVisible('files')).toBe(true)
      expect(intents).toEqual([{ id: FILE_BROWSER_PANE_ID, mode: 'open' }])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
      dispose()
      $hiddenTreePanes.set(new Set())
      $collapsedTreeSides.set(new Set())
      $layoutTree.set(null)
    }
  })

  it('names the narrow chats action from its visible overlay, not docked state', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $narrowViewport.set(true)
    renderControls('/')
    expect(screen.getByRole('button', { name: 'Show chats' }).getAttribute('aria-expanded')).toBe('false')
    act(() => $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID])))
    expect(screen.getByRole('button', { name: 'Hide chats' }).getAttribute('aria-expanded')).toBe('true')
    act(() => $narrowOverlayPaneIds.set(new Set()))
    expect(screen.getByRole('button', { name: 'Show chats' })).toBeTruthy()
  })

  it('explicitly closes a visible overlay rather than pinning a hover reveal', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })
    )
    $narrowViewport.set(true)
    $narrowOverlayPaneIds.set(new Set([CHAT_SIDEBAR_PANE_ID]))
    const intents: unknown[] = []
    const listener = (event: Event) => intents.push((event as CustomEvent).detail)
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      fireEvent.click(screen.getByRole('button', { name: 'Hide chats' }))
      expect(intents).toEqual([{ id: CHAT_SIDEBAR_PANE_ID, mode: 'close' }])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
    }
  })

  it('hides a review-only right sidebar instead of opening files', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $narrowViewport.set(true)
    $narrowOverlayPaneIds.set(new Set([REVIEW_PANE_ID]))
    const intents: unknown[] = []
    const listener = (event: Event) => intents.push((event as CustomEvent).detail)
    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)

    try {
      renderControls('/')
      fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))
      expect(intents).toEqual([{ id: 'review', mode: 'close' }])
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, listener)
    }
  })

  it('moves classic settings, layout, and HUD to the left when the appearance setting says left', () => {
    $shellChoice.set(false)
    setTitlebarAppActionsSide('left')
    renderControls('/')

    const left = screen.getByLabelText('Window controls')
    const right = screen.getByLabelText('App controls')

    expect(within(left).getByLabelText('Open settings')).toBeTruthy()
    expect(within(left).getByLabelText('Layout editor')).toBeTruthy()
    expect(within(left).getByLabelText('HUD mode')).toBeTruthy()
    expect(within(right).queryByLabelText('Open settings')).toBeNull()
  })

  it('keeps HUD hidden in the browser on either app-action side', () => {
    $shellChoice.set(false)
    vi.stubGlobal('hermesDesktop', { ...window.hermesDesktop, hud: undefined })
    renderControls('/')

    expect(screen.queryByLabelText('HUD mode')).toBeNull()
    expect(screen.getByLabelText('Open settings')).toBeTruthy()

    // Each side assembles its own cluster, so the move must keep the filter.
    act(() => setTitlebarAppActionsSide('left'))
    expect(screen.queryByLabelText('HUD mode')).toBeNull()
    expect(within(screen.getByLabelText('Window controls')).getByLabelText('Open settings')).toBeTruthy()
    expect(screen.getByLabelText('Layout editor')).toBeTruthy()
  })
})

it('keeps settings only in the global rail when simplified mode is enabled', () => {
  $shellChoice.set(false)
  renderControls('/')
  expect(screen.getByRole('button', { name: 'Open settings' })).toBeTruthy()
  act(() => $shellChoice.set(true))
  expect(screen.queryByRole('button', { name: 'Open settings' })).toBeNull()
  act(() => $shellChoice.set(false))
  expect(screen.getByRole('button', { name: 'Open settings' })).toBeTruthy()
  cleanup()
  $shellChoice.set(null)
})

it('keeps the chats toggle in the conversation header whether the list is open or folded', () => {
  $shellChoice.set(null)
  setSidebarOpen(true)
  renderControls('/')
  const hide = screen.getByRole('button', { name: 'Hide chats' })
  expect(hide.getAttribute('aria-expanded')).toBe('true')

  act(() => setSidebarOpen(false))
  const show = screen.getByRole('button', { name: 'Show chats' })
  expect(show.getAttribute('aria-expanded')).toBe('false')
  fireEvent.click(show)
  expect($sidebarOpen.get()).toBe(true)
  expect(screen.getByRole('button', { name: 'Hide chats' })).toBeTruthy()
  cleanup()
})

it('brings a hidden sidebar back in Simple mode from its own header button, not the band', () => {
  const previousMode = $interfaceMode.get()
  $shellChoice.set(null)
  setInterfaceMode('simple')
  setSidebarOpen(false)
  renderControls('/')

  expect(screen.queryByRole('button', { name: 'Show sidebar' })).toBeNull()
  const reveal = screen.getByRole('button', { name: 'Show chats' })
  expect(reveal.getAttribute('data-slot')).toBe('portal-chats-toggle')
  fireEvent.click(reveal)
  expect($sidebarOpen.get()).toBe(true)
  expect(screen.getByRole('button', { name: 'Hide chats' })).toBeTruthy()

  // Below wide the same one control stands in for the sessions sheet, so there is never a second.
  act(() => {
    setSidebarOpen(false)
    $narrowViewport.set(true)
  })
  expect(screen.getByRole('button', { name: 'Show chats' }).getAttribute('data-slot')).toBe(
    'portal-chats-toggle'
  )
  expect(screen.queryAllByRole('button', { name: 'Show chats' })).toHaveLength(1)

  act(() => $narrowViewport.set(false))
  cleanup()
  setSidebarOpen(true)
  setInterfaceMode(previousMode)
})

// The redesign has no compact band: its fixed clusters are parked at every width and the chat bar
// carries the chat's controls. Compact windows are covered by the chat bar's own tests.

// Classic's right button is positional. The redesign's reads and flips its one tool panel.
describe('the redesign’s right sidebar button', () => {
  beforeEach(() => {
    $shellChoice.set(true)
    $narrowViewport.set(false)
    $collapsedTreeSides.set(new Set())
    $hiddenTreePanes.set(new Set([OVERVIEW_PANE_ID, 'files', 'review']))
    $layoutTree.set(
      split('row', [
        group(['workspace'], { id: 'main' }),
        group([OVERVIEW_PANE_ID, 'files', 'terminal'], { active: 'terminal', id: 'tools' }),
        group(['review'], { id: 'extra' })
      ])
    )
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(null)
    $layoutTree.set(null)
    $hiddenTreePanes.set(new Set())
  })

  it('says Hide while a tool shows, and hides the panel without opening another', () => {
    renderControls('/')

    fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

    expect([OVERVIEW_PANE_ID, 'files', 'review', 'terminal'].filter(isPaneVisible)).toEqual([])
    expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
  })

  it('hides tools showing in two zones with one press', () => {
    $hiddenTreePanes.set(new Set([OVERVIEW_PANE_ID, 'files']))
    renderControls('/')

    fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

    expect([OVERVIEW_PANE_ID, 'files', 'review', 'terminal'].filter(isPaneVisible)).toEqual([])
    expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
  })

  // Browser tabs the user tiled into a zone of their own are theirs, not "the side": the button
  // neither counts them nor hides them.
  it('leaves a zone of Browser tabs alone', () => {
    $layoutTree.set(
      split('row', [
        group(['workspace'], { id: 'main' }),
        group(['files', 'review', 'terminal'], { active: 'terminal', id: 'tools' }),
        group(['preview-tile:a', 'preview-tile:b'], { active: 'preview-tile:a', id: 'browsers' })
      ])
    )
    renderControls('/')

    fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))

    expect(isPaneVisible('terminal')).toBe(false)
    expect(isPaneVisible('preview-tile:a')).toBe(true)
    expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
  })

  it('brings the panel back as it was hidden beside a plugin pane stacked into it', () => {
    $layoutTree.set(
      split('row', [
        group(['workspace'], { id: 'main' }),
        group([OVERVIEW_PANE_ID, 'files', 'review', 'terminal', 'plugin:notes'], { active: 'terminal', id: 'tools' })
      ])
    )
    renderControls('/')

    fireEvent.click(screen.getByRole('button', { name: 'Hide right sidebar' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }))

    // Terminal was in front when the panel was hidden (HADESK-447), not Overview.
    expect(isPaneVisible('terminal')).toBe(true)
  })

  it('shows Overview in the panel when nothing is open', () => {
    $hiddenTreePanes.set(new Set(['files', 'review', 'terminal', 'chat-items', OVERVIEW_PANE_ID]))
    renderControls('/')

    fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }))

    expect(isPaneVisible(OVERVIEW_PANE_ID)).toBe(true)
  })
})
