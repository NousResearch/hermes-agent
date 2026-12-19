import { fireEvent, screen } from '@testing-library/react'
import { act, type ReactNode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { $tabStripDefault, setTabStripDefault } from '@/store/tabstrip-prefs'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, type GroupNode } from '../model'
import {
  $hiddenStripTabs,
  $hiddenTreePanes,
  $layoutTree,
  $treeDragging,
  NEW_SESSION_DRAG,
  SESSION_TILE_DRAG,
  setStripTabHidden
} from '../store'

import { TreeGroup } from './tree-group'

let root: null | Root = null
let container: HTMLDivElement | null = null
let disposePane: (() => void) | null = null

function render(ui: ReactNode) {
  if (!container) {
    container = globalThis.document.createElement('div')
    globalThis.document.body.append(container)
    root = createRoot(container)
  }

  act(() => {
    root!.render(<MemoryRouter>{ui}</MemoryRouter>)
  })
}

function terminalGroup(minimized: boolean): GroupNode {
  return {
    active: 'terminal',
    id: 'terminal-zone',
    minimized,
    panes: ['terminal'],
    // The chevron lives in the strip, so this zone has to be showing one. A
    // lone unregistered pane is on auto and would render none.
    tabStrip: 'always',
    type: 'group'
  }
}

const toggle = (label: string) =>
  globalThis.document.querySelector<HTMLButtonElement>(
    `[data-tree-group="terminal-zone"] button[aria-label="${label}"]`
  )!

afterEach(() => {
  if (root) {
    act(() => root!.unmount())
  }

  container?.remove()
  disposePane?.()
  root = null
  container = null
  disposePane = null
  globalThis.document.querySelectorAll('[data-titlebar-cluster]').forEach(element => element.remove())
  delete globalThis.document.documentElement.dataset.hermesDesktopHost
  $shellChoice.set(null)
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('TreeGroup', () => {
  // Titlebar geometry (#112964): tabs sharing the native titlebar band are all
  // `no-drag`, so once the list overflows they can cover every draggable pixel.
  // A window must keep a drag target that no tab can occupy — a fixed-width
  // handle OUTSIDE the scrolling tablist. When the tabs instead drop below the
  // window controls, the free band above them stays the (flexible) handle.
  describe('top-edge window drag handle', () => {
    const paneIds = ['terminal', 'terminal-2', 'terminal-3', 'terminal-4', 'terminal-5']

    function mountCrowdedStrip(titlebarWidth: number, placement = 'main') {
      $shellChoice.set(false)
      const disposers = paneIds.map(id =>
        registry.register({
          area: 'panes',
          data: { placement },
          id,
          render: () => <div>{id}</div>,
          title: id
        })
      )

      disposePane = () => disposers.forEach(dispose => dispose())
      vi.stubGlobal('CSS', { escape: (value: string) => value })
      vi.stubGlobal(
        'ResizeObserver',
        class {
          observe() {}
          unobserve() {}
          disconnect() {}
        }
      )
      // jsdom has no layout: give usePanelTitlebar real chrome rects so it
      // picks the tabs-in-titlebar layout (wide) or below-controls (narrow).
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this.matches('[data-titlebar-cluster="left"]')) {
          return { left: 0, right: 100 } as DOMRect
        }

        if (this.matches('[data-titlebar-cluster="right"]')) {
          return { left: titlebarWidth - 100, right: titlebarWidth } as DOMRect
        }

        return { left: 0, right: titlebarWidth, width: titlebarWidth } as DOMRect
      })
      const leftControls = globalThis.document.createElement('div')
      leftControls.dataset.titlebarCluster = 'left'
      const rightControls = globalThis.document.createElement('div')
      rightControls.dataset.titlebarCluster = 'right'
      globalThis.document.body.append(leftControls, rightControls)

      render(<TreeGroup leftEdge node={{ ...terminalGroup(false), panes: paneIds }} rightEdge topEdge />)

      const zone = container!.querySelector<HTMLElement>('[data-tree-group]')!
      expect(zone.querySelectorAll('[data-tree-tab]').length).toBe(paneIds.length)

      return {
        handles: [...zone.querySelectorAll<HTMLElement>('[data-window-drag-handle]')],
        strip: zone.querySelector<HTMLElement>('[data-zone-tabstrip]')!
      }
    }

    it.each(['zone', 'default'] as const)('preserves the saved %s hide-tabs preference', source => {
      mountCrowdedStrip(800, 'left')
      const originalDefault = $tabStripDefault.get()

      const node: GroupNode = {
        ...terminalGroup(false),
        panes: paneIds,
        tabStrip: source === 'zone' ? 'never' : undefined
      }

      try {
        if (source === 'default') {
          act(() => setTabStripDefault('never'))
        }

        const savedDefault = localStorage.getItem('hermes.desktop.tabStripDefault')
        render(<TreeGroup leftEdge node={node} rightEdge topEdge />)
        expect(container!.querySelector('[data-zone-tabstrip]')).toBeNull()
        expect(node.tabStrip).toBe(source === 'zone' ? 'never' : undefined)
        expect(localStorage.getItem('hermes.desktop.tabStripDefault')).toBe(savedDefault)
      } finally {
        act(() => setTabStripDefault(originalDefault))
      }
    })

    it('updates a mounted zone strip live when tabStripDefault changes', () => {
      mountCrowdedStrip(800, 'left')
      const originalDefault = $tabStripDefault.get()

      try {
        act(() => setTabStripDefault('auto'))
        render(<TreeGroup leftEdge node={{ ...terminalGroup(false), panes: paneIds, tabStrip: undefined }} rightEdge topEdge />)
        expect(container!.querySelector('[data-zone-tabstrip]')).not.toBeNull()

        act(() => setTabStripDefault('never'))
        expect(container!.querySelector('[data-zone-tabstrip]')).toBeNull()

        act(() => setTabStripDefault('always'))
        expect(container!.querySelector('[data-zone-tabstrip]')).not.toBeNull()
      } finally {
        act(() => setTabStripDefault(originalDefault))
      }
    })

    it('renders page controls inside their own panel in the normal tab space', () => {
      mountCrowdedStrip(800)
      act(() => {
        registry.register({
          area: 'panes',
          id: 'terminal',
          title: 'Kanban',
          data: {
            placement: 'main',
            headerVeto: true,
            headerContent: () => <button type="button">Board picker</button>
          },
          render: () => <div>Board content</div>
        })
      })
      const header = container!.querySelector<HTMLElement>('[data-panel-page-header]')!
      expect(header.textContent).toBe('Board picker')
      expect(header.closest('[data-tree-group]')?.getAttribute('data-tree-group')).toBe('terminal-zone')
      expect(header.querySelector('[data-slot="pane-tab"]')).not.toBeNull()
      expect(container!.querySelector('[data-zone-tabstrip]')).toBeNull()
    })

    // A page header (the Kanban board switcher + pinned board tabs) rides one
    // PaneTab. A normal tab's 12rem cap would squeeze every control into it and
    // turn the pinned tabs into a scroller on a wide window — it fills the row.
    it('lets the page-header tab fill the row while normal tabs stay capped', () => {
      mountCrowdedStrip(800)
      const normal = container!.querySelector<HTMLElement>('[data-tree-tab="terminal"]')!
      expect(normal.className.split(/\s+/)).toContain('max-w-48')
      act(() => {
        registry.register({
          area: 'panes',
          id: 'terminal',
          title: 'Kanban',
          data: {
            placement: 'main',
            headerVeto: true,
            headerContent: () => <button type="button">Board picker</button>
          },
          render: () => <div>Board content</div>
        })
      })
      const tab = container!.querySelector<HTMLElement>('[data-panel-page-header] [data-slot="pane-tab"]')!
      const classes = tab.className.split(/\s+/)
      expect(classes).not.toContain('max-w-48')
      expect(classes).toContain('max-w-none')
      expect(classes).toContain('flex-1')
      // A full-row tab keeps no tab-level no-drag: the redesign header is the
      // window's drag band, so its empty space must still move the window.
      // Normal tabs keep their carve-out.
      expect(normal.className.split(/\s+/)).toContain('[-webkit-app-region:no-drag]')
      expect(classes).not.toContain('[-webkit-app-region:no-drag]')
      expect(classes).toContain('[-webkit-app-region:unset]')
      // Still the active tab: same surface and theme-primary underline.
      expect(tab.getAttribute('data-active')).toBe('true')
      expect(tab.className).toContain('shadow-[inset_0_-2px_0_var(--pane-tab-active-accent,var(--theme-primary))]')
    })

    it('keeps a fixed drag handle outside the tablist when tabs share the titlebar', () => {
      const { handles } = mountCrowdedStrip(800)
      const fixed = handles.filter(handle => !handle.closest('[role="tablist"]') && handle.style.width !== '')

      expect(fixed.length).toBeGreaterThan(0)
    })

    // #136275: the reservations are physical but the header row follows the text direction, so each
    // end spacer must take the reservation of the edge it lands on under dir=rtl (jsdom has no layout:
    // this pins the classes; the mirrored layout itself was checked in the Electron app).
    it('swaps each spacer to the physical reservation of its edge under rtl', () => {
      mountCrowdedStrip(800)
      const header = container!.querySelector<HTMLElement>('[data-panel-header]')!
      const start = header.firstElementChild!
      const end = header.lastElementChild!

      expect(start.classList.contains('w-[var(--panel-titlebar-left,100%)]')).toBe(true)
      expect(start.classList.contains('rtl:w-[var(--panel-titlebar-right,100%)]')).toBe(true)
      expect(end.classList.contains('w-[var(--panel-titlebar-right,0px)]')).toBe(true)
      expect(end.classList.contains('rtl:w-[var(--panel-titlebar-left,0px)]')).toBe(true)
    })

    // The strip is the drag container (data-window-drag); styles.css carves the
    // controls inside it. The pane body below must contain no drag chrome at all,
    // so no scrolled content can ever annotate a no-drag region over the header.
    it('keeps the strip and its handle in the header, out of the pane body', () => {
      mountCrowdedStrip(800)
      const zone = container!.querySelector<HTMLElement>('[data-tree-group]')!
      const header = zone.querySelector<HTMLElement>('[data-panel-header]')!
      const body = header.nextElementSibling as HTMLElement
      const strip = zone.querySelector<HTMLElement>('[data-zone-tabstrip]')!

      expect(strip.getAttribute('data-window-drag')).toBe('')
      expect(header.querySelector('[data-window-drag-handle]')).not.toBeNull()
      expect(header.contains(strip)).toBe(true)
      expect(body.contains(strip)).toBe(false)
      expect(body.querySelector('[data-window-drag]')).toBeNull()
      expect(body.querySelector('[data-window-drag-handle]')).toBeNull()
    })
  })


  it('hides a keep-alive pane through hide/restore while a plain pane still parks', () => {
    const disposeBrowser = registry.register({
      area: 'panes',
      data: { lifecycleKeepAlive: true },
      id: 'terminal',
      title: 'Browser',
      render: () => <input data-live-page defaultValue="original" />
    })

    const disposePlain = registry.register({
      area: 'panes',
      id: 'plain',
      title: 'Plain',
      render: () => <input data-plain-page defaultValue="original" />
    })

    disposePane = () => {
      disposeBrowser()
      disposePlain()
    }

    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubResizeObserver()

    const both: GroupNode = { ...terminalGroup(false), panes: ['terminal', 'plain'] }

    render(<TreeGroup node={both} parentAxis="row" />)
    // Activate the plain tab once so it enters the hot-hidden cache too.
    render(<TreeGroup node={{ ...both, active: 'plain' }} parentAxis="row" />)
    render(<TreeGroup node={both} parentAxis="row" />)
    const page = container!.querySelector<HTMLInputElement>('[data-live-page]')!
    page.value = 'unsaved page state'
    expect(container!.querySelector('[data-plain-page]')).not.toBeNull()
    expect(toggle('Hide')).not.toBeNull()

    render(<TreeGroup node={{ ...both, minimized: true }} parentAxis="row" />)
    // The guest stays mounted (same node, same state) but hidden and inert;
    // the ordinary pane parks exactly as before.
    expect(container!.querySelector('[data-live-page]')).toBe(page)
    expect(page.closest('[data-pane-hidden]')?.hasAttribute('inert')).toBe(true)
    expect(container!.querySelector('[data-plain-page]')).toBeNull()

    render(<TreeGroup node={both} parentAxis="row" />)
    expect(container!.querySelector('[data-live-page]')).toBe(page)
    expect(page.value).toBe('unsaved page state')
    expect(page.closest('[data-pane-hidden]')).toBeNull()
  })

  it('keeps a top-edge strip inside its panel and yields native drag while moving a pane', () => {
    disposePane = registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'terminal',
      title: 'Terminal',
      render: () => <div>Terminal</div>
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      }
    )
    render(<TreeGroup leftEdge node={terminalGroup(false)} rightEdge topEdge />)
    const zone = container!.querySelector('[data-tree-group]')!
    const strip = zone.querySelector<HTMLElement>('[data-zone-tabstrip]')!
    const header = zone.querySelector<HTMLElement>('[data-panel-header]')!
    expect(strip.closest('[data-tree-group]')).toBe(zone)
    expect(header.contains(strip)).toBe(true)
    expect(zone.querySelectorAll('[data-window-drag-handle]').length).toBeGreaterThan(0)
    act(() => $treeDragging.set('terminal'))
    expect(strip.style).toHaveProperty('WebkitAppRegion', 'no-drag')
    act(() => $treeDragging.set(null))
    expect(strip.style).toHaveProperty('WebkitAppRegion', '')
  })

  // A pane's live tab label is a React element (the terminal's
  // locale-following title), so the zone menu's accessible name must come
  // from the string form, never the element ("Zone options for [object
  // Object]").
  it.each([
    ['its string label', { tabTitleText: () => 'Terminal' }, 'Terminal'],
    ['its registered title without one', {}, 'Shell']
  ])('names the body zone menu from %s when the tab label is an element', (_case, chrome, expected) => {
    disposePane = registry.register({
      area: 'panes',
      data: { placement: 'main', tabTitle: () => <span>Live label</span>, ...chrome },
      id: 'terminal',
      title: 'Shell',
      render: () => <div>Terminal</div>
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubResizeObserver()
    render(<TreeGroup leftEdge node={terminalGroup(false)} rightEdge topEdge />)

    const body = container!.querySelector<HTMLElement>('[data-zone-body="terminal-zone"]')!
    expect(body.getAttribute('aria-label')).toBe(`Zone options for ${expected}`)
  })

  // The invariant behind the shared eligibility predicate
  // (hostsSessionDropTarget): a session or new-session drag must paint the
  // SAME zones either drag resolver would accept, and stay dark everywhere
  // else. Standing chrome (terminal) is always dark; a zone hosting a chat
  // strip (workspace) paints for both sentinels; with no session-drag active
  // nothing paints even over an eligible zone.
  describe('session-drop overlay eligibility (one truth with the resolvers)', () => {
    const groupFor = (panes: string[], id = 'zone-a'): GroupNode => ({
      active: panes[0]!,
      id,
      minimized: false,
      panes,
      type: 'group'
    })

    const sheet = () => globalThis.document.querySelector('[data-tree-group="zone-a"] .pointer-events-none.absolute')

    async function withDragging(dragging: null | string, run: () => void) {
      await act(async () => {
        $treeDragging.set(dragging)
      })

      try {
        run()
      } finally {
        await act(async () => {
          $treeDragging.set(null)
        })
      }
    }

    it('stays dark over standing chrome (terminal) during a new-session drag', async () => {
      disposePane = registry.register({
        area: 'panes',
        data: { height: '12rem' },
        id: 'terminal',
        render: () => <div>Terminal</div>,
        title: 'Terminal'
      })
      vi.stubGlobal('CSS', { escape: (value: string) => value })

      render(<TreeGroup node={terminalGroup(false)} parentAxis="column" />)

      await withDragging(NEW_SESSION_DRAG, () => {
        expect(sheet()).toBeNull()
      })
    })

    it('lights a chat-strip zone for BOTH session and new-session drags, and only then', async () => {
      disposePane = registry.register({
        area: 'panes',
        data: {},
        id: 'workspace',
        render: () => <div>Chat</div>,
        title: 'Hermes'
      })
      vi.stubGlobal('CSS', { escape: (value: string) => value })

      render(<TreeGroup node={groupFor(['workspace'])} parentAxis="column" />)

      await withDragging(null, () => {
        expect(sheet()).toBeNull()
      })

      await withDragging(SESSION_TILE_DRAG, () => {
        expect(sheet()).not.toBeNull()
      })

      await withDragging(NEW_SESSION_DRAG, () => {
        expect(sheet()).not.toBeNull()
      })
    })
  })

  // #92500: a zone with no visible header (strip hidden) strands its pane with
  // no Close anywhere on screen. The BODY must serve the same right-click zone
  // menu the strip carries, so Close/Minimize stay reachable from the pane's
  // own content.
  // The redesigned shell rounds only a panel row's OUTER corners, so a zone
  // must name exactly the window edges it touches, plus the pane it shows.
  it('marks only the window edges the zone touches', () => {
    disposePane = registry.register({
      area: 'panes',
      data: { height: '12rem' },
      id: 'terminal',
      render: () => <div>Terminal</div>,
      title: 'Terminal'
    })

    render(<TreeGroup leftEdge node={terminalGroup(false)} parentAxis="row" topEdge />)

    const zone = globalThis.document.querySelector<HTMLElement>('[data-tree-group="terminal-zone"]')!

    expect(zone.dataset.windowTop).toBe('true')
    expect(zone.dataset.windowStart).toBe('true')
    expect(zone.dataset.windowEnd).toBeUndefined()
    expect(zone.dataset.zonePane).toBe('terminal')
  })

  it('opens the zone menu from ordinary pane body content', () => {
    disposePane = registry.register({
      area: 'panes',
      data: { height: '12rem' },
      id: 'terminal',
      render: () => <div>Terminal</div>,
      title: 'Terminal'
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubMenuDomApis()

    render(<TreeGroup node={terminalGroup(false)} parentAxis="column" />)

    const body = globalThis.document.querySelector(`[data-zone-body="terminal-zone"] .relative.min-h-0`)

    expect(body).not.toBeNull()

    // Radix opens the ContextMenu from the contextmenu event; the pointerdown
    // that precedes a real right-click only matters for touch/pen long-press.
    fireEvent.contextMenu(body!, { button: 2 })

    // The zone's own Close (plus the terminal pane's domain menu may carry its
    // own close-flavored row) — what matters is that the BODY opens A menu
    // offering a Close verb.
    expect(screen.getAllByRole('menuitem', { name: /close/i }).length).toBeGreaterThan(0)
    expect(screen.getByRole('menuitem', { name: /new (chat|session)/i })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /settings/i })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /reload/i })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /update/i })).toBeNull()
  })

  // A redesign page draws no tab strip, so the body menu's disabled tab verbs
  // and strip toggle would be dead rows there; Classic keeps them, and so does
  // a redesign zone that does strip. Close verbs that still close something,
  // and the app actions, stay in both shells.
  const closeRows = () =>
    screen
      .getAllByRole('menuitem')
      .filter(item => /^close/i.test(item.textContent?.trim() ?? ''))
      .map(item => `${item.textContent?.trim()}${item.hasAttribute('data-disabled') ? ' (disabled)' : ''}`)

  const allClose = ['Close', 'Close others', 'Close to the right', 'Close all']

  it.each([
    {
      setup: 'uncloseable page',
      panes: [{ headerVeto: true, id: 'page', uncloseable: true }],
      redesign: [],
      redesignToggle: false,
      classic: ['Close others (disabled)', 'Close to the right (disabled)', 'Close all (disabled)']
    },
    {
      setup: 'closeable page',
      panes: [{ headerVeto: true, id: 'terminal', uncloseable: false }],
      redesign: ['Close', 'Close all'],
      redesignToggle: false,
      classic: ['Close', 'Close others (disabled)', 'Close to the right (disabled)', 'Close all']
    },
    {
      setup: 'two panes',
      panes: [
        { headerVeto: false, id: 'terminal', uncloseable: false },
        { headerVeto: false, id: 'logs', uncloseable: false }
      ],
      redesign: allClose,
      redesignToggle: true,
      classic: allClose
    }
  ])(
    'keeps only live close rows in the redesign pane body menu ($setup)',
    ({ panes, redesign, redesignToggle, classic }) => {
      vi.stubGlobal('CSS', { escape: (value: string) => value })
      stubMenuDomApis()

      const disposers = panes.map(({ headerVeto, id, uncloseable }) =>
        registry.register({
          area: 'panes',
          data: { headerVeto, height: '12rem', uncloseable },
          id,
          render: () => <div>{id}</div>,
          title: id
        })
      )

      disposePane = () => disposers.forEach(dispose => dispose())

      const node: GroupNode = {
        active: panes[0].id,
        id: 'body-zone',
        panes: panes.map(pane => pane.id),
        type: 'group'
      }

      for (const [portal, expected] of [
        [true, redesign],
        [false, classic]
      ] as const) {
        $shellChoice.set(portal)
        // The layout tree is per interface mode, so seat it after choosing the shell.
        $layoutTree.set(node)
        render(<TreeGroup node={node} parentAxis="column" />)
        fireEvent.contextMenu(globalThis.document.querySelector(`[data-zone-body="body-zone"] .relative.min-h-0`)!, {
          button: 2
        })

        expect(closeRows()).toEqual(expected)
        expect(Boolean(screen.queryByRole('menuitem', { name: /^(show|hide) tabs/i }))).toBe(!portal || redesignToggle)
        expect(screen.getByRole('menuitem', { name: /new (chat|session)/i })).toBeTruthy()
        expect(screen.getByRole('menuitem', { name: /settings/i })).toBeTruthy()
        fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
      }

      $layoutTree.set(null)
    }
  )

  // Two docked plugin panes do get a tab strip in the redesign, so with it
  // hidden the body menu is the way to bring it back.
  it('keeps Show tabs in the redesign body menu of two docked panes with a hidden strip', () => {
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubMenuDomApis()
    $shellChoice.set(true)

    const disposers = ['plugin-a', 'plugin-b'].map(id =>
      registry.register({
        area: 'panes',
        data: { height: '12rem', placement: 'main' },
        id,
        render: () => <div>{id}</div>,
        title: id
      })
    )

    disposePane = () => disposers.forEach(dispose => dispose())

    const node: GroupNode = {
      active: 'plugin-a',
      id: 'dock-zone',
      panes: ['plugin-a', 'plugin-b'],
      tabStrip: 'never',
      type: 'group'
    }

    $layoutTree.set(node)
    render(<TreeGroup node={node} parentAxis="column" />)
    expect(globalThis.document.querySelector('[role="tablist"]')).toBeNull()
    fireEvent.contextMenu(globalThis.document.querySelector(`[data-zone-body="dock-zone"] .relative.min-h-0`)!, {
      button: 2
    })

    fireEvent.click(screen.getByRole('menuitem', { name: /^show tabs/i }))
    expect(($layoutTree.get() as GroupNode).tabStrip).toBe('always')
    $layoutTree.set(null)
  })

  // The strip's empty space is the ZONE's, not a tab's: it used to open the
  // active tab's whole menu (its own rows, Reload, Close, Close others...).
  it('opens the zone menu, not the active tab menu, from the strip gap', () => {
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubMenuDomApis()
    $shellChoice.set(false)

    const disposers = ['tool-a', 'tool-b'].map(id =>
      registry.register({
        area: 'panes',
        data: { placement: 'main', tabLead: () => <svg data-icon={id} />, tabMenuPrefix: () => <div role="menuitem">Pin {id}</div> },
        id,
        render: () => <div>{id}</div>,
        title: id
      })
    )

    disposePane = () => disposers.forEach(dispose => dispose())

    const node: GroupNode = { active: 'tool-b', id: 'gap-zone', panes: ['tool-a', 'tool-b'], tabStrip: 'always', type: 'group' }

    $layoutTree.set(node)
    render(<TreeGroup node={node} parentAxis="column" />)

    const rows = () => screen.getAllByRole('menuitem').map(item => item.textContent?.trim())

    fireEvent.contextMenu(globalThis.document.querySelector('[data-zone-tabstrip="gap-zone"]')!, { button: 2 })
    expect(rows()).not.toEqual(expect.arrayContaining(['Pin tool-b']))
    expect(rows()).not.toEqual(expect.arrayContaining(['Reload']))
    expect(rows().filter(row => /^close/i.test(row ?? ''))).toEqual(['Close all'])
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    // A tab still answers with its own menu, from its icon (an SVG) too.
    fireEvent.contextMenu(globalThis.document.querySelector('[data-tree-tab="tool-b"] svg[data-icon="tool-b"]')!, { button: 2 })
    expect(rows()).toEqual(expect.arrayContaining(['Pin tool-b', 'Reload', 'Close', 'Close others']))
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    // A touch hold opens the menu with no contextmenu event, so its own press
    // decides: a body hold after a gap right-click is the tab's menu again.
    vi.useFakeTimers()
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({ addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() })
    )
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'

    const hold = (target: Element) =>
      act(() => {
        fireEvent.pointerDown(target, { button: 0, pointerType: 'touch' })
        vi.advanceTimersByTime(800)
        fireEvent.pointerUp(target, { button: 0, pointerType: 'touch' })
      })

    fireEvent.contextMenu(globalThis.document.querySelector('[data-zone-tabstrip="gap-zone"]')!, { button: 2 })
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
    hold(screen.getByText('tool-b', { selector: '[data-zone-body] div' }))
    expect(rows()).toEqual(expect.arrayContaining(['Pin tool-b', 'Reload']))
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    // A tap INSIDE the (portaled) menu is not a new target: Close on the
    // inactive tab's menu closes that tab, not the active one.
    fireEvent.contextMenu(globalThis.document.querySelector('[data-tree-tab="tool-a"]')!, { button: 2 })

    const close = screen.getByRole('menuitem', { name: /^close$/i })

    fireEvent.pointerDown(close, { button: 0, pointerType: 'touch' })
    fireEvent.click(close)
    expect(($layoutTree.get() as GroupNode).panes).toEqual(['tool-b'])
    $layoutTree.set(null)
  })

  // The setter refuses to hide a zone's last visible tab, so the menu must not
  // offer that row (it used to, then toasted "Last tab stays").
  it('offers no Hide row for the zone last visible hide-only tab', () => {
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubMenuDomApis()
    $shellChoice.set(false)

    const disposers = ['chats', 'bots'].map(id =>
      registry.register({ area: 'panes', data: { hideOnly: true, placement: 'left' }, id, render: () => <div>{id}</div>, title: id })
    )

    disposePane = () => {
      disposers.forEach(dispose => dispose())
      $hiddenStripTabs.set(new Set())
      $hiddenTreePanes.set(new Set())
    }

    const node: GroupNode = { active: 'chats', id: 'side-zone', panes: ['chats', 'bots'], tabStrip: 'always', type: 'group' }

    $layoutTree.set(node)
    expect(setStripTabHidden('bots', true)).toBe(true)
    render(<TreeGroup node={node} parentAxis="row" />)
    fireEvent.contextMenu(globalThis.document.querySelector('[data-tree-tab="chats"]')!, { button: 2 })

    const rows = screen.getAllByRole('menuitem').map(item => item.textContent?.trim())

    expect(rows).toContain('Show bots')
    expect(rows).not.toContain('Hide chats')
    $layoutTree.set(null)
  })

  // iOS Safari sends no contextmenu for a touch hold on text; Radix opens the
  // body menu from its own pointer timer, over the native selection callout.
  it('leaves a browser touch hold on message text to the browser, but not on pane chrome', () => {
    vi.useFakeTimers()
    disposePane = registry.register({
      area: 'panes',
      data: { height: '12rem' },
      id: 'terminal',
      render: () => (
        <div>
          <span>Pane chrome</span>
          <div data-slot="aui_assistant-message-content">
            <p>Reply text</p>
          </div>
        </div>
      ),
      title: 'Terminal'
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({ addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() })
    )
    stubMenuDomApis()
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'

    render(<TreeGroup node={terminalGroup(false)} parentAxis="column" />)

    const hold = (target: Element) =>
      act(() => {
        fireEvent.pointerDown(target, { button: 0, pointerType: 'touch' })
        vi.advanceTimersByTime(800)
        fireEvent.pointerUp(target, { button: 0, pointerType: 'touch' })
      })

    hold(screen.getByText('Reply text'))
    expect(screen.queryByRole('menu')).toBeNull()

    hold(screen.getByText('Pane chrome'))
    expect(screen.getAllByRole('menuitem', { name: /close/i }).length).toBeGreaterThan(0)
  })
})

// Windows/Linux draw their own - □ × cluster; the cluster's fixed stage is a real DOM hit
// target. A `-webkit-app-region: drag` spacer painted over its rect makes the OS swallow every
// hover and press before the page sees them (the Chats dead-caption bug). macOS traffic lights
// are native, so the drag spacer stays for them.
describe('window-controls overlap drag spacer', () => {
  const VIEWPORT = { bottom: 768, height: 768, left: 0, right: 1024, top: 0, width: 1024, x: 0, y: 0 } as DOMRect

  function mountZone() {
    disposePane = registry.register({
      area: 'panes',
      data: { uncloseable: true },
      id: 'workspace',
      render: () => <div>Chats</div>,
      title: 'Chats'
    })
    $shellChoice.set(true)
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    vi.stubGlobal(
      'ResizeObserver',
      class {
        disconnect() {}
        observe() {}
        unobserve() {}
      }
    )
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => VIEWPORT)
    render(<TreeGroup node={group(['workspace'], { id: 'chats-zone' })} />)

    return container!.querySelector<HTMLElement>('[data-tree-group="chats-zone"]')!
  }

  afterEach(() => {
    $connection.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('paints no drag spacer over the renderer-drawn cluster, keeping only the layout padding', () => {
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      windowControls: { custom: true }
    }
    $connection.set({
      customWindowControls: true,
      isFullscreen: false,
      nativeChrome: { end: 144, start: 0, top: 34 },
      nativeOverlayWidth: 144,
      windowButtonPosition: null
    } as unknown as HermesConnection)

    const zone = mountZone()
    expect(zone.querySelector('[data-window-controls-drag]')).toBeNull()
    // The reservation still shifts layout out of the cluster's band (unchanged behavior).
    expect(zone.style.paddingTop).toBe('34px')
  })

  it('keeps the drag spacer under native macOS traffic lights', () => {
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {}
    $connection.set({
      customWindowControls: false,
      isFullscreen: false,
      nativeChrome: null,
      nativeOverlayWidth: 0,
      windowButtonPosition: { x: 11, y: 23 }
    } as unknown as HermesConnection)

    const zone = mountZone()
    const spacer = zone.querySelector<HTMLElement>('[data-window-controls-drag]')

    expect(spacer).not.toBeNull()
    expect(spacer!.className).toContain('[-webkit-app-region:drag]')
    expect(spacer!.style.width).toBe('69px')
  })
})
