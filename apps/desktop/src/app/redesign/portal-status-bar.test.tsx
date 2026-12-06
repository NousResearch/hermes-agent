import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { STATUSBAR_WAITING, type StatusbarItem } from '@/app/shell/statusbar-controls'
import { $browserShortViewport, $virtualKeyboardOpen } from '@/lib/browser-viewport'
import { setInterfaceMode } from '@/store/interface-mode'
import { setPortalStatusBarOpen } from '@/store/portal-status-bar'
import { $shellChoice } from '@/store/shell-variant'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import {
  PortalStatusBar,
  PortalStatusBarItems,
  PortalSystemStatus,
  statusBarItems,
  systemStatusItems
} from './portal-status-bar'

const item = (id: string, extra: Partial<StatusbarItem> = {}): StatusbarItem => ({ id, label: id, ...extra })

const BAR = [
  item('command-center'),
  item('workspace-cwd'),
  item('gateway-health'),
  item('agents'),
  item('context-usage', { label: STATUSBAR_WAITING, toggleLabel: 'Context usage' }),
  item('cache-hit-rate', { toggleLabel: 'Cache hit rate' }),
  item('session-timer', { hidden: true }),
  item('approval-mode', { toggleLabel: 'Approval mode' }),
  item('terminal'),
  item('version-client'),
  item('some-plugin:item')
]

const PLUGINS = new Set(['some-plugin:item'])

const ids = (items: readonly StatusbarItem[]) => items.map(entry => entry.id)

describe('the redesign’s split of the statusbar', () => {
  it('puts the chat’s readouts on the bar, workspace first, then plugins’, update pill last, without waiting or hidden ones', () => {
    expect(ids(statusBarItems(BAR, PLUGINS))).toEqual([
      'workspace-cwd',
      'cache-hit-rate',
      'approval-mode',
      'some-plugin:item',
      'version-client'
    ])
  })

  it('includes Nous Portal plan-usage, prompt-cache, and system-resources on the bar in bar order', () => {
    const withReadouts = [
      ...BAR,
      item('prompt-cache', { label: 'Cache live · 4m', toggleLabel: 'Prompt cache' }),
      item('plan-usage', { label: 'Today 42%', toggleLabel: 'Plan usage' }),
      item('system-resources', { label: 'GPU 34%', toggleLabel: 'System resources' })
    ]

    expect(ids(statusBarItems(withReadouts, PLUGINS))).toEqual([
      'workspace-cwd',
      'cache-hit-rate',
      'prompt-cache',
      'plan-usage',
      'system-resources',
      'approval-mode',
      'some-plugin:item',
      'version-client'
    ])
    expect(ids(systemStatusItems(withReadouts, PLUGINS, true))).toEqual(['agents'])
    expect(ids(systemStatusItems(withReadouts, PLUGINS, false))).toEqual(
      expect.arrayContaining(['prompt-cache', 'plan-usage', 'system-resources'])
    )
  })

  it('keeps a readout the user hid in classic off the bar', () => {
    expect(ids(statusBarItems(BAR, PLUGINS, ['cache-hit-rate', 'approval-mode']))).toEqual([
      'workspace-cwd',
      'some-plugin:item',
      'version-client'
    ])
  })

  it('keeps everything else in the System popover, minus what the chrome already carries', () => {
    expect(ids(systemStatusItems(BAR, PLUGINS, true))).toEqual(['agents'])
  })

  it('closes the bar with the update pills, app then backend, even when the user hid them', () => {
    const pills = [
      item('version-backend', { lockedVisible: true, toggleLabel: 'Backend version' }),
      item('version-client', { lockedVisible: true, toggleLabel: 'App version' }),
      ...BAR.filter(entry => entry.id !== 'version-client')
    ]

    expect(ids(statusBarItems(pills, PLUGINS, ['version-client', 'version-backend'])).slice(-2)).toEqual([
      'version-client',
      'version-backend'
    ])
  })
  it('returns the bar’s items to the popover while it is collapsed', () => {
    expect(ids(systemStatusItems(BAR, PLUGINS, false))).toEqual([
      'workspace-cwd',
      'agents',
      'context-usage',
      'cache-hit-rate',
      'session-timer',
      'approval-mode',
      'version-client',
      'some-plugin:item'
    ])
  })
})

describe('a readout the classic bar hid', () => {
  afterEach(() => {
    cleanup()
    $statusbarHiddenIds.set([])
  })

  it('stays off the redesign’s bar', () => {
    $statusbarHiddenIds.set(['approval-mode'])

    render(
      <MemoryRouter>
        <PortalStatusBarItems contributed={PLUGINS} items={BAR} />
      </MemoryRouter>
    )

    expect(screen.queryByText('approval-mode')).toBeNull()
    expect(screen.getByText('workspace-cwd')).toBeTruthy()
  })
})

describe('a viewport the responsive CSS hides the bar on', () => {
  beforeEach(() => {
    $shellChoice.set(true)
    setInterfaceMode('advanced')
    setPortalStatusBarOpen(true)
    $statusbarHiddenIds.set([])
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    $browserShortViewport.set(false)
    $virtualKeyboardOpen.set(false)
    setInterfaceMode('simple')
    setPortalStatusBarOpen(true)
    $shellChoice.set(null)
  })

  const stubViewport = (hidden: boolean) =>
    vi.stubGlobal(
      'matchMedia',
      vi.fn(() => ({ addEventListener: vi.fn(), matches: hidden, removeEventListener: vi.fn() }))
    )

  it('moves the bar’s readouts into the System popover', () => {
    stubViewport(true)

    render(
      <MemoryRouter>
        <PortalSystemStatus contributed={PLUGINS} items={BAR} />
      </MemoryRouter>
    )

    expect(screen.getByText('workspace-cwd')).toBeTruthy()
    expect(screen.getByText('Approval mode')).toBeTruthy()
    expect(screen.getByText('some-plugin:item')).toBeTruthy()
  })

  it('leaves them off the popover while the bar is on screen', () => {
    stubViewport(false)

    render(
      <MemoryRouter>
        <PortalSystemStatus contributed={PLUGINS} items={BAR} />
      </MemoryRouter>
    )

    expect(screen.queryByText('workspace-cwd')).toBeNull()
    expect(screen.queryByText('Approval mode')).toBeNull()
  })

  it.each([
    ['short viewport', $browserShortViewport],
    ['raised keyboard', $virtualKeyboardOpen]
  ])('moves them into the popover while a browser %s hides the bar', (_signal, hidesBar) => {
    stubViewport(false)

    render(
      <MemoryRouter>
        <PortalSystemStatus contributed={PLUGINS} items={BAR} />
      </MemoryRouter>
    )

    expect(screen.queryByText('workspace-cwd')).toBeNull()
    act(() => hidesBar.set(true))
    expect(screen.getByText('workspace-cwd')).toBeTruthy()
    expect(screen.getByText('Approval mode')).toBeTruthy()
    act(() => hidesBar.set(false))
    expect(screen.queryByText('workspace-cwd')).toBeNull()
  })
})

describe('right-clicking the redesign’s status bar', () => {
  beforeAll(() => {
    stubResizeObserver()
    stubMenuDomApis()
  })

  beforeEach(() => {
    $shellChoice.set(true)
    setInterfaceMode('advanced')
    setPortalStatusBarOpen(true)
    $statusbarHiddenIds.set([])
  })

  afterEach(() => {
    cleanup()
    $statusbarHiddenIds.set([])
    setInterfaceMode('simple')
    setPortalStatusBarOpen(true)
    $shellChoice.set(null)
  })

  /** Radix opens a ContextMenu on contextmenu after a pointerdown positions it. */
  const openContextMenu = (target: HTMLElement) => {
    fireEvent.pointerDown(target, { button: 2, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.contextMenu(target, { button: 2 })
  }

  it('hides and restores a chip from the bar’s menu, even once no chip is left', async () => {
    render(
      <MemoryRouter>
        <PortalStatusBar>
          <PortalStatusBarItems contributed={new Set()} items={[item('workspace-cwd', { toggleLabel: 'Workspace' })]} />
        </PortalStatusBar>
      </MemoryRouter>
    )

    openContextMenu(screen.getByText('workspace-cwd'))

    const row = await screen.findByRole('menuitemcheckbox', { name: 'Workspace' })
    expect(row.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(row)

    expect($statusbarHiddenIds.get()).toContain('workspace-cwd')
    expect(screen.queryByText('workspace-cwd')).toBeNull()

    // The bar is now only its toggle; right-clicking it still reaches the menu.
    fireEvent.keyDown(document.body, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menuitemcheckbox')).toBeNull())

    openContextMenu(screen.getByRole('button', { name: 'Collapse status bar' }))

    const restore = await screen.findByRole('menuitemcheckbox', { name: 'Workspace' })
    expect(restore.getAttribute('aria-checked')).toBe('false')
    fireEvent.click(restore)

    expect($statusbarHiddenIds.get()).not.toContain('workspace-cwd')
    expect(screen.getByText('workspace-cwd')).toBeTruthy()
  })

  it('toggles a contributed item but will not hide a locked one', async () => {
    render(
      <MemoryRouter>
        <PortalStatusBar>
          <PortalStatusBarItems
            contributed={new Set(['plugin-meter', 'plugin-locked'])}
            items={[
              item('workspace-cwd', { toggleLabel: 'Workspace' }),
              item('plugin-meter', { label: 'Plugin meter', toggleLabel: 'Plugin meter' }),
              item('plugin-locked', { label: 'Update pill', toggleLabel: 'Update pill', lockedVisible: true })
            ]}
          />
        </PortalStatusBar>
      </MemoryRouter>
    )

    openContextMenu(screen.getByText('workspace-cwd'))

    const plugin = await screen.findByRole('menuitemcheckbox', { name: 'Plugin meter' })
    fireEvent.click(plugin)

    expect($statusbarHiddenIds.get()).toContain('plugin-meter')

    // Scoped to the strip: the menu is still open and repeats the label on its row.
    const strip = document.querySelector('[data-slot="portal-status-bar-items"]') as HTMLElement
    expect(within(strip).queryByText('Plugin meter')).toBeNull()

    const locked = screen.getByRole('menuitemcheckbox', { name: 'Update pill' })
    expect(locked.getAttribute('data-disabled')).not.toBeNull()
    expect(locked.getAttribute('aria-checked')).toBe('true')
  })
})

describe('Simple mode hides the redesign status bar', () => {
  beforeEach(() => {
    $shellChoice.set(true)
    setInterfaceMode('simple')
    setPortalStatusBarOpen(true)
  })

  afterEach(() => {
    cleanup()
    setPortalStatusBarOpen(true)
    $shellChoice.set(null)
  })

  it('renders neither the bar nor its toggle icon and clears the frame attribute in Simple mode', () => {
    render(
      <MemoryRouter>
        <PortalStatusBar>
          <PortalStatusBarItems contributed={new Set()} items={[item('workspace-cwd', { toggleLabel: 'Workspace' })]} />
        </PortalStatusBar>
      </MemoryRouter>
    )

    expect(document.querySelector('[data-slot="portal-status-bar"]')).toBeNull()
    expect(document.querySelector('[data-slot="portal-status-bar-toggle"]')).toBeNull()
    expect(document.documentElement.hasAttribute('data-portal-status-bar')).toBe(false)
  })

  it('surfaces bar readouts inside PortalSystemStatus while Simple mode hides the bar', () => {
    render(
      <MemoryRouter>
        <PortalSystemStatus contributed={PLUGINS} items={BAR} />
      </MemoryRouter>
    )

    expect(screen.getByText('workspace-cwd')).toBeTruthy()
    expect(screen.getByText('some-plugin:item')).toBeTruthy()
  })
})
