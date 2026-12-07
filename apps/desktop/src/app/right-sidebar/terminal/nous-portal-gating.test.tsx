// @vitest-environment jsdom
import '@/store/keybinds'

import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

import { StatusItemRow } from '@/app/chat/composer/status-stack/status-row'
import { usePaletteContributions } from '@/app/command-palette/contrib'
import { registerLayoutPresets } from '@/app/contrib/layout-presets'
import { PortalPanelAddToolMenu } from '@/app/redesign/portal-tab-overflow'
import { $terminalInjection, $terminalTakeover, runInTerminal, setTerminalTakeover } from '@/app/right-sidebar/store'
import { PersistentTerminal, TerminalSlot } from '@/app/right-sidebar/terminal/persistent'
import { terminalPaletteToggle, toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { $activeTerminalId, $terminals, openAgentTerminal } from '@/app/right-sidebar/terminal/terminals'
import { useStatusbarItems } from '@/app/shell/hooks/use-statusbar-items'
import { LayoutPickerCard } from '@/components/assistant-ui/theme-picker/layout-picker-card'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutPicker } from '@/components/pane-shell/tree/renderer/layout-picker'
import { TreeSplit } from '@/components/pane-shell/tree/renderer/tree-split'
import { $layoutTree, isPaneVisible, togglePaneVisible } from '@/components/pane-shell/tree/store'
import { TooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { allKeybindActions, keybindActionAvailable } from '@/lib/keybinds/actions'
import { syncTerminalAvailability } from '@/lib/terminal-availability'
import { applyAppearance } from '@/store/appearance-apply'
import { setInterfaceMode } from '@/store/interface-mode'
import { applyDesktopLayoutPreset, layoutPickOpens, revealDesktopPane } from '@/store/pane-focus'
import { $shellChoice } from '@/store/shell-variant'

interface HostGlobalsWindow extends Window {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_HOST_TERMINAL__?: boolean
  __HERMES_UI_SURFACE__?: string
}

const hostWindow = () => window as HostGlobalsWindow

function setNousPortalBootstrap(disabled: boolean): void {
  const win = hostWindow()

  win.__HERMES_UI_SURFACE__ = 'webapp'
  win.__HERMES_AUTH_REQUIRED__ = true

  if (disabled) {
    win.__HERMES_HOST_TERMINAL__ = false
  } else {
    delete win.__HERMES_HOST_TERMINAL__
  }

  syncTerminalAvailability()
}

function clearHostGlobals(): void {
  const win = hostWindow()

  delete win.__HERMES_UI_SURFACE__
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_HOST_TERMINAL__
  delete window.document.documentElement.dataset.hermesDesktopHost
  syncTerminalAvailability()
}

const routerWrapper = ({ children }: { children: ReactNode }) => createElement(MemoryRouter, null, children)

function withProviders(node: ReactNode) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <TooltipProvider>{node}</TooltipProvider>
    </I18nProvider>
  )
}

function PaletteProbe({ onRows }: { onRows: (ids: string[]) => void }) {
  onRows(usePaletteContributions().map(row => row.id))

  return null
}

const disposers: Array<() => void> = []

beforeAll(() => {
  registerLayoutPresets()
})

beforeEach(() => {
  clearHostGlobals()
  $shellChoice.set(true)
  setInterfaceMode('advanced')
  setTerminalTakeover(false)
  $terminalInjection.set(null)
  $terminals.set([])
  $activeTerminalId.set(null)
})

afterEach(() => {
  cleanup()
  clearHostGlobals()
  disposers.splice(0).forEach(dispose => dispose())
  $shellChoice.set(null)
  setTerminalTakeover(false)
  $terminalInjection.set(null)
  $terminals.set([])
  $activeTerminalId.set(null)
  $layoutTree.set(null)
  vi.restoreAllMocks()
})

describe('Nous Portal terminal gating across UI surfaces', () => {
  it('hides Terminal in PortalPanelAddToolMenu on Nous Portal while keeping it on self-hosted Webapp ($portalShell)', async () => {
    setNousPortalBootstrap(true)
    const first = render(withProviders(<PortalPanelAddToolMenu groupId="tools" />))

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Open in this panel' }))

    expect(await screen.findByText('Files')).toBeTruthy()
    expect(screen.queryByText('Browser')).toBeTruthy()
    expect(screen.queryByText('Review')).toBeTruthy()
    expect(screen.queryByText('Terminal')).toBeNull()
    first.unmount()

    setNousPortalBootstrap(false)
    render(withProviders(<PortalPanelAddToolMenu groupId="tools" />))

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Open in this panel' }))

    expect(await screen.findByText('Terminal')).toBeTruthy()
  })

  it('hides Terminal deck in LayoutPicker and Elite card in LayoutPickerCard on Nous Portal', () => {
    setNousPortalBootstrap(true)
    const picker = render(withProviders(<LayoutPicker />))

    expect(screen.getByText('Default')).toBeTruthy()
    expect(screen.getByText('Basic')).toBeTruthy()
    expect(screen.queryByText('Terminal deck')).toBeNull()
    picker.unmount()

    const card = render(withProviders(<LayoutPickerCard onContinue={() => true} />))

    expect(screen.getByRole('button', { name: /Basic/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Elite/ })).toBeNull()
    card.unmount()

    setNousPortalBootstrap(false)
    const selfHostedPicker = render(withProviders(<LayoutPicker />))

    expect(screen.getByText('Terminal deck')).toBeTruthy()
    selfHostedPicker.unmount()

    render(withProviders(<LayoutPickerCard onContinue={() => true} />))
    expect(screen.getByRole('button', { name: /Elite/ })).toBeTruthy()
  })

  it('omits the terminal statusbar item on Nous Portal and preserves it on self-hosted Webapp', () => {
    const props = {
      agentsOpen: false,
      changeSessionCwd: async () => undefined,
      chatOpen: true,
      commandCenterOpen: false,
      extraLeftItems: [],
      extraRightItems: [],
      freshDraftReady: false,
      gatewayState: 'ready',
      inferenceStatus: null,
      openAgents: () => undefined,
      openCommandCenterSection: () => undefined,
      requestGateway: async () => undefined as never,
      statusSnapshot: null,
      toggleCommandCenter: () => undefined
    }

    setNousPortalBootstrap(true)
    const cloud = renderHook(() => useStatusbarItems(props), { wrapper: routerWrapper })

    expect(cloud.result.current.statusbarItems.find(item => item.id === 'terminal')).toBeUndefined()
    cloud.unmount()

    setNousPortalBootstrap(false)
    const selfHosted = renderHook(() => useStatusbarItems(props), { wrapper: routerWrapper })

    expect(selfHosted.result.current.statusbarItems.find(item => item.id === 'terminal')).toBeDefined()
  })

  it('gates terminal keybind actions and command palette toggle on Nous Portal', () => {
    const terminalActions = [
      'view.showTerminal',
      'view.newTerminal',
      'view.nextTerminal',
      'view.prevTerminal',
      'view.closeTerminal'
    ]

    setNousPortalBootstrap(true)
    const disposeCloud = registry.register(terminalPaletteToggle)

    for (const id of terminalActions) {
      expect(keybindActionAvailable(id)).toBe(false)
      expect(allKeybindActions().some(action => action.id === id)).toBe(false)
    }

    let cloudRows: string[] = []
    const cloudPalette = render(<PaletteProbe onRows={ids => (cloudRows = ids)} />)

    expect(cloudRows).not.toContain('view.showTerminal')
    cloudPalette.unmount()
    disposeCloud()

    setNousPortalBootstrap(false)
    disposers.push(registry.register(terminalPaletteToggle))

    for (const id of terminalActions) {
      expect(keybindActionAvailable(id)).toBe(true)
      expect(allKeybindActions().some(action => action.id === id)).toBe(true)
    }

    let selfHostedRows: string[] = []

    render(<PaletteProbe onRows={ids => (selfHostedRows = ids)} />)
    expect(selfHostedRows).toContain('view.showTerminal')
  })

  it('keeps toggleTerminalPane, runInTerminal, focus_pane(terminal), and terminal-deck inert on Nous Portal', () => {
    $layoutTree.set(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['terminal'], { active: 'terminal', id: 'grp-terminal' })
      ])
    )
    if (isPaneVisible('terminal')) {
      togglePaneVisible('terminal')
    }

    expect(isPaneVisible('terminal')).toBe(false)
    setNousPortalBootstrap(true)

    toggleTerminalPane()
    expect(isPaneVisible('terminal')).toBe(false)
    expect($terminalTakeover.get()).toBe(false)

    runInTerminal('echo hi')
    expect($terminalTakeover.get()).toBe(false)
    expect($terminalInjection.get()).toBeNull()

    expect(revealDesktopPane('terminal')).toBe(false)
    expect($terminalTakeover.get()).toBe(false)

    expect(layoutPickOpens('terminal-deck')).not.toContain('terminal')
    expect(applyDesktopLayoutPreset('terminal-deck')).toBe(false)

    const appearance = applyAppearance({ layout: 'terminal-deck' })

    expect(appearance.success).toBe(false)

    if (!appearance.success) {
      expect(appearance.available).not.toContain('terminal-deck')
    }
  })

  it('does not spawn a shell or strand other panes when persisted terminalTakeover or layoutTree carries terminal', async () => {
    const start = vi.fn()

    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 300,
      height: 300,
      left: 0,
      right: 600,
      toJSON: () => ({}),
      top: 0,
      width: 600,
      x: 0,
      y: 0
    })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { terminal: { start } }
    })
    setNousPortalBootstrap(true)
    setTerminalTakeover(true)

    disposers.push(
      registry.registerMany([
        {
          area: 'panes',
          data: { placement: 'main', uncloseable: true },
          id: 'workspace',
          render: () => <div data-testid="workspace-pane">Chat</div>,
          title: 'Workspace'
        },
        {
          area: 'panes',
          data: { placement: 'right', collapsible: true },
          id: 'files',
          render: () => <div data-testid="files-pane">Files</div>,
          title: 'Files'
        }
      ])
    )

    const persistedTree = split('row', [
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      split('column', [
        group(['files'], { active: 'files', id: 'grp-files' }),
        group(['terminal'], { active: 'terminal', id: 'grp-terminal' })
      ])
    ])

    await act(async () => {
      render(
        withProviders(
          <>
            <TreeSplit node={persistedTree} />
            <TerminalSlot />
            <PersistentTerminal onAddSelectionToChat={() => undefined} />
          </>
        )
      )
    })

    expect(screen.getByTestId('workspace-pane')).toBeTruthy()
    expect(screen.getByTestId('files-pane')).toBeTruthy()
    expect(screen.queryByText('Terminal')).toBeNull()
    expect($terminals.get()).toEqual([])
    expect(start).not.toHaveBeenCalled()
  })

  it('omits background-task row activation on Nous Portal while keeping Stop and Dismiss working', () => {
    const onStop = vi.fn()
    const onDismiss = vi.fn()

    setNousPortalBootstrap(true)
    const { rerender } = render(
      withProviders(
        <StatusItemRow
          item={{ id: 'bg-1', state: 'running', title: 'pnpm dev', type: 'background' }}
          onDismiss={onDismiss}
          onStop={onStop}
        />
      )
    )

    const runningRow = screen.getByText('pnpm dev').closest('[data-slot="status-row"]')

    expect(runningRow?.getAttribute('role')).toBeNull()
    fireEvent.click(runningRow!)
    expect($terminals.get()).toEqual([])
    expect($terminalTakeover.get()).toBe(false)

    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(onStop).toHaveBeenCalledWith('bg-1')

    rerender(
      withProviders(
        <StatusItemRow
          item={{ id: 'bg-2', state: 'done', title: 'pytest', type: 'background' }}
          onDismiss={onDismiss}
          onStop={onStop}
        />
      )
    )
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(onDismiss).toHaveBeenCalledWith('bg-2')

    openAgentTerminal('bg-3', 'direct-call')
    expect($terminals.get()).toEqual([])
    expect($terminalTakeover.get()).toBe(false)
  })
})
