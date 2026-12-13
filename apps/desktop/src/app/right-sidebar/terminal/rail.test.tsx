import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connections'
import { setInterfaceMode } from '@/store/interface-mode'
import { $bindings } from '@/store/keybinds'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { $terminalTakeover } from '../store'

import { TerminalRail } from './rail'
import { $activeTerminalId, $terminals } from './terminals'

describe('TerminalRail', () => {
  beforeEach(() => {
    $terminals.set([{ auto: true, cwd: 'C:\\repo', id: 'term-1', kind: 'user', title: 'PowerShell' }])
    $activeTerminalId.set('term-1')
    $bindings.set({ ...$bindings.get(), 'view.showTerminal': ['ctrl+`'] })
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    $layoutTree.set(null)
    $shellChoice.set(null)
    $terminals.set([])
    $activeTerminalId.set(null)
  })

  it.each([true, false])('labels the redesigned shell toolbar and retains classic tabs (%s)', redesigned => {
    $shellChoice.set(redesigned)
    render(<TerminalRail />)
    expect(screen.getByRole('tablist').getAttribute('aria-orientation')).toBe(redesigned ? 'horizontal' : 'vertical')
    expect(screen.getByRole('tab', { name: '1. PowerShell' }).textContent?.includes('PowerShell')).toBe(redesigned)
    expect(Boolean(screen.queryByRole('button', { name: 'Close PowerShell' }))).toBe(redesigned)
  })

  it.each([true, false])('drops the toolbar minimize arrow when Terminal joins the chat strip (Portal=%s)', portal => {
    $shellChoice.set(portal)
    setInterfaceMode('advanced')
    $layoutTree.set(split('column', [group(['workspace']), group(['terminal'])]))
    render(<TerminalRail />)

    // Portal puts the dock chevron in the zone header; Classic has its own rail control.
    const hide = () => screen.queryByRole('button', { name: 'Hide terminal' })
    expect(Boolean(hide())).toBe(!portal)
    act(() => $layoutTree.set(group(['workspace', 'terminal'], { active: 'terminal' })))
    expect(hide()).toBeNull()
  })

  it('closes only the selected shell after the webapp confirms the close', async () => {
    const pending = Promise.withResolvers<boolean>()
    const closeSaved = vi.fn(() => pending.promise)
    vi.stubGlobal('hermesDesktop', { ...window.hermesDesktop, terminal: { closeSaved } })
    $shellChoice.set(true)
    $terminals.set([...$terminals.get(), { auto: true, cwd: '/work', id: 'term-2', kind: 'user', title: 'zsh' }])
    render(<TerminalRail />)

    fireEvent.click(screen.getByRole('tab', { name: '2. zsh' }))
    fireEvent.click(screen.getByRole('button', { name: 'Close zsh' }))
    expect(closeSaved).toHaveBeenCalledExactlyOnceWith('term-2')
    expect(screen.getAllByRole('tab')).toHaveLength(2)

    pending.resolve(true)
    await screen.findByRole('tab', { name: '1. PowerShell', selected: true })
    expect(screen.getAllByRole('tab')).toHaveLength(1)
  })

  it('classic tabs carry no × and close only through rail gestures or the context menu', async () => {
    $shellChoice.set(false)
    const term2 = { auto: true, cwd: 'C:\\repo', id: 'term-2', kind: 'user' as const, title: 'zsh' }
    const term3 = { auto: true, cwd: 'C:\\repo', id: 'term-3', kind: 'user' as const, title: 'bash' }
    $terminals.set([...$terminals.get(), term2, term3])

    render(<TerminalRail />)

    // A 28px classic tab is all activation: no close control overlays it, so
    // tapping/clicking any pixel can never end the shell.
    expect(screen.queryAllByRole('button', { name: /^Close / })).toHaveLength(0)

    // Middle-click closes exactly the pressed tab.
    fireEvent.pointerDown(screen.getByRole('tab', { name: '2. zsh' }), { button: 1 })
    fireEvent.pointerUp(screen.getByRole('tab', { name: '2. zsh' }), { button: 1 })
    expect($terminals.get().map(term => term.id)).toEqual(['term-1', 'term-3'])

    // ⌘-click closes exactly the clicked tab.
    fireEvent.click(screen.getByRole('tab', { name: '2. bash' }), { metaKey: true })
    expect($terminals.get().map(term => term.id)).toEqual(['term-1'])

    act(() => $terminals.set([...$terminals.get(), term2]))

    // A plain click only selects.
    fireEvent.click(screen.getByRole('tab', { name: '2. zsh' }))
    expect($activeTerminalId.get()).toBe('term-2')
    expect($terminals.get().map(term => term.id)).toEqual(['term-1', 'term-2'])

    // The context menu's Close targets the tab it was opened on, and only it.
    fireEvent.contextMenu(screen.getByRole('tab', { name: '2. zsh' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Close' }))
    expect($terminals.get().map(term => term.id)).toEqual(['term-1'])
  })

  it('redesigned pills keep an always-visible × on every tab, active or not', () => {
    $shellChoice.set(true)
    $terminals.set([...$terminals.get(), { auto: true, cwd: 'C:\\repo', id: 'term-2', kind: 'user', title: 'zsh' }])

    render(<TerminalRail />)

    for (const name of ['Close PowerShell', 'Close zsh']) {
      const close = screen.getByRole('button', { name })

      expect(close.className).not.toContain('opacity-0')
    }
  })

  it('closing one tab with its × keeps every other tab and its shell alive', () => {
    $shellChoice.set(true)
    $terminals.set([
      { auto: true, cwd: 'C:\\repo', id: 'term-1', kind: 'user', title: 'PowerShell' },
      { auto: true, cwd: 'C:\\repo', id: 'term-2', kind: 'user', title: 'zsh' },
      { auto: true, cwd: 'C:\\repo', id: 'term-3', kind: 'user', title: 'bash' }
    ])
    $activeTerminalId.set('term-2')

    render(<TerminalRail />)

    fireEvent.click(screen.getByRole('button', { name: 'Close zsh' }))

    expect($terminals.get().map(term => term.id)).toEqual(['term-1', 'term-3'])
    expect($activeTerminalId.get()).not.toBe('term-2')
  })

  it('shows a readable, full title on every tab pill', () => {
    $shellChoice.set(true)
    const title = 'npm run dev -- --host 0.0.0.0'
    $terminals.set([{ auto: true, cwd: '/srv/app', id: 'term-1', kind: 'user', title }])

    render(<TerminalRail />)

    const tab = screen.getByRole('tab', { name: `1. ${title}` })

    expect(tab.textContent).toContain(title)
    expect(tab.hasAttribute('title')).toBe(false)
    expect(screen.getByRole('button', { name: 'Close ' + title })).toBeTruthy()
  })

  it('the pane-hide control hides without closing the tabs or their shells', () => {
    $shellChoice.set(false)
    setInterfaceMode('advanced')
    $layoutTree.set(split('column', [group(['workspace']), group(['terminal'])]))
    $terminalTakeover.set(true)

    render(<TerminalRail />)

    fireEvent.click(screen.getByRole('button', { name: 'Hide terminal' }))

    expect($terminals.get()).toHaveLength(1)
    expect($terminalTakeover.get()).toBe(false)
  })

  it('right-click on + opens the gateway menu and opens a tab on the picked gateway', async () => {
    $connectionsRegistry.set({
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        { id: 'nas', kind: 'ssh', label: 'NAS' }
      ],
      primary: 'local',
      version: 2
    } as unknown as DesktopConnectionsRegistry)

    try {
      render(<TerminalRail />)
      const plus = screen.getByRole('button', { name: 'New terminal' })

      // The app-wide menu leaves a marked trigger alone; an unmarked one gets the generic menu.
      expect(plus.hasAttribute('data-hermes-context-menu-trigger')).toBe(true)
      fireEvent.contextMenu(plus)

      fireEvent.click(await screen.findByRole('menuitem', { name: 'NAS' }))
      expect($terminals.get().at(-1)).toMatchObject({ connectionId: 'nas', kind: 'user' })
    } finally {
      $connectionsRegistry.set(null)
    }
  })

  it('a menu-opened SSH tab records the active profile and no path from another host', async () => {
    $connectionsRegistry.set({
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        { id: 'nas', kind: 'ssh', label: 'NAS' }
      ],
      primary: 'local',
      version: 2
    } as unknown as DesktopConnectionsRegistry)
    $connection.set({ connectionId: 'local' } as never)
    const profile = $activeGatewayProfile.get()
    $activeGatewayProfile.set('work')

    try {
      render(<TerminalRail />)
      fireEvent.contextMenu(screen.getByRole('button', { name: 'New terminal' }))
      fireEvent.click(await screen.findByRole('menuitem', { name: 'NAS' }))

      // The tunnel is keyed by (gateway, profile); This device's cwd means nothing on the NAS.
      expect($terminals.get().at(-1)).toMatchObject({ connectionId: 'nas', cwd: '', profile: 'work' })
    } finally {
      $activeGatewayProfile.set(profile)
      $connection.set(null)
      $connectionsRegistry.set(null)
    }
  })
})
