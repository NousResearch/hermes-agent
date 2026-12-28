import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connections'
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
    $shellChoice.set(null)
    $terminals.set([])
    $activeTerminalId.set(null)
  })

  it.each([true, false])('labels the redesigned shell toolbar and retains classic tabs (%s)', redesigned => {
    $shellChoice.set(redesigned)
    render(<TerminalRail />)
    expect(screen.getByRole('tablist').getAttribute('aria-orientation')).toBe(redesigned ? 'horizontal' : 'vertical')
    expect(screen.getByRole('tab', { name: '1. PowerShell' }).textContent?.includes('PowerShell')).toBe(redesigned)
    expect(screen.getByRole('button', { name: 'Hide terminal' })).toBeTruthy()
  })

  it('⌘-click closes the tab; a plain click selects it', () => {
    $terminals.set([...$terminals.get(), { auto: true, cwd: 'C:\\repo', id: 'term-2', kind: 'user', title: 'zsh' }])

    render(<TerminalRail />)

    expect(screen.getByRole('button', { name: 'Close zsh' })).toBeTruthy()
    fireEvent.click(screen.getByRole('tab', { name: '2. zsh' }), { metaKey: true })
    expect($terminals.get().map(term => term.id)).toEqual(['term-1'])

    fireEvent.click(screen.getByRole('tab', { name: '1. PowerShell' }))
    expect($activeTerminalId.get()).toBe('term-1')
    expect($terminals.get()).toHaveLength(1)
  })

  it('closing one tab with its × keeps every other tab and its shell alive', () => {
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
