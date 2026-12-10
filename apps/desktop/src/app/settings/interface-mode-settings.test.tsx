// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $terminalEnabled, setTerminalEnabled } from '@/app/right-sidebar/store'
import { en } from '@/i18n/en'
import { $simpleStatusbar, setSimpleStatusbar } from '@/store/interface-mode'

import { InterfaceModeSettings } from './interface-mode-settings'
import { SETTING_IDS, settingElementId, settingSearchTargets } from './settings-manifest'

afterEach(() => {
  cleanup()
  vi.resetModules()
  vi.doUnmock('@hermes/shared')
})

describe('InterfaceModeSettings', () => {
  it('mounts outside its feedback provider without throwing', () => {
    expect(() => render(<InterfaceModeSettings />)).not.toThrow()
    expect(screen.getByText(en.simplifiedAgents.title)).toBeTruthy()
  })

  it('hides the redesign toggle when PORTAL_SHELL_RELEASE_ENABLED is false', async () => {
    vi.resetModules()
    vi.doMock('@hermes/shared', async () => {
      const actual = await vi.importActual<Record<string, unknown>>('@hermes/shared')

      return { ...actual, PORTAL_SHELL_RELEASE_ENABLED: false }
    })

    try {
      const { InterfaceModeSettings: KilledSettings } = await import('./interface-mode-settings')
      const { settingSearchTargets } = await import('./settings-manifest')

      render(<KilledSettings />)
      expect(screen.queryByText(en.simplifiedAgents.title)).toBeNull()
      expect(screen.getByText(en.interfaceMode.title)).toBeTruthy()
      expect(settingSearchTargets(en, false).some(target => target.label === en.simplifiedAgents.title)).toBe(false)
    } finally {
      vi.doUnmock('@hermes/shared')
      vi.resetModules()
    }
  })

  it('omits the shell toggle when includeShellToggle is false so Appearance Advanced does not duplicate it', () => {
    render(<InterfaceModeSettings includeShellToggle={false} />)
    expect(screen.queryByText(en.simplifiedAgents.title)).toBeNull()
    expect(screen.getByText(en.interfaceMode.title)).toBeTruthy()
  })

  it('shows "Status bar in Simple mode" (off) and "Show terminal" (on), and each switch writes its store', () => {
    setSimpleStatusbar(false)
    setTerminalEnabled(true)

    try {
      const { container } = render(<InterfaceModeSettings />)
      const statusRow = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.statusbarInSimple))
      const terminalRow = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.showTerminal))

      expect(within(statusRow!).getByText(en.interfaceMode.statusbarInSimple.title)).toBeTruthy()
      expect(within(terminalRow!).getByText(en.interfaceMode.showTerminal.title)).toBeTruthy()

      fireEvent.click(within(statusRow!).getByRole('switch'))
      expect($simpleStatusbar.get()).toBe(true)

      fireEvent.click(within(terminalRow!).getByRole('switch'))
      expect($terminalEnabled.get()).toBe(false)
    } finally {
      setSimpleStatusbar(false)
      setTerminalEnabled(true)
    }
  })

  it('makes both rows findable from settings search', () => {
    const labels = settingSearchTargets(en, false).map(target => target.label)

    expect(labels).toContain(en.interfaceMode.statusbarInSimple.title)
    expect(labels).toContain(en.interfaceMode.showTerminal.title)
  })
})
