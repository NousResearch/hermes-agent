// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'

import { InterfaceModeSettings } from './interface-mode-settings'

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
})
