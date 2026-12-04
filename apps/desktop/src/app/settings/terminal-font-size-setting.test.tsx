// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $terminalFontSize, DEFAULT_TERMINAL_FONT_SIZE } from '../right-sidebar/terminal/terminal-font'

import { TerminalFontSizeSetting } from './terminal-font-size-setting'

const mocks = vi.hoisted(() => ({
  cache: vi.fn(),
  configUpdatedAt: 1,
  loadedConfig: {} as Record<string, unknown>,
  notifyError: vi.fn(),
  profileSwitch: null as null | (() => void),
  save: vi.fn()
}))

vi.mock('@/hermes', () => ({
  saveHermesConfig: (config: Record<string, unknown>) => mocks.save(config)
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      settings: {
        appearance: {
          terminalFontSizeDesc: 'Text size for the terminal panes, in pixels.',
          terminalFontSizeTitle: 'Terminal Font Size'
        },
        config: { autosaveFailed: 'Autosave failed' }
      }
    }
  })
}))

vi.mock('@/lib/haptics', () => ({
  triggerHaptic: vi.fn()
}))

vi.mock('@/store/notifications', () => ({
  notifyError: (...args: unknown[]) => mocks.notifyError(...args)
}))

vi.mock('../hooks/use-config-record', () => ({
  setHermesConfigCache: (config: Record<string, unknown>) => mocks.cache(config),
  useHermesConfigRecord: () => ({ data: mocks.loadedConfig, dataUpdatedAt: mocks.configUpdatedAt })
}))

vi.mock('../hooks/use-on-profile-switch', () => ({
  useOnProfileSwitch: (callback: () => void) => {
    mocks.profileSwitch = callback
  }
}))

async function flushAutosave() {
  await act(async () => {
    vi.advanceTimersByTime(550)
    await Promise.resolve()
    await Promise.resolve()
  })
}

describe('TerminalFontSizeSetting', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    mocks.configUpdatedAt = 1
    mocks.loadedConfig = {
      display: { skin: 'hermes' },
      terminal: { backend: 'local', cwd: '/workspace', font_family: 'MesloLGS NF' }
    }
    mocks.save.mockResolvedValue({ ok: true })
    mocks.profileSwitch = null
    $terminalFontSize.set(DEFAULT_TERMINAL_FONT_SIZE)
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    vi.useRealTimers()
  })

  it('seeds at the default, previews the click live, and persists only the size field', async () => {
    render(<TerminalFontSizeSetting />)
    const active = screen.getByRole('button', { name: String(DEFAULT_TERMINAL_FONT_SIZE) })

    expect(active.getAttribute('aria-pressed')).toBe('true')

    fireEvent.click(screen.getByRole('button', { name: '14' }))

    expect($terminalFontSize.get()).toBe(14)
    expect(screen.getByRole('button', { name: '14' }).getAttribute('aria-pressed')).toBe('true')

    await flushAutosave()

    // The family key set in config must not ride along: the PUT deep-merges,
    // so only font_size is sent, and the cache keeps the sibling keys.
    expect(mocks.save).toHaveBeenCalledWith({ terminal: { font_size: 14 } })
    expect(mocks.cache).toHaveBeenCalledWith({
      display: { skin: 'hermes' },
      terminal: { backend: 'local', cwd: '/workspace', font_family: 'MesloLGS NF', font_size: 14 }
    })
  })

  it('shows a hand-authored size outside the presets as the active segment', () => {
    mocks.loadedConfig = { terminal: { font_size: 15 } }
    render(<TerminalFontSizeSetting />)

    expect(screen.getByRole('button', { name: '15' }).getAttribute('aria-pressed')).toBe('true')
  })

  it('rolls back the optimistic size when autosave fails', async () => {
    mocks.loadedConfig = { terminal: { font_size: 13 } }
    mocks.save.mockRejectedValue(new Error('disk full'))
    render(<TerminalFontSizeSetting />)

    fireEvent.click(screen.getByRole('button', { name: '16' }))
    expect($terminalFontSize.get()).toBe(16)
    await flushAutosave()

    expect(screen.getByRole('button', { name: '13' }).getAttribute('aria-pressed')).toBe('true')
    expect($terminalFontSize.get()).toBe(13)
    expect(mocks.notifyError).toHaveBeenCalledWith(expect.any(Error), 'Autosave failed')
  })

  it('disables the segments after a profile switch until the refetch seeds them', () => {
    mocks.loadedConfig = { terminal: { font_size: 12 } }
    const view = render(<TerminalFontSizeSetting />)

    expect($terminalFontSize.get()).toBe(12)
    act(() => mocks.profileSwitch?.())
    expect($terminalFontSize.get()).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(screen.getByRole('button', { name: '14' }).hasAttribute('disabled')).toBe(true)

    mocks.configUpdatedAt = 2
    view.rerender(<TerminalFontSizeSetting />)

    expect(screen.getByRole('button', { name: '12' }).getAttribute('aria-pressed')).toBe('true')
    expect($terminalFontSize.get()).toBe(12)
  })
})
