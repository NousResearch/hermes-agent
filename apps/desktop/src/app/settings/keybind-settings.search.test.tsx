import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $commandPaletteOpen, $commandPalettePage, $commandPaletteSeed } from '@/store/command-palette'
import { $shellChoice } from '@/store/shell-variant'

import { KeybindSettings } from './keybind-settings'

const initialChoice = $shellChoice.get()

beforeEach(() => {
  $shellChoice.set(true)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(initialChoice)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

function renderPage() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <MemoryRouter>
        <KeybindSettings />
      </MemoryRouter>
    </I18nProvider>
  )
}

describe('Keyboard Shortcuts page search', () => {
  it('searches from the top of the page and matches the command palette row', () => {
    renderPage()

    const field = screen.getByPlaceholderText('Search shortcuts…')

    fireEvent.change(field, { target: { value: 'palette' } })

    expect(screen.getByText('Open command palette')).toBeTruthy()
    // Rows that do not match are not drawn while the query is active.
    expect(screen.queryByText('Open command center')).toBeNull()
  })

  it('offers the full settings search with the exact query when nothing matches', () => {
    renderPage()

    const field = screen.getByPlaceholderText('Search shortcuts…')

    fireEvent.change(field, { target: { value: 'zzzz' } })

    expect(screen.getByText('No settings match “zzzz”')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Search all settings/ }))

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($commandPaletteSeed.get()).toBe('zzzz')
  })

  it('lists Quick Entry with its configured global shortcut, and finds it by search', async () => {
    vi.stubGlobal('hermesDesktop', {
      quickEntry: {
        getSettings: vi.fn().mockResolvedValue({ enabled: true, registered: true, shortcut: 'Control+Shift+Space' }),
        setSettings: vi.fn()
      }
    })

    try {
      renderPage()
      expect(await screen.findByDisplayValue('Control+Shift+Space')).toBeTruthy()

      const field = screen.getByPlaceholderText('Search shortcuts…')

      fireEvent.change(field, { target: { value: 'quick' } })
      expect(screen.getByDisplayValue('Control+Shift+Space')).toBeTruthy()

      fireEvent.change(field, { target: { value: 'palette' } })
      expect(screen.queryByDisplayValue('Control+Shift+Space')).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('restores the page categories when the query is cleared', () => {
    renderPage()

    const field = screen.getByPlaceholderText('Search shortcuts…')

    fireEvent.change(field, { target: { value: 'palette' } })
    expect(screen.queryByText('Open settings')).toBeNull()

    fireEvent.change(field, { target: { value: '' } })

    expect(screen.getByText('Open settings')).toBeTruthy()
  })
})

describe('Keyboard Shortcuts search and the folded gesture list', () => {
  afterEach(() => vi.unstubAllGlobals())

  function installBridge() {
    const hud = {
      getSettings: vi.fn().mockResolvedValue({ enabled: false, state: 'disabled' }),
      setEnabled: vi.fn().mockResolvedValue({ enabled: false, state: 'disabled' }),
      openPermissionSettings: vi.fn().mockResolvedValue(undefined),
      onStatus: vi.fn(() => () => {})
    }
    const screenshot = {
      getSettings: vi.fn().mockResolvedValue({ enabled: false, state: 'disabled' }),
      setEnabled: vi.fn().mockResolvedValue({ enabled: false, state: 'disabled' }),
      openPermissionSettings: vi.fn().mockResolvedValue(undefined),
      onStatus: vi.fn(() => () => {})
    }

    vi.stubGlobal('hermesDesktop', { hudModifier: hud, screenshot })
  }

  it('shows the screenshot control on the page and keeps it out of the folded gesture list', () => {
    installBridge()
    const { container } = renderPage()
    const field = screen.getByPlaceholderText('Search shortcuts…')

    fireEvent.change(field, { target: { value: 'modifier' } })

    expect(detailsWithSummary(container, 'Advanced')?.open).toBe(true)
    expect(screen.getByText('Tap to summon HUD')).toBeTruthy()
    // The screenshot toggle's copy does not mention modifiers.
    expect(screen.queryByRole('switch', { name: 'Screenshot shortcut' })).toBeNull()

    fireEvent.change(field, { target: { value: 'screenshot' } })

    const toggle = screen.getByRole('switch', { name: 'Screenshot shortcut' })
    expect(toggle.closest('details')).toBeNull()
  })

  it('folds the lists back closed when the query is cleared', () => {
    installBridge()
    const { container } = renderPage()
    const field = screen.getByPlaceholderText('Search shortcuts…')

    fireEvent.change(field, { target: { value: 'hud' } })
    expect(detailsWithSummary(container, 'Advanced')?.open).toBe(true)

    fireEvent.change(field, { target: { value: '' } })

    expect(detailsWithSummary(container, 'Advanced')?.open).toBe(false)
  })
})

function detailsWithSummary(container: HTMLElement, summary: string) {
  return [...container.querySelectorAll('details')].find(details =>
    details.querySelector('summary')?.textContent?.includes(summary)
  )
}
