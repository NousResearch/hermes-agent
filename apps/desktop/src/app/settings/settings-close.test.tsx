import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigationType } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $shellChoice } from '@/store/shell-variant'

import { SettingsView } from './index'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  delete document.documentElement.dataset.hermesDesktopHost
})

function Location() {
  const { pathname, search } = useLocation()
  const navigation = useNavigationType()

  return (
    <output data-navigation={navigation} data-testid="location">
      {pathname + search}
    </output>
  )
}

function renderSettings(onClose: () => void, entry = '/settings?tab=about') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RootTooltipProvider>
          <SettingsView onClose={onClose} />
          <Location />
        </RootTooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const closeButton = () => screen.queryByRole('button', { name: 'Close settings' })

// HADESK-717: the redesign leaves Settings through one visible Back arrow on its home (no corner
// close), and Escape still does the same.
it('leaves the redesign through one Back arrow on the Settings home, and Escape still works', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close, '/settings')

  expect(closeButton()).toBeNull()
  const back = screen.getAllByRole('button', { name: 'Back' })
  expect(back).toHaveLength(1)

  fireEvent.click(back[0])
  expect(close).toHaveBeenCalledOnce()

  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).toHaveBeenCalledTimes(2)
})

// HADESK-998: Back on a detail page returns to the Settings home, not to the page Settings was
// opened from; Escape still leaves Settings.
it('steps back from a detail page to the Settings home', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close)

  fireEvent.click(screen.getByRole('button', { name: 'Back' }))
  expect(close).not.toHaveBeenCalled()
  expect(screen.getByTestId('location').textContent).toBe('/settings')
  // Replaced, so browser Back does not reopen the detail page the arrow just left.
  expect(screen.getByTestId('location').dataset.navigation).toBe('REPLACE')

  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).toHaveBeenCalledOnce()
})

it('shows the same Back arrow in the redesigned browser host', () => {
  $shellChoice.set(true)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  const close = vi.fn()
  renderSettings(close, '/settings')

  expect(closeButton()).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Back' }))
  expect(close).toHaveBeenCalledOnce()
})

it('keeps classic’s one close button', () => {
  $shellChoice.set(false)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  const close = vi.fn()
  renderSettings(close)

  const buttons = screen.getAllByRole('button', { name: 'Close settings' })
  expect(buttons).toHaveLength(1)
  expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()
  fireEvent.click(buttons[0])
  expect(close).toHaveBeenCalledOnce()
})
