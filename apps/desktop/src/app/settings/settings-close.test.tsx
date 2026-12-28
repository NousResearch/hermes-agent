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

it.each(['/settings', '/settings?tab=home'])('keeps %s at the top level on Escape, without Back or Close', entry => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close, entry)

  expect(closeButton()).toBeNull()
  expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()
  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).not.toHaveBeenCalled()
  expect(screen.getByTestId('location').textContent).toBe(entry)
})

it('steps from a deep link to the Settings home on Escape, but no further', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close)

  fireEvent.keyDown(window, { key: 'Escape' })
  expect(screen.getByTestId('location').textContent).toBe('/settings')
  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).not.toHaveBeenCalled()
})

it('shows Back only inside Account & Plan and replaces the detail page with the Settings home', () => {
  $shellChoice.set(true)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  const close = vi.fn()
  renderSettings(close, '/settings')

  fireEvent.click(screen.getByRole('button', { name: /^Account & Plan/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Back' }))
  expect(screen.getByTestId('location').textContent).toBe('/settings')
  expect(screen.getByTestId('location').dataset.navigation).toBe('REPLACE')
  expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()
  expect(close).not.toHaveBeenCalled()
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
