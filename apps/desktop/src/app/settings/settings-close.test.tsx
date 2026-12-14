import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $shellChoice } from '@/store/shell-variant'

import { SettingsView } from './index'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  delete document.documentElement.dataset.hermesDesktopHost
})

function renderSettings(onClose: () => void) {
  return render(
    <MemoryRouter initialEntries={['/settings?tab=about']}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RootTooltipProvider>
          <SettingsView onClose={onClose} />
        </RootTooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const closeButton = () => screen.queryByRole('button', { name: 'Close settings' })

// HADESK-717: the redesign leaves Settings through one visible Back arrow (no corner close), and
// Escape still does the same.
it('leaves the redesign through one Back arrow, and Escape still works', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close)

  expect(closeButton()).toBeNull()
  const back = screen.getAllByRole('button', { name: 'Back' })
  expect(back).toHaveLength(1)

  fireEvent.click(back[0])
  expect(close).toHaveBeenCalledOnce()

  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).toHaveBeenCalledTimes(2)
})

it('shows the same Back arrow in the redesigned browser host', () => {
  $shellChoice.set(true)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  const close = vi.fn()
  renderSettings(close)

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
