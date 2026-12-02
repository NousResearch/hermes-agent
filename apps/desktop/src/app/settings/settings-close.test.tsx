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

// Settings is a rail destination, like Routines, Agents and Schedules: the rail is how you leave
// it and Escape works on every host, so it draws no close of its own. Its floating one duplicated
// the window's caption buttons, which own that corner.
it('draws no close of its own in the redesign, where the window’s own controls own that corner', () => {
  $shellChoice.set(true)
  renderSettings(vi.fn())

  expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()
  expect(closeButton()).toBeNull()
})

it('keeps Escape as the redesign’s way out of Settings', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  renderSettings(close)

  fireEvent.keyDown(window, { key: 'Escape' })

  expect(close).toHaveBeenCalledOnce()
})

it('keeps classic’s one close button', () => {
  $shellChoice.set(false)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  renderSettings(vi.fn())

  expect(screen.getAllByRole('button', { name: 'Close settings' })).toHaveLength(1)
})
