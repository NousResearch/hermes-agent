import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $shellChoice } from '@/store/shell-variant'

import { clearRememberedSettingsPage, rememberedSettingsPage } from './last-page'

import { SettingsView } from './index'

const originalDesktop = window.hermesDesktop

beforeEach(() => {
  window.hermesDesktop = {
    ...originalDesktop,
    api: vi.fn(async () => ({ ok: false, status: 503, error: 'offline' }))
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  clearRememberedSettingsPage()
  $shellChoice.set(null)
  window.hermesDesktop = originalDesktop
})

function renderSettings(initialEntry: string) {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RootTooltipProvider>
          <SettingsView onClose={vi.fn()} />
        </RootTooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const paramsOf = (search: string | null) => new URLSearchParams(search ?? '')

describe('Settings records the page it is showing (HADESK-1366)', () => {
  it('remembers the detail page opened in the redesign', () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=about&page=updates')

    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('about')
    expect(paramsOf(rememberedSettingsPage()).get('page')).toBe('updates')
  })

  it('remembers a classic detail page too', () => {
    $shellChoice.set(false)
    renderSettings('/settings?tab=config:appearance&page=general')

    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('config:appearance')
    expect(paramsOf(rememberedSettingsPage()).get('page')).toBe('general')
  })

  it('clears the memory when the user returns to the Portal Settings home', () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=about&page=updates')
    cleanup()
    renderSettings('/settings')

    expect(rememberedSettingsPage()).toBeNull()
  })

  it('records Classic default landing page instead of keeping a stale prior tab', () => {
    $shellChoice.set(false)
    renderSettings('/settings?tab=about&page=updates')
    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('about')
    cleanup()
    renderSettings('/settings')

    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('config:model')
    expect(paramsOf(rememberedSettingsPage()).get('page')).toBe('main')
  })
})
