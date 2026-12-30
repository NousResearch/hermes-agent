import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'

import { clearRememberedSettingsPage, rememberSettingsPage } from '../settings/last-page'

import { PortalSettingsMenu } from './portal-settings-menu'

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <span data-testid="location">{`${pathname}${search}`}</span>
}

function mount(route = '/') {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <RootTooltipProvider>
        <PortalSettingsMenu active={false} />
        <LocationProbe />
      </RootTooltipProvider>
    </MemoryRouter>
  )
}

afterEach(() => {
  cleanup()
  clearRememberedSettingsPage()
})

describe('the rail Settings control', () => {
  it('opens the full-page Settings home from another page', () => {
    mount('/chat')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
    expect(screen.queryByRole('menu')).toBeNull()
  })

  it('reopens the last Settings page from a chat (HADESK-1366)', () => {
    rememberSettingsPage('?tab=providers&pview=keys')
    mount('/chat')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings?tab=providers&pview=keys')
  })

  it('still reaches the home from a detail page even with a remembered page', () => {
    rememberSettingsPage('?tab=config:model&page=main')
    mount('/settings?tab=config:model&page=main')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
  })

  it('returns from a Settings detail page to the home', () => {
    mount('/settings?tab=appearance')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
  })

  it('returns from an agent-profile Settings page to the home', () => {
    mount('/settings?agentProfile=default&connection=local')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
  })
})
