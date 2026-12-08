import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'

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

afterEach(() => cleanup())

describe('the rail Settings control', () => {
  it('is a navigation row, never a popover menu (HADESK-440)', () => {
    mount()

    expect(screen.getByRole('button', { name: 'Settings' })).toBeTruthy()
    expect(screen.queryByRole('menu')).toBeNull()
  })

  it('opens the full-page Settings home from another page', () => {
    mount('/chat')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
    expect(screen.queryByRole('menu')).toBeNull()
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

  it('leaves the home where it is when pressed there', () => {
    mount('/settings')
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

    expect(screen.getByTestId('location').textContent).toBe('/settings')
  })
})
