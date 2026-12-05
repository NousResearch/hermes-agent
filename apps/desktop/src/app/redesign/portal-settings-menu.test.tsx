import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { redesignNavigationCopy } from '@/app/settings/redesign-navigation-copy'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $commandPaletteOpen, $commandPalettePage, $commandPaletteSeed } from '@/store/command-palette'
import { $globalNavCollapsed, $globalSettingsMenuOpen } from '@/store/global-nav'
import { $activeGatewayProfile } from '@/store/profile'

import { PortalSettingsMenu } from './portal-settings-menu'

const labels = redesignNavigationCopy('en')

function LocationProbe() {
  const location = useLocation()

  return <span data-testid="location">{`${location.pathname}${location.search}`}</span>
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

async function openMenu() {
  if (!screen.queryByRole('menu', { name: 'Settings' })) {
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
  }

  return screen.findByRole('menu', { name: 'Settings' })
}

function destination() {
  const [pathname, query = ''] = (screen.getByTestId('location').textContent ?? '').split('?')

  return { pathname, params: new URLSearchParams(query) }
}

beforeAll(() => {
  // Radix's popover measures itself once mounted.
  vi.stubGlobal(
    'ResizeObserver',
    class {
      disconnect() {}
      observe() {}
      unobserve() {}
    }
  )
})

beforeEach(() => {
  $globalSettingsMenuOpen.set(true)
  $globalNavCollapsed.set(false)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

afterEach(() => {
  cleanup()
  $globalSettingsMenuOpen.set(false)
  $activeGatewayProfile.set('default')
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

describe('the global Settings menu after the sidebar removal (HADESK-371)', () => {
  it('keeps the search row first and lists Providers & Keys directly under Account & Plan, then Usage', async () => {
    mount()
    const items = within(await openMenu()).getAllByRole('menuitem')
    const text = items.map(item => item.textContent)

    expect(text[0]).toContain('Search settings…')
    expect(text[1]).toBe(labels.accountPlan)
    expect(text[text.indexOf(labels.accountPlan) + 1]).toBe('Providers & Keys')
    expect(text[text.indexOf('Providers & Keys') + 1]).toBe('Usage')
    expect(text).toContain('System')
  })

  it('opens System as a Settings page, never a status popover', async () => {
    mount()
    fireEvent.click(within(await openMenu()).getByRole('menuitem', { name: 'System' }))

    const { pathname, params } = destination()

    expect(pathname).toBe('/settings')
    expect(params.get('tab')).toBe('system')
    expect(screen.queryByRole('button', { name: 'Settings' })).toBeTruthy()
  })

  it('opens the active agent page on its Providers & Keys section', async () => {
    $activeGatewayProfile.set('research')
    mount()
    fireEvent.click(within(await openMenu()).getByRole('menuitem', { name: 'Providers & Keys' }))

    const { pathname, params } = destination()

    expect(pathname).toBe('/settings')
    expect(params.get('agentProfile')).toBe('research')
    expect(params.get('panel')).toBe('settings')
    expect(params.get('tab')).toBe('agent:providers')
  })

  it('marks Providers & Keys as the current destination on its page', async () => {
    mount('/settings?agentProfile=research&panel=settings&tab=agent:providers')
    const menu = await openMenu()

    expect(within(menu).getByRole('menuitem', { name: 'Providers & Keys' }).getAttribute('aria-current')).toBe('page')
    expect(within(menu).getByRole('menuitem', { name: labels.accountPlan })).toBeTruthy()
  })
})

describe('Settings menu search row', () => {
  it('is the first menu item and opens the settings palette on click', async () => {
    mount()

    const items = within(await openMenu()).getAllByRole('menuitem')
    const search = items[0]

    expect(search.getAttribute('aria-label')).toBe('Search settings')
    expect(search.textContent).toContain('Search settings…')

    fireEvent.click(search)

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($globalSettingsMenuOpen.get()).toBe(false)
  })

  it('seeds the palette with the first typed character and closes the menu', async () => {
    mount()

    const search = within(await openMenu()).getByRole('menuitem', { name: 'Search settings' })

    fireEvent.keyDown(search, { key: 'm' })

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($commandPaletteSeed.get()).toBe('m')
    expect($globalSettingsMenuOpen.get()).toBe(false)
  })

  it('moves across the whole menu with arrows and wraps', async () => {
    mount()

    const items = within(await openMenu()).getAllByRole('menuitem')

    items[0].focus()
    fireEvent.keyDown(items[0], { key: 'ArrowDown' })
    expect(items[0].ownerDocument.activeElement).toBe(items[1])

    fireEvent.keyDown(items[1].ownerDocument.activeElement as HTMLElement, { key: 'ArrowUp' })
    expect(items[0].ownerDocument.activeElement).toBe(items[0])

    fireEvent.keyDown(items[0], { key: 'ArrowUp' })
    expect(items[0].ownerDocument.activeElement).toBe(items[items.length - 1])
  })

  it('closes on Escape', async () => {
    mount()

    const search = within(await openMenu()).getByRole('menuitem', { name: 'Search settings' })
    search.focus()
    fireEvent.keyDown(search, { key: 'Escape' })

    await waitFor(() => expect($globalSettingsMenuOpen.get()).toBe(false))
  })

  it('renders the same search row with the nav collapsed', async () => {
    $globalNavCollapsed.set(true)
    mount()

    const search = within(await openMenu()).getByRole('menuitem', { name: 'Search settings' })

    expect(search.textContent).toContain('Search settings…')
    expect(screen.getByRole('button', { name: 'Settings' })).toBeTruthy()
  })
})
