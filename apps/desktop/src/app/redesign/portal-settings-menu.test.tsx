import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { setClerkTokenGetter } from '@/lib/clerk-session'
import {
  DISABLED_CLERK_SNAPSHOT,
  publishClerkSession,
  registerClerkOrganizationProfileAction
} from '@/store/clerk-session'
import { $globalSettingsMenuOpen } from '@/store/global-nav'
import { stubMenuDomApis } from '@/test/jsdom'

import { PortalSettingsMenu } from './portal-settings-menu'

stubMenuDomApis()

function Location() {
  const location = useLocation()

  return <output>{location.pathname + location.search}</output>
}

function mount() {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={['/']}>
        <RootTooltipProvider>
          <PortalSettingsMenu active={false} />
          <Location />
        </RootTooltipProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

afterEach(() => {
  cleanup()
  publishClerkSession({ ...DISABLED_CLERK_SNAPSHOT })
  setClerkTokenGetter(null)
  $globalSettingsMenuOpen.set(false)
  vi.unstubAllGlobals()
})

it('keeps the profile deep link and only offers organization actions for an active organization', () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
  const menu = screen.getByRole('menu', { name: 'Settings' })
  expect(within(menu).queryByRole('menuitem', { name: 'Members' })).toBeNull()
  fireEvent.click(within(menu).getByRole('menuitem', { name: 'AI Collaborator' }))
  expect(screen.getByRole('status').textContent).toBe('/settings?tab=profile')
})

it('puts AI Collaborator settings directly under AI Collaborator', () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }))

  const items = within(screen.getByRole('menu', { name: 'Settings' }))
    .getAllByRole('menuitem')
    .map(item => item.textContent)

  expect(items.slice(0, 3)).toEqual(['AI Collaborator', 'AI Collaborator settings', 'Appearance'])
})

// Account & Plan menu entry hidden for now
// it('opens Account & Plan on the Unitalk AI usage page', () => {
//   mount()
//   fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
//   fireEvent.click(screen.getByRole('menuitem', { name: 'Account & Plan' }))
//   expect(screen.getByRole('status').textContent).toBe('/settings?tab=billing&bview=spending')
// })

it('opens the AI usage action on the spending view', () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
  fireEvent.click(screen.getByRole('menuitem', { name: 'AI usage' }))
  expect(screen.getByRole('status').textContent).toBe('/settings?tab=billing&bview=spending')
})

it('routes the real organization, billing and checkout actions from the redesigned menu', async () => {
  const org = { id: 'org_1', imageUrl: null, membersCount: 1, name: 'Acme', role: 'org:admin', slug: 'acme' }
  publishClerkSession({ ...DISABLED_CLERK_SNAPSHOT, enabled: true, status: 'signed-in', activeOrganization: org })
  setClerkTokenGetter(async () => 'test-token')
  const openOrganization = vi.fn()
  const unregister = registerClerkOrganizationProfileAction(openOrganization)
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { openExternal })
  const fetchPortal = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ portalUrl: 'https://billing.example.test/portal' })
  })
  vi.stubGlobal('fetch', fetchPortal)

  try {
    mount()
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Members' }))
    expect(openOrganization).toHaveBeenCalledWith('/organization-members')

    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Organization' }))
    expect(openOrganization).toHaveBeenLastCalledWith(undefined)

    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Plans' }))
    expect(openExternal).toHaveBeenCalledWith('https://unitalk.ai/home/tarifs')

    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    await waitFor(() => expect(fetchPortal).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('menuitem', { name: 'Payment & Invoices' }))
    await waitFor(() => expect(openExternal).toHaveBeenCalledWith('https://billing.example.test/portal'))

    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Buy credits' }))
    expect(await screen.findByRole('dialog')).toBeTruthy()
  } finally {
    unregister()
  }
})
