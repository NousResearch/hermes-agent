import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

import { SettingsView } from '../index'
import type * as ProfileScope from '../profile-scope'

import { billingDevFixtures } from './fixtures.test-util'

vi.mock('../profile-scope', async importOriginal => ({
  ...(await importOriginal<typeof ProfileScope>()),
  SettingsProfileScope: () => null
}))

const apiMocks = vi.hoisted(() => ({
  fetchBillingState: vi.fn(),
  fetchSubscriptionState: vi.fn()
}))

vi.mock('./api', () => ({
  BillingApiProvider: ({ children }: { children: ReactNode }) => children,
  BillingSettingsScopeProvider: ({ children }: { children: ReactNode }) => children,
  useBillingApi: () => ({
    charge: vi.fn(),
    chargeStatus: vi.fn(),
    fetchBillingState: apiMocks.fetchBillingState,
    fetchSubscriptionState: apiMocks.fetchSubscriptionState,
    previewSubscriptionChange: vi.fn(),
    resumeSubscription: vi.fn(),
    scheduleSubscriptionChange: vi.fn(),
    stepUp: vi.fn(),
    updateAutoReload: vi.fn(),
    updateKeepGoingOnCredits: vi.fn()
  }),
  useBillingScopeKey: () => 'local::default'
}))

const originalDesktop = window.hermesDesktop

function LocationHarness() {
  const { search } = useLocation()
  const navigate = useNavigate()

  return (
    <>
      <output data-testid="settings-search">{search}</output>
      <button onClick={() => void navigate('/settings?tab=billing&bview=plans')} type="button">
        Direct open plans
      </button>
    </>
  )
}

function renderSettings(initialEntry: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <I18nProvider configClient={null} initialLocale="en">
        <QueryClientProvider client={client}>
          <RootTooltipProvider>
            <SettingsView onClose={vi.fn()} />
            <LocationHarness />
          </RootTooltipProvider>
        </QueryClientProvider>
      </I18nProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  $profiles.set([])
  const fixture = billingDevFixtures['free-personal']
  apiMocks.fetchBillingState.mockResolvedValue(fixture.billing)
  apiMocks.fetchSubscriptionState.mockResolvedValue(fixture.subscription)
  window.hermesDesktop = {
    ...originalDesktop,
    api: vi.fn(async () => ({ ok: false, status: 503, error: 'offline' }))
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $profiles.set([])
  vi.clearAllMocks()
  window.hermesDesktop = originalDesktop
})

describe('Settings Plans back arrow navigation (HADESK-424)', () => {
  it('hides the in-page back arrow and duplicate Plans heading on direct Portal entry, and keeps the breadcrumb navigable', async () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=billing&bview=plans')

    expect(await screen.findByText('Current plan')).toBeTruthy()
    expect(screen.getByRole('heading', { level: 1, name: en.settings.subpages.billingPlans })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.settings.billing.plan.backAria })).toBeNull()

    // Only the PageHeader H1 and breadcrumb carry "Plans" — no duplicate inner sub-header.
    const breadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    expect(within(breadcrumb).getByRole('button', { name: 'Account & Plan' })).toBeTruthy()
    expect(screen.getAllByText(en.settings.subpages.billingPlans)).toHaveLength(2)

    // Stepping into Overview via the breadcrumb and then clicking "View plans" shows the back arrow.
    fireEvent.click(within(breadcrumb).getByRole('button', { name: 'Account & Plan' }))
    fireEvent.click(await screen.findByRole('button', { name: en.settings.billing.plan.viewPlans }))

    expect(await screen.findByRole('button', { name: en.settings.billing.plan.backAria })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: en.settings.billing.plan.backAria }))

    expect(await screen.findByRole('heading', { name: 'Plan & credits' })).toBeTruthy()
    expect(screen.getByTestId('settings-search').textContent).toBe('?tab=billing')

    // A later direct open must not inherit stale overview-origin state.
    fireEvent.click(screen.getByRole('button', { name: 'Direct open plans' }))
    expect(await screen.findByText('Current plan')).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.settings.billing.plan.backAria })).toBeNull()
  })

  it('preserves the Classic back arrow when Plans is opened directly from the Settings sidebar', async () => {
    $shellChoice.set(false)
    renderSettings('/settings?tab=billing&bview=plans')

    expect(await screen.findByText('Current plan')).toBeTruthy()
    const back = screen.getByRole('button', { name: en.settings.billing.plan.backAria })
    fireEvent.click(back)

    expect(await screen.findByRole('button', { name: en.settings.billing.plan.viewPlans })).toBeTruthy()
    expect(screen.getByTestId('settings-search').textContent).toBe('?tab=billing')
  })
})
