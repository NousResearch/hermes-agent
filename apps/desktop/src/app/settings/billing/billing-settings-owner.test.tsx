import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $settingsScopeProfile } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import {
  okBilling,
  okSubscription,
  postTrainBillingState,
  postTrainSubscriptionState,
  todayBillingState,
  todaySubscriptionState
} from './fixtures.test-util'

const apiMocks = vi.hoisted(() => ({
  fetchBillingState: vi.fn(),
  fetchSubscriptionState: vi.fn()
}))

vi.mock('./api', () => ({
  BillingApiProvider: ({ children }: { children: ReactNode }) => children,
  useBillingApi: () => ({
    fetchBillingState: apiMocks.fetchBillingState,
    fetchSubscriptionState: apiMocks.fetchSubscriptionState
  })
}))

import { settingsOwnerKey } from '../profile-scope'

import { BillingSettings } from './index'

// Mirrors the production mount in settings/index.tsx: the pane is keyed by its
// (connection, profile) owner, so an owner switch remounts every query observer
// and draft instead of re-rendering Machine A's page against Machine B.
function KeyedBillingSettings() {
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($settingsScopeProfile)

  return <BillingSettings key={settingsOwnerKey(connectionId, profile)} />
}

function connect(connectionId: null | string) {
  $connection.set(connectionId ? ({ connectionId } as unknown as HermesConnection) : null)
}

beforeEach(() => {
  $shellChoice.set(false)
  connect(null)
  $activeGatewayProfile.set('default')
  apiMocks.fetchBillingState.mockReset().mockResolvedValue(okBilling(todayBillingState))
  apiMocks.fetchSubscriptionState.mockReset().mockResolvedValue(okSubscription(todaySubscriptionState))
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  connect(null)
  $activeGatewayProfile.set('default')
  vi.clearAllMocks()
})

describe('keyed BillingSettings', () => {
  it('gives each (connection, profile) owner a distinct remount key', () => {
    expect(settingsOwnerKey(null, 'default')).not.toBe(settingsOwnerKey('machine-b', 'default'))
    expect(settingsOwnerKey(null, 'alpha')).not.toBe(settingsOwnerKey(null, 'beta'))
    expect(settingsOwnerKey('machine-b', 'alpha')).toBe(settingsOwnerKey('machine-b', 'alpha'))
  })

  it('remounts onto the new owner and fetches that machine’s billing state', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <MemoryRouter initialEntries={['/settings?tab=billing']}>
        <QueryClientProvider client={client}>
          <KeyedBillingSettings />
        </QueryClientProvider>
      </MemoryRouter>
    )

    await waitFor(() => expect(apiMocks.fetchBillingState).toHaveBeenCalled())
    await screen.findByText('Payment & credits')

    apiMocks.fetchBillingState.mockResolvedValue(okBilling(postTrainBillingState))
    apiMocks.fetchSubscriptionState.mockResolvedValue(okSubscription(postTrainSubscriptionState))

    await act(async () => {
      connect('machine-b')
      $activeGatewayProfile.set('other')
    })

    // The second owner fetched under its own key instead of reusing Machine A's
    // cached rows, and the remounted page paints the new plan.
    await waitFor(() =>
      expect(client.getQueryCache().find({ queryKey: ['billing', 'state', 'machine-b', 'other'] })).toBeDefined()
    )
    expect((await screen.findAllByText(postTrainSubscriptionState.current!.tier_name!)).length).toBeGreaterThan(0)

    expect(client.getQueryCache().findAll({ queryKey: ['billing', 'state'] }).map(query => query.queryKey)).toEqual(
      expect.arrayContaining([
        ['billing', 'state', null, 'default'],
        ['billing', 'state', 'machine-b', 'other']
      ])
    )
  })
})
