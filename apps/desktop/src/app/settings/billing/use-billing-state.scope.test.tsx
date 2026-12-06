import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { createElement, type PropsWithChildren } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

const apiMocks = vi.hoisted(() => ({
  fetchBillingState: vi.fn(),
  fetchSubscriptionState: vi.fn()
}))

vi.mock('./api', () => ({
  useBillingApi: () => ({
    fetchBillingState: apiMocks.fetchBillingState,
    fetchSubscriptionState: apiMocks.fetchSubscriptionState
  })
}))

import { okBilling, okSubscription, todayBillingState, todaySubscriptionState } from './fixtures.test-util'
import { useBillingState, useSubscriptionState } from './use-billing-state'
import { $stepUpInFlight } from './use-step-up'

function createWrapper(client: QueryClient) {
  return function wrapper({ children }: PropsWithChildren) {
    return createElement(QueryClientProvider, { client }, children)
  }
}

function connect(connectionId: null | string) {
  $connection.set(connectionId ? ({ connectionId } as unknown as HermesConnection) : null)
}

beforeEach(() => {
  apiMocks.fetchBillingState.mockReset().mockResolvedValue(okBilling(todayBillingState))
  apiMocks.fetchSubscriptionState.mockReset().mockResolvedValue(okSubscription(todaySubscriptionState))
  connect(null)
  $activeGatewayProfile.set('default')
  $stepUpInFlight.set(false)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  connect(null)
  $activeGatewayProfile.set('default')
  $stepUpInFlight.set(false)
  vi.clearAllMocks()
})

describe('billing query scoping', () => {
  it('keys billing and subscription by (connection, profile) and still matches prefix invalidations', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { unmount } = renderHook(() => ({ billing: useBillingState(), subscription: useSubscriptionState() }), {
      wrapper: createWrapper(client)
    })

    await waitFor(() => expect(apiMocks.fetchBillingState).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(apiMocks.fetchSubscriptionState).toHaveBeenCalledTimes(1))

    act(() => {
      connect('machine-b')
      $activeGatewayProfile.set('other')
    })

    await waitFor(() => expect(apiMocks.fetchBillingState).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(apiMocks.fetchSubscriptionState).toHaveBeenCalledTimes(2))

    // The second owner fetched under its own cache rows instead of reusing (or
    // overwriting) the first machine's balance and plan.
    expect(client.getQueryCache().findAll({ queryKey: ['billing', 'state'] }).map(query => query.queryKey)).toEqual(
      expect.arrayContaining([
        ['billing', 'state', null, 'default'],
        ['billing', 'state', 'machine-b', 'other']
      ])
    )
    expect(
      client.getQueryCache().findAll({ queryKey: ['billing', 'subscription'] }).map(query => query.queryKey)
    ).toEqual(
      expect.arrayContaining([
        ['billing', 'subscription', null, 'default'],
        ['billing', 'subscription', 'machine-b', 'other']
      ])
    )

    // Every credits-notice invalidation uses the unscoped prefix; it must keep
    // reaching both owners' rows.
    expect(client.getQueryCache().findAll({ queryKey: ['billing', 'state'] })).toHaveLength(2)
    expect(client.getQueryCache().findAll({ queryKey: ['billing', 'subscription'] })).toHaveLength(2)

    unmount()
  })

  it('pauses subscription polling while a step-up approval is in flight', async () => {
    vi.useFakeTimers()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    renderHook(() => useSubscriptionState(), { wrapper: createWrapper(client) })

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(apiMocks.fetchSubscriptionState).toHaveBeenCalledTimes(1)

    act(() => $stepUpInFlight.set(true))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(65_000)
    })
    // The swap is still parked: no interval tick may race it and turn the page
    // into `logged_out`, which would cancel the approval.
    expect(apiMocks.fetchSubscriptionState).toHaveBeenCalledTimes(1)

    act(() => $stepUpInFlight.set(false))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(35_000)
    })
    expect(apiMocks.fetchSubscriptionState).toHaveBeenCalledTimes(2)
  })
})
