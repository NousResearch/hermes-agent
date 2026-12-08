// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $settingsScopeOverride } from '@/store/settings-scope'

import type { BillingChargeResponse, BillingStateResponse } from './types'

const requestGatewayMock = vi.hoisted(() => vi.fn())

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: requestGatewayMock })
}))

import { createBillingApi, useBillingApi } from './api'

describe('createBillingApi', () => {
  beforeEach(() => {
    requestGatewayMock.mockReset()
    vi.restoreAllMocks()
  })

  it('passes successful RPC results through as data', async () => {
    const state = {
      auto_reload: null,
      balance_display: '$10.00',
      balance_usd: '10',
      can_charge: true,
      card: null,
      charge_presets: ['10'],
      charge_presets_display: ['$10'],
      cli_billing_enabled: true,
      is_admin: true,
      logged_in: true,
      max_usd: '100',
      min_usd: '10',
      monthly_cap: null,
      ok: true,
      org_name: 'Nous',
      portal_url: 'https://portal.nousresearch.com/billing',
      role: 'OWNER'
    } satisfies BillingStateResponse

    requestGatewayMock.mockResolvedValueOnce(state)

    const { result } = renderHook(() => useBillingApi())
    const response = await result.current.fetchBillingState()

    expect(response).toEqual({ data: state, ok: true })
    expect(requestGatewayMock).toHaveBeenCalledWith('billing.state', {})
  })

  it('normalizes object-shaped refusal envelopes', async () => {
    requestGatewayMock.mockResolvedValueOnce({
      error: {
        kind: 'no_payment_method',
        message: 'No saved card.',
        portal_url: 'https://portal.nousresearch.com/billing',
        retry_after: 30
      },
      ok: false
    })

    const api = createBillingApi(requestGatewayMock)
    const response = await api.chargeStatus('ch_123')

    expect(response).toMatchObject({
      ok: false,
      refusal: {
        kind: 'no_payment_method',
        message: 'No saved card.',
        portalUrl: 'https://portal.nousresearch.com/billing',
        retryAfter: 30
      }
    })
    expect(requestGatewayMock).toHaveBeenCalledWith('billing.charge_status', { charge_id: 'ch_123' })
  })

  it('normalizes current string-shaped refusal envelopes', async () => {
    requestGatewayMock.mockResolvedValueOnce({
      error: 'monthly_cap_exceeded',
      message: 'Monthly spend cap reached.',
      ok: false,
      payload: { remainingUsd: '4.50' },
      portal_url: 'https://portal.nousresearch.com/billing'
    })

    const api = createBillingApi(requestGatewayMock)
    const response = await api.updateAutoReload({ enabled: true, reload_to_usd: '100', threshold_usd: '25' })

    expect(response).toMatchObject({
      ok: false,
      refusal: {
        kind: 'monthly_cap_exceeded',
        message: 'Monthly spend cap reached.',
        payload: { remainingUsd: '4.50' },
        portalUrl: 'https://portal.nousresearch.com/billing'
      }
    })
    expect(requestGatewayMock).toHaveBeenCalledWith('billing.auto_reload', {
      enabled: true,
      threshold: '25',
      top_up_amount: '100'
    })
  })

  it('maps thrown gateway failures to transport refusals', async () => {
    requestGatewayMock.mockRejectedValueOnce(new Error('connection closed'))

    const api = createBillingApi(requestGatewayMock)
    const response = await api.fetchSubscriptionState()

    expect(response).toEqual({
      ok: false,
      refusal: {
        kind: 'transport',
        message: 'connection closed',
        raw: expect.any(Error)
      }
    })
  })

  it('maps thrown timeout failures to timeout refusals', async () => {
    requestGatewayMock.mockRejectedValueOnce(new Error('request timed out after 5000ms'))

    const api = createBillingApi(requestGatewayMock)
    const response = await api.stepUp()

    expect(response).toEqual({
      ok: false,
      refusal: {
        kind: 'timeout',
        message: 'request timed out after 5000ms',
        raw: expect.any(Error)
      }
    })
  })

  it('previews a subscription change with the chosen tier id', async () => {
    requestGatewayMock.mockResolvedValueOnce({ effect: 'scheduled', ok: true, target_tier_name: 'Plus' })

    const api = createBillingApi(requestGatewayMock)
    const response = await api.previewSubscriptionChange('tier_plus')

    expect(response).toEqual({ data: { effect: 'scheduled', ok: true, target_tier_name: 'Plus' }, ok: true })
    expect(requestGatewayMock).toHaveBeenCalledWith('subscription.preview', { subscription_type_id: 'tier_plus' })
  })

  it('schedules a subscription change with the chosen tier id', async () => {
    requestGatewayMock.mockResolvedValueOnce({ message: 'Downgrade scheduled.', ok: true })

    const api = createBillingApi(requestGatewayMock)
    const response = await api.scheduleSubscriptionChange('tier_plus')

    expect(response).toEqual({ data: { message: 'Downgrade scheduled.', ok: true }, ok: true })
    expect(requestGatewayMock).toHaveBeenCalledWith('subscription.change', { subscription_type_id: 'tier_plus' })
  })

  it('resumes (undoes) a scheduled change with no params', async () => {
    requestGatewayMock.mockResolvedValueOnce({ message: 'Change cancelled.', ok: true })

    const api = createBillingApi(requestGatewayMock)
    const response = await api.resumeSubscription()

    expect(response).toEqual({ data: { message: 'Change cancelled.', ok: true }, ok: true })
    expect(requestGatewayMock).toHaveBeenCalledWith('subscription.resume', {})
  })

  it('sends a step-up session id when provided', async () => {
    requestGatewayMock.mockResolvedValueOnce({ granted: true, ok: true })

    const api = createBillingApi(requestGatewayMock)
    await api.stepUp('session-123')

    expect(requestGatewayMock).toHaveBeenCalledWith('billing.step_up', { session_id: 'session-123' })
  })

  it('sends the profile on every RPC when a non-empty scope is active', async () => {
    requestGatewayMock.mockResolvedValue({ ok: true })

    const api = createBillingApi(requestGatewayMock, 'work')

    await api.fetchBillingState()
    await api.charge('25', 'retry-key')

    expect(requestGatewayMock).toHaveBeenNthCalledWith(1, 'billing.state', { profile: 'work' })
    expect(requestGatewayMock).toHaveBeenNthCalledWith(2, 'billing.charge', {
      amount_usd: '25',
      idempotency_key: 'retry-key',
      profile: 'work'
    })
  })

  it('keeps the unscoped RPC shape when no profile is given', async () => {
    requestGatewayMock.mockResolvedValue({ ok: true })

    const api = createBillingApi(requestGatewayMock, '  ')

    await api.fetchBillingState()

    expect(requestGatewayMock).toHaveBeenCalledWith('billing.state', {})
  })

  it('never names a custom home as the profile param', async () => {
    requestGatewayMock.mockResolvedValue({ ok: true })

    const api = createBillingApi(requestGatewayMock, 'custom')

    await api.fetchBillingState()
    await api.updateKeepGoingOnCredits(true)

    // `custom` is a HERMES_HOME outside profiles/: the ambient route IS that home.
    expect(requestGatewayMock).toHaveBeenNthCalledWith(1, 'billing.state', {})
    expect(requestGatewayMock).toHaveBeenNthCalledWith(2, 'billing.keep_going_on_credits', { enabled: true })
  })

  it('keeps ambient useBillingApi ambient regardless of the settings profile override', async () => {
    $settingsScopeOverride.set('work')

    try {
      requestGatewayMock.mockResolvedValueOnce({ ok: true })

      const { result } = renderHook(() => useBillingApi())
      await result.current.fetchBillingState()

      // Chat's "Use credits" action rides its own active gateway, never Settings' chip.
      expect(requestGatewayMock).toHaveBeenCalledWith('billing.state', {})
    } finally {
      $settingsScopeOverride.set(null)
    }
  })

  it('sends a minted charge idempotency key and reuses it on explicit retry', async () => {
    vi.spyOn(crypto, 'randomUUID').mockReturnValue('11111111-1111-4111-8111-111111111111')

    const submitted = {
      charge_id: 'ch_123',
      idempotency_key: '11111111-1111-4111-8111-111111111111',
      ok: true
    } satisfies BillingChargeResponse

    requestGatewayMock.mockResolvedValue(submitted)

    const api = createBillingApi(requestGatewayMock)
    const first = await api.charge('25')
    const second = await api.charge('25', first.idempotencyKey)

    expect(first).toEqual({ data: submitted, idempotencyKey: '11111111-1111-4111-8111-111111111111', ok: true })
    expect(second).toEqual({ data: submitted, idempotencyKey: '11111111-1111-4111-8111-111111111111', ok: true })
    expect(crypto.randomUUID).toHaveBeenCalledTimes(1)
    expect(requestGatewayMock).toHaveBeenNthCalledWith(1, 'billing.charge', {
      amount_usd: '25',
      idempotency_key: '11111111-1111-4111-8111-111111111111'
    })
    expect(requestGatewayMock).toHaveBeenNthCalledWith(2, 'billing.charge', {
      amount_usd: '25',
      idempotency_key: '11111111-1111-4111-8111-111111111111'
    })
  })
})
