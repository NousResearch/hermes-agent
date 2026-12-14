// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { createElement } from 'react'
import { describe, expect, it, vi } from 'vitest'

const requestGateway = vi.hoisted(() => vi.fn())

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))

import { RoutePolicies } from './route-policies'
import type { BillingStateResponse } from './types'

const policy = (overrides: Record<string, unknown>) => ({
  account: '',
  accepted: false,
  profile_nous_account: false,
  at_limit: '',
  at_reset: 'unknown',
  available: true,
  billing: 'unknown',
  cap: 'unknown',
  endpoint: '',
  enforced_by: 'unknown',
  extra_usage: 'unknown',
  inherits_primary: false,
  model: 'm',
  note: '',
  provider: 'p',
  reason: '',
  role: 'primary',
  vendor_url: '',
  ...overrides
})

const ROUTES = {
  acceptance_required: false,
  ok: true,
  paid_crossing: null,
  routes: [
    policy({
      at_reset: 'same_model',
      billing: 'included',
      cap: 'nous_billing',
      enforced_by: 'nous_account',
      extra_usage: 'keep_going_setting',
      model: 'hermes-4-405b',
      profile_nous_account: true,
      provider: 'nous',
      role: 'primary'
    }),
    // A Nous route paid by another credential: this profile's billing state says nothing about it.
    policy({
      at_reset: 'same_model',
      billing: 'included',
      cap: 'nous_billing',
      enforced_by: 'nous_account',
      extra_usage: 'keep_going_setting',
      model: 'hermes-4-70b',
      profile_nous_account: false,
      provider: 'nous',
      role: 'worker'
    }),
    policy({
      at_reset: 'fallback_until_cooldown',
      billing: 'included',
      enforced_by: 'vendor_plan',
      extra_usage: 'vendor_setting',
      model: 'claude-sonnet-4-6',
      provider: 'anthropic',
      role: 'fallback 1',
      vendor_url: 'https://claude.ai/settings/usage'
    }),
    policy({
      at_reset: 'none',
      billing: 'free',
      cap: 'not_billed',
      enforced_by: 'none',
      extra_usage: 'not_billed',
      model: 'qwen3-coder',
      provider: 'custom',
      role: 'fallback 2'
    })
  ]
}

function renderPolicies(billing?: Partial<BillingStateResponse>) {
  requestGateway.mockResolvedValue(ROUTES)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(RoutePolicies, { billing: billing as BillingStateResponse | undefined, variant: 'classic' })
    )
  )
}

describe('RoutePolicies', () => {
  it("shows the Nous account's actual Keep going value and cap, the vendor's control, and a local route", async () => {
    renderPolicies({
      keep_going_on_credits: false,
      monthly_cap: {
        is_default_ceiling: false,
        limit_display: '$50.00',
        limit_usd: '50',
        spent_display: '$12.00',
        spent_this_month_usd: '12'
      }
    })

    expect(await screen.findByText('Hermes waits for the reset (Keep going on credits is off)')).toBeTruthy()
    expect(screen.getAllByText('Monthly cap $50.00 ($12.00 spent)').length).toBe(1)
    // The other Nous payer: its setting and cap stay unknown instead of borrowing this account's.
    expect(screen.getByText('Keep going on credits decides; its setting is not visible here')).toBeTruthy()
    expect(screen.getByText('Your Nous credit balance and monthly cap (not loaded)')).toBeTruthy()
    expect(screen.getAllByText('Included usage resumes on the same model').length).toBe(2)
    expect(screen.getByText('anthropic decides; only its site can change that')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Manage at claude\.ai/ })).toBeTruthy()
    expect(screen.getAllByText('Not billed').length).toBeGreaterThan(0)
    expect(requestGateway).toHaveBeenCalledWith('billing.route_policies', {})
  })

  it('never invents a Keep going value or a cap it cannot read', async () => {
    renderPolicies(undefined)

    expect((await screen.findAllByText('Keep going on credits decides; its setting is not visible here')).length).toBe(2)
    expect(screen.getAllByText('Your Nous credit balance and monthly cap (not loaded)').length).toBe(2)
    expect(screen.getAllByText('Unknown: any cap is set on that account').length).toBe(1)
  })
})
