// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor } from '@testing-library/react'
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

// The gateway answers per method: routes, and this profile's own `billing.state` (or a refusal).
function answer(routes: unknown, billing?: Partial<BillingStateResponse>) {
  requestGateway.mockImplementation((method: string) =>
    Promise.resolve(
      method === 'billing.route_policies' ? routes : (billing ?? { ok: false, error: 'not_logged_in', message: 'x' })
    )
  )
}

function renderPolicies(billing?: Partial<BillingStateResponse>, client?: QueryClient) {
  answer(ROUTES, billing)

  return render(
    createElement(
      QueryClientProvider,
      { client: client ?? new QueryClient({ defaultOptions: { queries: { retry: false } } }) },
      createElement(RoutePolicies, { variant: 'classic' })
    )
  )
}

const cap = (limit: string) => ({
  keep_going_on_credits: true,
  monthly_cap: {
    is_default_ceiling: false,
    limit_display: limit,
    limit_usd: limit.slice(1),
    spent_display: '$1.00',
    spent_this_month_usd: '1'
  }
})

describe('RoutePolicies', () => {
  it('names the exact accept command for a refused payer, and never offers acceptance for an unavailable route', async () => {
    answer(
      {
        ...ROUTES,
        acceptance_required: true,
        fingerprint: '335aa060511e',
        routes: [
          ROUTES.routes[0],
          policy({ billing: 'metered', model: 'gemini', provider: 'openrouter', role: 'worker' }),
          policy({
            available: false,
            billing: 'included',
            model: 'gpt-5.5',
            provider: 'openai-codex',
            reason: 'No login',
            role: 'fallback 1'
          })
        ]
      },
      { keep_going_on_credits: true, monthly_cap: null }
    )
    render(
      createElement(
        QueryClientProvider,
        { client: new QueryClient({ defaultOptions: { queries: { retry: false } } }) },
        createElement(RoutePolicies, { variant: 'classic' })
      )
    )

    expect(
      await screen.findByText('Refused until accepted: run hermes usage --routes --accept 335aa060511e')
    ).toBeTruthy()
    expect(screen.getByText(/accepting alone does not make it usable/)).toBeTruthy()
    // Signed in with no cap reported: unknown (not the "not loaded" text, and not a made-up "unlimited").
    expect(
      await screen.findByText('Unknown: the Nous account reported no monthly cap (set one on the Nous portal)')
    ).toBeTruthy()
  })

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

  it('distinguishes an unreachable billing service from an account reporting no cap', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    renderPolicies(cap('$50.00'), client)
    expect(await screen.findByText('Monthly cap $50.00 ($1.00 spent)')).toBeTruthy()

    answer(ROUTES, { error: 'offline', logged_in: true, monthly_cap: null, ok: true })
    await act(() => client.invalidateQueries({ queryKey: ['billing', 'state'] }))
    await waitFor(() =>
      expect(screen.getAllByText('Your Nous credit balance and monthly cap (not loaded)')).toHaveLength(2)
    )
    expect(screen.queryByText(/reported no monthly cap/)).toBeNull()
    expect(screen.queryByText(/Monthly cap \$50/)).toBeNull()
  })

  it('never invents a Keep going value or a cap it cannot read', async () => {
    renderPolicies(undefined)

    expect((await screen.findAllByText('Keep going on credits decides; its setting is not visible here')).length).toBe(
      2
    )
    expect(screen.getAllByText('Your Nous credit balance and monthly cap (not loaded)').length).toBe(2)
    expect(screen.getAllByText('Unknown: any cap is set on that account').length).toBe(1)
  })

  it('refreshes with the Keep going on credits toggle (the billing.state invalidation every billing change sends)', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    renderPolicies({ ...cap('$50.00'), keep_going_on_credits: false }, client)
    expect(await screen.findByText('Hermes waits for the reset (Keep going on credits is off)')).toBeTruthy()

    answer(ROUTES, cap('$50.00')) // keep_going_on_credits: true
    // keep-going-on-credits-row.tsx after a successful toggle:
    await act(() => client.invalidateQueries({ queryKey: ['billing', 'state'] }))
    expect(await screen.findByText('Credits pay (Keep going on credits is on)')).toBeTruthy()
  })

  it('treats a missing cap as unknown and re-reads billing when the profile signs into another Nous account', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    answer({ ...ROUTES, fingerprint: 'acct-a' }, cap('$50.00'))
    render(createElement(QueryClientProvider, { client }, createElement(RoutePolicies, { variant: 'classic' })))
    expect(await screen.findByText('Monthly cap $50.00 ($1.00 spent)')).toBeTruthy()

    // Same profile and gateway, another account (a new fingerprint): Keep going off, no cap reported.
    answer({ ...ROUTES, fingerprint: 'acct-b' }, { keep_going_on_credits: false, monthly_cap: null })
    await act(() => client.invalidateQueries({ queryKey: ['route-policies'] }))
    expect(
      await screen.findByText('Unknown: the Nous account reported no monthly cap (set one on the Nous portal)')
    ).toBeTruthy()
    expect(screen.getByText('Hermes waits for the reset (Keep going on credits is off)')).toBeTruthy()
    expect(screen.queryByText('Monthly cap $50.00 ($1.00 spent)')).toBeNull()
  })

  it("never shows another profile's routes or cap after a profile switch (A -> B -> A)", async () => {
    const { queryClient, invalidateProfileScopedQueries } = await import('@/lib/query-client')
    const { $activeProfile } = await import('@/store/profile')
    const { bumpPrimaryGatewayGeneration } = await import('@/store/gateway-primary-route')
    queryClient.setDefaultOptions({ queries: { retry: false } })
    $activeProfile.set('A')
    renderPolicies(cap('$50.00'), queryClient)
    expect(await screen.findByText('Monthly cap $50.00 ($1.00 spent)')).toBeTruthy()
    expect(queryClient.getQueryCache().findAll({ queryKey: ['route-policies', 'A'] }).length).toBe(1)
    expect(queryClient.getQueryCache().findAll({ queryKey: ['billing', 'state', 'A'] }).length).toBe(1)

    // Profile B: one Nous route paid by its own login with a $9 cap.
    answer({ ...ROUTES, routes: [ROUTES.routes[0]] }, cap('$9.00'))
    act(() => {
      $activeProfile.set('B')
      bumpPrimaryGatewayGeneration()
      invalidateProfileScopedQueries()
    })
    expect(await screen.findByText('Monthly cap $9.00 ($1.00 spent)')).toBeTruthy()
    expect(screen.queryByText('Monthly cap $50.00 ($1.00 spent)')).toBeNull()
    expect(screen.queryByText('Not billed')).toBeNull() // A's local route is gone too
    // B reads under its own profile + gateway-generation keys; nothing of A's is served for it.
    expect(queryClient.getQueryCache().findAll({ queryKey: ['route-policies', 'B'] }).length).toBe(1)
    expect(queryClient.getQueryCache().findAll({ queryKey: ['billing', 'state', 'B'] }).length).toBe(1)

    answer(ROUTES, cap('$50.00'))
    act(() => {
      $activeProfile.set('A')
      bumpPrimaryGatewayGeneration()
      invalidateProfileScopedQueries()
    })
    expect(await screen.findByText('Monthly cap $50.00 ($1.00 spent)')).toBeTruthy()
    expect(screen.queryByText('Monthly cap $9.00 ($1.00 spent)')).toBeNull()
  })
})
