import { describe, expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'

import type { BillingRefusal } from './api'
import { resolveRefusal } from './errors'
import {
  billingDevFixtures,
  endpointUnavailableBilling,
  endpointUnavailableSubscription,
  linkPaymentBillingState,
  loggedOutBillingState,
  loggedOutSubscriptionState,
  okBilling,
  okSubscription,
  postTrainBillingState,
  postTrainSubscriptionState,
  todayBillingState,
  todaySubscriptionState,
  windowFixtures
} from './fixtures.test-util'
import type { BillingStateResponse } from './types'
import {
  buildManageSubscriptionUrl,
  deriveBillingView,
  formatMonthlyCreditsDelta,
  hasPaymentMethod
} from './use-billing-state'

function usageRowFor(
  fixtureName: keyof typeof billingDevFixtures,
  rowId: 'monthly_cap' | 'subscription_credits' | 'topup_credits'
) {
  const fixture = billingDevFixtures[fixtureName]
  const view = deriveBillingView(fixture.billing, fixture.subscription)

  return view.usageRows.find(row => row.id === rowId)
}

function subscriptionCreditsRowForRemaining(remaining: string) {
  const view = deriveBillingView(
    okBilling(todayBillingState),
    okSubscription({
      ...todaySubscriptionState,
      current: { ...todaySubscriptionState.current, credits_remaining: remaining, monthly_credits: '220' }
    })
  )

  return view.usageRows.find(row => row.id === 'subscription_credits')
}

function monthlyCapRowForSpent(spent: string) {
  const view = deriveBillingView(
    okBilling({
      ...todayBillingState,
      monthly_cap: {
        is_default_ceiling: false,
        limit_display: '$100',
        limit_usd: '100',
        spent_display: `$${spent}`,
        spent_this_month_usd: spent
      }
    }),
    okSubscription(todaySubscriptionState)
  )

  return view.usageRows.find(row => row.id === 'monthly_cap')
}

// The account setting rides on billing.state; `credits_pay` (setting on AND a top-up balance left) rides on
// plan_usage, which the page reads from subscription.state first.
function withKeepGoing(
  { billing, subscription }: (typeof windowFixtures)['window-low'],
  { credits_pay, keep_going_on_credits }: { credits_pay: boolean; keep_going_on_credits: boolean }
) {
  const planUsage = subscription.ok ? subscription.data.plan_usage : null

  if (!billing.ok || !subscription.ok || !planUsage) {
    throw new Error('window fixtures are ok and carry plan_usage')
  }

  return [
    okBilling({ ...billing.data, keep_going_on_credits, plan_usage: { ...planUsage, credits_pay } }),
    okSubscription({ ...subscription.data, plan_usage: { ...planUsage, credits_pay } })
  ] as const
}

describe('deriveBillingView (usage-window plans)', () => {
  it('replaces the subscription credits row with today / week / month / large-model gauges', () => {
    const fixture = windowFixtures['window-healthy']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.usageRows.map(row => row.id)).toEqual([
      'window_day',
      'window_week',
      'window_month',
      'window_top_tier',
      'topup_credits'
    ])
    expect(view.usageRows[0]).toMatchObject({
      bar: { state: 'ok', tone: 'window' },
      title: 'Today',
      value: '24% used'
    })
    // Fixture clocks are captured at import, so allow the boundary tick (7h → 6h, 4d 1h → 4d).
    expect(view.usageRows[0]?.caption).toMatch(/^Resets in [67]h$/)
    expect(view.usageRows[0]?.bar?.value).toBeCloseTo(0.24)
    expect(view.usageRows[1]).toMatchObject({ title: 'This week', value: '7% used' })
    expect(view.usageRows[1]?.caption).toMatch(/^Resets in 4d( 1h)?$/)
    expect(view.usageRows[2]).toMatchObject({ title: 'This month', value: '3% used' })
    expect(view.usageRows[2]?.caption).toMatch(/^Resets in (18|17)d/)
    expect(view.usageRows[3]).toMatchObject({ title: 'Large models (monthly)', value: '0% used' })
    expect(JSON.stringify(view.usageRows.slice(0, 4))).not.toMatch(/\$/)
  })

  it('shows no month row when the server sends no month gauge (older portal)', () => {
    const fixture = windowFixtures['window-low']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.usageRows.map(row => row.id)).toEqual(['window_day', 'window_week', 'window_top_tier', 'topup_credits'])
  })

  it('colours a running-down window yellow then red, and names an exhausted large-model allowance', () => {
    const fixture = windowFixtures['window-low']
    // What the server sends with Keep going on credits on and a top-up balance left.
    const view = deriveBillingView(...withKeepGoing(fixture, { credits_pay: true, keep_going_on_credits: true }))

    expect(view.usageRows[0]).toMatchObject({ bar: { state: 'danger' }, value: '88% used' })
    expect(view.usageRows[1]).toMatchObject({ bar: { state: 'warn' }, value: '59% used' })
    expect(view.usageRows[2]).toMatchObject({
      bar: { state: 'danger', value: 1 },
      caption: 'Monthly allowance used up, credits cover the rest',
      value: '100% used'
    })
  })

  it('never says credits cover a used-up large-model allowance unless Keep going on credits is known on', () => {
    const fixture = windowFixtures['window-low']

    // Off, and unknown (a member, or an older portal: the setting is not sent).
    for (const keep_going_on_credits of [false, null]) {
      const billing = fixture.billing?.ok
        ? { ...fixture.billing, data: { ...fixture.billing.data, keep_going_on_credits } }
        : fixture.billing

      const view = deriveBillingView(billing, fixture.subscription)

      expect(view.usageRows[2]?.caption).toBe('Monthly allowance used up, other included models still work')
    }
  })

  it('never says credits cover a used-up large-model allowance when no top-up balance is left', () => {
    const fixture = windowFixtures['window-low']
    // Keep going on credits is on, but the balance is $0: the server answers credits_pay false.
    const view = deriveBillingView(...withKeepGoing(fixture, { credits_pay: false, keep_going_on_credits: true }))

    expect(view.usageRows[2]?.caption).toBe('Monthly allowance used up, other included models still work')
  })

  it('captions every gauge as paused when the renewal payment failed', () => {
    const fixture = windowFixtures['window-paused']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    for (const row of view.usageRows.slice(0, 3)) {
      expect(row.caption).toBe('Paused: subscription payment failed')
    }
  })

  it('a pause for any other reason does not claim a payment failed', () => {
    const fixture = windowFixtures['window-paused']
    const billing = fixture.billing.ok ? fixture.billing.data : undefined
    const subscription = fixture.subscription.ok ? fixture.subscription.data : undefined
    const planUsage = { ...billing!.plan_usage!, paused_reason: 'unknown' }

    const view = deriveBillingView(
      okBilling({ ...billing!, plan_usage: planUsage }),
      okSubscription({ ...subscription!, plan_usage: planUsage })
    )

    for (const row of view.usageRows.slice(0, 3)) {
      expect(row.caption).toBe('Paused: see Billing in the Portal')
    }
  })

  it('names the window plan on the Usage section, and nothing on a credit-grant plan', () => {
    const win = windowFixtures['window-healthy']
    expect(deriveBillingView(win.billing, win.subscription).usagePlanName).toBe('Window Plan')
    expect(
      deriveBillingView(okBilling(todayBillingState), okSubscription(todaySubscriptionState)).usagePlanName
    ).toBeUndefined()
  })

  it('keeps the dollar subscription row for a credit-grant plan (no plan_usage window)', () => {
    const view = deriveBillingView(okBilling(todayBillingState), okSubscription(todaySubscriptionState))

    expect(view.usageRows.map(row => row.id)).toEqual(['subscription_credits', 'topup_credits', 'monthly_cap'])
  })
})

describe('deriveBillingView', () => {
  it.each(['zh', 'zh-hant'] as const)(
    'localizes every billing fixture in %s without changing status, amounts or control policy',
    locale => {
      const b = TRANSLATIONS[locale].settings.billing

      for (const fixture of Object.values(billingDevFixtures)) {
        const english = deriveBillingView(fixture.billing, fixture.subscription)
        const view = deriveBillingView(fixture.billing, fixture.subscription, b)
        expect(view.status).toBe(english.status)
        expect(view.summary[0].label).not.toBe(english.summary[0].label)
        expect(view.usageRows.map(row => row.id)).toEqual(english.usageRows.map(row => row.id))
        expect(view.usageRows.map(row => row.bar?.value)).toEqual(english.usageRows.map(row => row.bar?.value))
        expect(view.topupRow?.chips).toEqual(english.topupRow?.chips)
        expect(view.topupRow?.action?.disabled).toEqual(english.topupRow?.action?.disabled)
        expect(view.plan?.tierName).toEqual(english.plan?.tierName)
        expect(view.plan?.price).toEqual(english.plan?.price)

        if (english.notice) {
          expect(view.notice?.title).not.toBe(english.notice.title)
          expect(view.notice?.action?.url).toEqual(english.notice.action?.url)
        }
      }

      const free = deriveBillingView(
        okBilling({ ...loggedOutBillingState, free_tier_account: true }),
        okSubscription(loggedOutSubscriptionState),
        b
      )

      expect(free.notice?.title).toBe(b.freeTier.title)
      expect(free.status).toBe('free_tier')
      expect(free.usageRows).toEqual([])
    }
  )

  it.each(['zh', 'zh-hant'] as const)(
    'localizes known refusal titles in %s while preserving identifiers, interpolations and remedies',
    locale => {
      const copy = TRANSLATIONS[locale].settings.billing.errors

      const kinds: BillingRefusal['kind'][] = [
        'consent_required',
        'insufficient_scope',
        'remote_spending_revoked',
        'session_revoked',
        'cli_billing_disabled',
        'remote_spending_disabled',
        'role_required',
        'idempotency_conflict',
        'no_payment_method',
        'org_access_denied',
        'monthly_cap_exceeded',
        'rate_limited',
        'temporarily_unavailable',
        'stripe_unavailable',
        'upgrade_cap_exceeded',
        'endpoint_unavailable',
        'timeout',
        'transport',
        'unknown'
      ]

      for (const kind of kinds) {
        const refusal: BillingRefusal = {
          kind,
          message: '',
          retryAfter: 120,
          portalUrl: 'https://fixture.test/billing',
          actor: 'admin',
          payload: { remainingUsd: '17.42' }
        }

        const before = structuredClone(refusal)
        const english = resolveRefusal(refusal)
        const local = resolveRefusal(refusal, copy)
        expect(local.title).not.toBe(english.title)
        expect(local.message).not.toBe(english.message)
        expect(local.action).toEqual(english.action)
        expect(refusal).toEqual(before)

        if (kind === 'monthly_cap_exceeded') {
          expect(local.message).toContain('17.42')
        }

        if (kind === 'stripe_unavailable') {
          expect(local.message).toContain('2')
        }
      }

      expect(resolveRefusal({ kind: 'unknown', message: 'Server notice Ω' }, copy).message).toBe('Server notice Ω')
    }
  )

  it('derives the deployed-today shape with fail-open disabled charge controls', () => {
    const view = deriveBillingView(okBilling(todayBillingState), okSubscription(todaySubscriptionState))

    expect(view.status).toBe('normal')
    expect(view.summary).toContainEqual({ id: 'balance', label: 'Balance', value: '$996.47' })
    expect(view.summary).toContainEqual({ id: 'plan', label: 'Plan', value: 'Ultra · $200/mo' })
    expect(view.topupRow?.chips).toBeUndefined()
    expect(view.refillRow).toMatchObject({
      action: { label: 'Manage' },
      pill: { label: 'Enabled', tone: 'primary' }
    })
    // todayBillingState cannot charge, so Manage must leave for the portal rather
    // than open an in-app editor that would 403.
    expect(view.refillRow?.manageInApp).toBeUndefined()
    expect(view.usageRows.map(row => row.id)).toEqual(['subscription_credits', 'topup_credits', 'monthly_cap'])
  })

  it('derives the post-train shape with card provenance, presets, and denominated usage bars', () => {
    const view = deriveBillingView(okBilling(postTrainBillingState), okSubscription(postTrainSubscriptionState))

    expect(view.status).toBe('normal')
    expect(view.paymentRow?.value).toBe('Visa •••• 4242 - subscription card')
    expect(view.topupRow?.chips?.map(chip => chip.label)).toEqual(['$25', '$50', '$100'])
    expect(view.plan?.link?.url).toBe('https://portal.nousresearch.com/manage-subscription?org_id=org_123')
    expect(view.usageRows.find(row => row.id === 'subscription_credits')).toMatchObject({
      bar: { value: 0.4 },
      value: '$40 of $100 left'
    })
  })

  it('points divergent auto-refill cards at the portal for reconciliation', () => {
    const view = deriveBillingView(
      okBilling({
        ...todayBillingState,
        auto_reload: {
          ...todayBillingState.auto_reload,
          card: { kind: 'distinct', payment_method_id: 'pm_1', brand: 'mastercard', last4: '4444' }
        }
      }),
      okSubscription(todaySubscriptionState)
    )

    expect(view.refillRow?.caption).toContain('Mastercard ••4444')
    expect(view.refillRow?.caption).toContain('reconcile')
    expect(view.refillRow?.action).toEqual({
      label: 'Reconcile ↗',
      url: 'https://portal.nousresearch.com/billing'
    })
  })

  it('degrades safely when a divergent auto-refill card has no display details', () => {
    const view = deriveBillingView(
      okBilling({
        ...todayBillingState,
        auto_reload: {
          ...todayBillingState.auto_reload,
          card: { kind: 'distinct', payment_method_id: 'pm_1', brand: null, last4: null }
        }
      }),
      okSubscription(todaySubscriptionState)
    )

    expect(view.refillRow?.caption).toContain('a different card')
    expect(view.refillRow?.caption).not.toContain('null')
    expect(view.refillRow?.action?.url).toBe('https://portal.nousresearch.com/billing')
  })

  it('keeps buy credit controls visible but disabled when no card is on file', () => {
    const fixture = billingDevFixtures['no-card']
    const view = deriveBillingView(fixture.billing, fixture.subscription)
    const buyCredits = view.topupRow

    expect(buyCredits).toMatchObject({
      action: { disabled: true, label: 'Buy' },
      // The no-card blocker is explained once by the page-level notice, not
      // duplicated (emoji and all) into the row description.
      description: 'A single charge on your card, added to your balance today.'
    })
    expect(buyCredits?.chips?.map(chip => chip.disabled)).toEqual([true, true, true])
    // The page still leads with the warn banner naming the blocker + fix.
    expect(view.notice).toMatchObject({ title: 'No payment method on file', tone: 'warn' })
  })

  it('derives a calm logged-out card with no account or usage rows', () => {
    const view = deriveBillingView(okBilling(loggedOutBillingState), okSubscription(loggedOutSubscriptionState))

    expect(view.status).toBe('logged_out')
    expect(view.summary.map(item => item.value)).toEqual(['—', '—', '—'])
    expect(view.notice).toMatchObject({
      title: 'Connect your Nous account'
    })
    expect(view.paymentRow).toBeUndefined()
    expect(view.topupRow).toBeUndefined()
    expect(view.refillRow).toBeUndefined()
    expect(view.usageRows).toEqual([])
  })

  it('signs in from the logged-out notice through the shared sign-in dialog, not a portal link', () => {
    // A plain portal link never writes a credential, so the page would stay logged out forever
    // (#87792). The action must open the one Nous sign-in dialog (device-code + poll).
    $freeTierSignIn.set({ status: 'closed' })
    const view = deriveBillingView(okBilling(loggedOutBillingState), okSubscription(loggedOutSubscriptionState))

    expect(view.notice?.action?.url).toBeUndefined()
    view.notice?.action?.onSelect?.()
    expect($freeTierSignIn.get()).toEqual({ status: 'requested' })
    $freeTierSignIn.set({ status: 'closed' })
  })

  it('derives the free-tier view before the logged-out one, with nothing to pay', () => {
    // A free-tier install is logged_in:false, so this branch must win — otherwise
    // the generic "connect your account" notice sends the user to the portal.
    const view = deriveBillingView(
      okBilling({ ...loggedOutBillingState, free_tier_account: true, free_tier_model: 'nous/welcome' }),
      okSubscription(loggedOutSubscriptionState)
    )

    expect(view.status).toBe('free_tier')
    expect(view.notice).toMatchObject({ title: "You're on the Nous free tier", tone: 'info' })
    expect(view.notice?.action?.label).toBe('Sign in')
    expect(view.summary).toEqual([
      { id: 'plan', label: 'Plan', value: 'Free tier' },
      { id: 'model', label: 'Model', value: 'nous/welcome' },
      { id: 'connectors', label: 'Connectors', tone: 'primary', value: 'Included' }
    ])
    expect(view.plan).toMatchObject({ tierName: 'Nous · free tier' })
    expect(view.plan?.action).toBeUndefined()
    expect(view.planFootnote).toContain('no balance and nothing to pay')
    expect(view.paymentRow).toBeUndefined()
    expect(view.topupRow).toBeUndefined()
    expect(view.refillRow).toBeUndefined()
    expect(view.tiers).toEqual([])
    expect(view.usageRows).toEqual([])
  })

  it('derives a refusal notice when billing.state is unavailable', () => {
    const view = deriveBillingView(endpointUnavailableBilling, okSubscription(todaySubscriptionState))

    expect(view.status).toBe('refusal')
    expect(view.summary.map(item => item.value)).toEqual(['—', '—', '—'])
    expect(view.notice).toMatchObject({
      title: 'Billing endpoint unavailable'
    })
    expect(view.paymentRow).toBeUndefined()
    expect(view.topupRow).toBeUndefined()
    expect(view.refillRow).toBeUndefined()
  })

  it('keeps subscription unavailable as a plan-card degradation with a live portal link', () => {
    const view = deriveBillingView(okBilling(todayBillingState), endpointUnavailableSubscription)

    expect(view.status).toBe('normal')
    expect(view.plan).toMatchObject({
      caption: 'Subscription details are unavailable; opening the portal is still available.',
      tierName: 'Ultra'
    })
    expect(view.plan?.action).toBeUndefined()
    // The caption promises the portal is still reachable — so the link must exist.
    expect(view.plan?.link).toMatchObject({
      label: 'Adjust plan ↗',
      url: 'https://portal.nousresearch.com/manage-subscription'
    })
  })

  it('marks subscription remaining bars as ok above 10% and danger at or below 10%', () => {
    const elevenPercent = subscriptionCreditsRowForRemaining('24.2')

    expect(elevenPercent?.bar?.state).toBe('ok')
    expect(elevenPercent?.bar?.value).toBeCloseTo(0.11)
    expect(usageRowFor('healthy', 'subscription_credits')?.bar).toMatchObject({
      state: 'ok',
      value: 0.6
    })

    // Owner wording is "green until 10%, then red"; the exact 10% boundary is red.
    expect(usageRowFor('boundary', 'subscription_credits')?.bar).toMatchObject({
      state: 'danger',
      value: 0.1
    })

    expect(usageRowFor('low', 'subscription_credits')?.bar).toMatchObject({
      state: 'danger',
      value: 0.09
    })
  })

  it('marks empty or overdrawn subscription bars as danger with a full danger track', () => {
    const row = usageRowFor('empty-overdrawn', 'subscription_credits')

    expect(row?.value).toBe('$0 of $220 left · $0.79 over')
    expect(row?.bar).toMatchObject({
      state: 'danger',
      track: 'danger',
      value: 0
    })
  })

  it('marks monthly cap bars as neutral below 90% and danger at or above 90%', () => {
    expect(usageRowFor('healthy', 'monthly_cap')?.bar).toMatchObject({
      state: 'ok',
      value: 0.89
    })

    expect(monthlyCapRowForSpent('90')?.bar).toMatchObject({
      state: 'danger',
      value: 0.9
    })

    expect(usageRowFor('cap-near', 'monthly_cap')?.bar).toMatchObject({
      state: 'danger',
      value: 0.92
    })

    expect(usageRowFor('cap-hit', 'monthly_cap')?.bar).toMatchObject({
      state: 'danger',
      track: 'danger',
      value: 1
    })
  })

  it('renders top-up balance as a bare amount — no bar (no denominator exists)', () => {
    const view = deriveBillingView(okBilling(postTrainBillingState), okSubscription(postTrainSubscriptionState))
    const topup = view.usageRows.find(row => row.id === 'topup_credits')

    expect(topup?.value).toBe('$75')
    expect(topup?.bar).toBeUndefined()
  })
})

describe('payment methods and signed-in identity', () => {
  it('recognizes a Stripe Link method with no card and enables buying credits', () => {
    const view = deriveBillingView(okBilling(linkPaymentBillingState), okSubscription(postTrainSubscriptionState))

    // No false "No payment method on file" banner.
    expect(view.notice).toBeUndefined()
    expect(view.paymentRow).toMatchObject({
      action: { label: 'Update', url: 'https://portal.nousresearch.com/billing' },
      value: 'Link (alex@example.com) - customer default'
    })
    // The enabled branch carries the normal description, not a refusal reason.
    expect(view.topupRow?.description).toBe('A single charge on your card, added to your balance today.')
    expect(hasPaymentMethod(linkPaymentBillingState)).toBe(true)
  })

  it('treats an unknown payment-method kind as a method on file', () => {
    const view = deriveBillingView(
      okBilling({
        ...postTrainBillingState,
        card: null,
        payment_method: { kind: 'unknown', raw_kind: 'us_bank_account', resolved_via: null }
      }),
      okSubscription(postTrainSubscriptionState)
    )

    expect(view.notice).toBeUndefined()
    expect(view.paymentRow?.value).toBe('Payment method on file')
    expect(view.topupRow?.description).toBe('A single charge on your card, added to your balance today.')
  })

  it('shows a wallet-wrapped card with a friendly wallet label and provenance', () => {
    const view = deriveBillingView(
      okBilling({
        ...postTrainBillingState,
        payment_method: {
          kind: 'card',
          brand: 'mastercard',
          last4: '4444',
          wallet: 'google_pay',
          resolved_via: 'autoRefill'
        }
      }),
      okSubscription(postTrainSubscriptionState)
    )

    expect(view.paymentRow?.value).toBe('Mastercard •••• 4444 · Google Pay - auto-refill card')
  })

  it('lets a FINANCE_ADMIN (can_change_plan, not is_admin) buy credits', () => {
    const view = deriveBillingView(
      okBilling({ ...postTrainBillingState, can_change_plan: true, is_admin: false }),
      okSubscription(postTrainSubscriptionState)
    )

    expect(view.notice).toBeUndefined()
    expect(view.topupRow?.description).toBe('A single charge on your card, added to your balance today.')
  })

  it('still warns and disables buying when no method is truly on file', () => {
    const view = deriveBillingView(
      okBilling({ ...postTrainBillingState, card: null, payment_method: null }),
      okSubscription(postTrainSubscriptionState)
    )

    expect(view.notice).toMatchObject({ title: 'No payment method on file', tone: 'warn' })
    expect(view.paymentRow).toMatchObject({ action: { label: 'Add payment method' } })
    expect(view.paymentRow?.value).toBeUndefined()
    expect(view.topupRow?.chips?.map(chip => chip.disabled)).toEqual([true, true, true])
    expect(hasPaymentMethod({ card: null, payment_method: null })).toBe(false)
  })

  it('exposes the signed-in email, org and role on the normal view', () => {
    const view = deriveBillingView(okBilling(linkPaymentBillingState), okSubscription(postTrainSubscriptionState))

    expect(view.account).toEqual({
      email: 'alex@acme.example',
      orgName: 'Acme Research',
      role: 'OWNER'
    })
  })

  it('shows a load error instead of "Connect your Nous account" on a gateway failure', () => {
    const view = deriveBillingView(
      okBilling({ ...loggedOutBillingState, error: 'gateway closed' }),
      okSubscription(loggedOutSubscriptionState)
    )

    expect(view.notice).toMatchObject({ title: 'Could not load your billing account', tone: 'warn' })
    expect(view.notice?.title).not.toBe('Connect your Nous account')
  })

  it('shows a load error, not a sign-in prompt, when only subscription.state fails transiently', () => {
    const view = deriveBillingView(
      okBilling({ ...todayBillingState, logged_in: true }),
      okSubscription({ ...todaySubscriptionState, error: 'gateway closed', logged_in: false })
    )

    expect(view.notice).toMatchObject({ title: 'Could not load your billing account', tone: 'warn' })
    expect(view.notice?.title).not.toBe('Connect your Nous account')
    expect(view.notice?.action).toBeUndefined()
  })

  it('renders an unrecognized future payment-method kind neutrally without a card view', () => {
    const view = deriveBillingView(
      okBilling({
        ...postTrainBillingState,
        card: null,
        payment_method: {
          kind: 'us_bank_account',
          raw_kind: 'us_bank_account',
          resolved_via: null
        } as unknown as BillingStateResponse['payment_method']
      }),
      okSubscription(postTrainSubscriptionState)
    )

    expect(view.notice).toBeUndefined()
    expect(view.paymentRow?.value).toBe('Payment method on file')
    expect(view.topupRow?.description).toBe('A single charge on your card, added to your balance today.')
  })
})

describe('derivePlanCard (current-plan card)', () => {
  it('offers an in-app "View plans" button for a free personal account that can change plans', () => {
    const fixture = billingDevFixtures['free-personal']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.plan).toMatchObject({ action: { label: 'View plans' }, tierName: 'Free' })
    expect(view.plan?.link).toBeUndefined()
  })

  it('offers an in-app "Change plan" button for a personal subscriber', () => {
    const fixture = billingDevFixtures['subscriber-personal']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.plan).toMatchObject({ action: { label: 'Change plan' }, price: '$20', tierName: 'Plus' })
    expect(view.plan?.link).toBeUndefined()
  })

  it('gives teams a portal escape hatch and no in-app button', () => {
    // todaySubscriptionState is context: 'team'.
    const view = deriveBillingView(okBilling(todayBillingState), okSubscription(todaySubscriptionState))

    expect(view.plan?.action).toBeUndefined()
    expect(view.plan?.link).toMatchObject({
      label: 'Adjust plan ↗',
      url: 'https://portal.nousresearch.com/manage-subscription?org_id=sid-5'
    })
  })

  it('gives non-changing members a portal link but no in-app button', () => {
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({ ...todaySubscriptionState, can_change_plan: false, context: 'personal' })
    )

    expect(view.plan?.action).toBeUndefined()
    expect(view.plan?.link).toMatchObject({
      label: 'Adjust plan ↗',
      url: 'https://portal.nousresearch.com/manage-subscription?org_id=sid-5'
    })
  })

  it('withholds the in-app button (no dead click) and offers the portal link when nothing is actionable', () => {
    // A subscriber whose only enabled tier is the one they are already on: the grid
    // would show a single inert card, so the "Change plan" button must not appear.
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        can_change_plan: true,
        context: 'personal',
        current: { ...todaySubscriptionState.current, tier_id: 'solo', tier_name: 'Solo' },
        tiers: [
          {
            dollars_per_month_display: '$10',
            is_current: true,
            is_enabled: true,
            monthly_credits: '10',
            name: 'Solo',
            tier_id: 'solo',
            tier_order: 0
          }
        ]
      })
    )

    expect(view.tiers.map(tier => tier.state)).toEqual(['current'])
    expect(view.plan?.action).toBeUndefined()
    expect(view.plan?.link?.label).toBe('Adjust plan ↗')
  })

  it('gives a top-tier subscriber a portal link, not a dead in-app button', () => {
    // On the highest tier, every enabled tile below is a downgrade — but downgrades are
    // themselves actionable in-app at ticket 11, so this stays a "Change plan" account.
    // (The dead-grid case is a subscriber whose only tile is `current`; covered above.)
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        can_change_plan: true,
        context: 'personal',
        current: { ...todaySubscriptionState.current, tier_id: 'top', tier_name: 'Ultra' },
        tiers: [
          {
            dollars_per_month_display: '$0',
            is_current: false,
            is_enabled: true,
            monthly_credits: '0.1',
            name: 'Free',
            tier_id: 't_free',
            tier_order: 0
          },
          {
            dollars_per_month_display: '$200',
            is_current: true,
            is_enabled: true,
            monthly_credits: '220',
            name: 'Ultra',
            tier_id: 'top',
            tier_order: 1
          }
        ]
      })
    )

    expect(view.tiers.some(tier => tier.state === 'upgrade')).toBe(false)
    // Free below is an in-app downgrade → still actionable → in-app button.
    expect(view.plan?.action).toMatchObject({ label: 'Change plan' })
  })

  it('surfaces a scheduled downgrade as the plan-card pending state (drives the undo)', () => {
    const fixture = billingDevFixtures['pending-downgrade']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.plan).toMatchObject({
      action: { label: 'Change plan' },
      caption: 'Changes to Free on Aug 15.',
      pending: { kind: 'downgrade', tierName: 'Free', when: 'Aug 15' },
      tierName: 'Plus'
    })
  })

  it('surfaces a scheduled cancellation as "Cancels on …" with the same undo and no grid marker', () => {
    const fixture = billingDevFixtures['pending-cancellation']
    const view = deriveBillingView(fixture.billing, fixture.subscription)

    expect(view.plan).toMatchObject({
      action: { label: 'Change plan' },
      caption: 'Cancels on Aug 15.',
      pending: { kind: 'cancellation', when: 'Aug 15' },
      tierName: 'Plus'
    })
    // A cancellation has no target tier → nothing to mark in the grid.
    expect(view.tiers.some(tier => tier.state === 'scheduled')).toBe(false)
  })

  it('lets a pending downgrade win over a cancellation when both are set', () => {
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        can_change_plan: true,
        context: 'personal',
        current: {
          ...todaySubscriptionState.current,
          cancel_at_period_end: true,
          cancellation_effective_at: '2026-09-01T00:00:00Z',
          cancellation_effective_display: 'Sep 1',
          pending_downgrade_at: '2026-08-15T00:00:00Z',
          pending_downgrade_display: 'Aug 15',
          pending_downgrade_tier_name: 'Free',
          tier_id: 'plus',
          tier_name: 'Plus'
        },
        tiers: [
          {
            dollars_per_month_display: '$0',
            is_current: false,
            is_enabled: true,
            monthly_credits: '0.1',
            name: 'Free',
            tier_id: 'free',
            tier_order: 0
          },
          {
            dollars_per_month_display: '$20',
            is_current: true,
            is_enabled: true,
            monthly_credits: '22',
            name: 'Plus',
            tier_id: 'plus',
            tier_order: 1
          }
        ]
      })
    )

    // Downgrade wins (names a concrete target); card + grid agree on it.
    expect(view.plan?.pending).toMatchObject({ kind: 'downgrade', tierName: 'Free' })
    expect(view.plan?.caption).toBe('Changes to Free on Aug 15.')
    expect(view.tiers.find(tier => tier.name === 'Free')?.state).toBe('scheduled')
  })

  it('offers only the portal link when the tier catalog is empty', () => {
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        can_change_plan: true,
        context: 'personal',
        current: null,
        tiers: []
      })
    )

    expect(view.tiers).toEqual([])
    expect(view.plan?.action).toBeUndefined()
    expect(view.plan?.link?.label).toBe('Adjust plan ↗')
  })
})

describe('derivePlanTiers (plans grid)', () => {
  it('marks the current tier, upgrades, and in-app downgrades for a subscriber', () => {
    const fixture = billingDevFixtures['subscriber-personal']
    const view = deriveBillingView(fixture.billing, fixture.subscription)
    const byName = Object.fromEntries(view.tiers.map(tier => [tier.name, tier]))

    expect(view.tiers.map(tier => tier.name)).toEqual(['Free', 'Plus', 'Super', 'Ultra'])
    expect(byName.Free.state).toBe('downgrade')
    // Downgrades act in-app (no portal URL / caption) — the PlanCard wires the confirm flow.
    expect('action' in byName.Free).toBe(false)
    expect(byName.Plus.state).toBe('current')
    expect('action' in byName.Plus).toBe(false)
    expect(byName.Super).toMatchObject({
      action: {
        url: 'https://portal.nousresearch.com/manage-subscription?org_id=org_personal_plus&plan=cltier222super222personal'
      },
      creditsDisplay: '$110 credits/mo',
      state: 'upgrade'
    })
    expect(byName.Ultra.state).toBe('upgrade')
  })

  it('marks the pending downgrade target "scheduled" (inert) while other tiers stay actionable', () => {
    const fixture = billingDevFixtures['pending-downgrade']
    const view = deriveBillingView(fixture.billing, fixture.subscription)
    const byName = Object.fromEntries(view.tiers.map(tier => [tier.name, tier]))

    // Free is the scheduled target → inert marker, not another "Downgrade".
    expect(byName.Free.state).toBe('scheduled')
    expect('action' in byName.Free).toBe(false)
    expect(byName.Plus.state).toBe('current')
    // Reschedule stays possible on the other lower/higher tiers.
    expect(byName.Super.state).toBe('upgrade')
    expect(byName.Ultra.state).toBe('upgrade')
  })

  it('marks the free/lowest tier current (inert) and every paid tier an upgrade when there is no subscription', () => {
    const fixture = billingDevFixtures['free-personal']
    const view = deriveBillingView(fixture.billing, fixture.subscription)
    const byName = Object.fromEntries(view.tiers.map(tier => [tier.name, tier]))

    // No "subscribe to Free" — the $0 tier is the current plan, not a choice.
    expect(view.tiers.map(tier => tier.state)).toEqual(['current', 'upgrade', 'upgrade', 'upgrade'])
    expect('action' in byName.Free).toBe(false)
    // No downgrade state can exist without a subscription.
    expect(view.tiers.some(tier => tier.state === 'downgrade')).toBe(false)
    expect(byName.Plus).toMatchObject({
      action: {
        url: 'https://portal.nousresearch.com/manage-subscription?org_id=org_personal_free&plan=cltier111plus1111personal'
      }
    })
  })

  it('still lists a tier whose name has no art mapping (text-only card, no layout break)', () => {
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        context: 'personal',
        current: null,
        tiers: [
          {
            dollars_per_month_display: '$0',
            is_current: false,
            is_enabled: true,
            monthly_credits: '0.1',
            name: 'Free',
            tier_id: 'cltier_free_0000',
            tier_order: 0
          },
          {
            dollars_per_month_display: '$5',
            is_current: false,
            is_enabled: true,
            monthly_credits: '5',
            name: 'Mystery',
            tier_id: 'cltier_mystery_0000',
            tier_order: 5
          }
        ]
      })
    )

    // The unknown-named paid tier still lists (art resolves to null → text-only).
    expect(view.tiers.map(tier => tier.name)).toEqual(['Free', 'Mystery'])
    expect(view.tiers.find(tier => tier.name === 'Mystery')?.state).toBe('upgrade')
  })

  it('keeps a grandfathered (is_enabled:false) CURRENT tier inert and orders downgrades against it', () => {
    // NAS marks a grandfathered current tier is_enabled:false. It must still appear
    // (inert "Current plan") and define the order boundary — lower enabled tiers are
    // downgrades, higher ones are Choose.
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        context: 'personal',
        current: { ...todaySubscriptionState.current, tier_id: 'legacy_mid', tier_name: 'Legacy' },
        tiers: [
          {
            dollars_per_month_display: '$5',
            is_current: false,
            is_enabled: true,
            monthly_credits: '5',
            name: 'Basic',
            tier_id: 'basic',
            tier_order: 0
          },
          {
            dollars_per_month_display: '$15',
            is_current: true,
            is_enabled: false,
            monthly_credits: '15',
            name: 'Legacy',
            tier_id: 'legacy_mid',
            tier_order: 1
          },
          {
            dollars_per_month_display: '$40',
            is_current: false,
            is_enabled: true,
            monthly_credits: '40',
            name: 'Ultra',
            tier_id: 'ultra',
            tier_order: 2
          }
        ]
      })
    )

    const byName = Object.fromEntries(view.tiers.map(tier => [tier.name, tier]))

    expect(view.tiers.map(tier => tier.name)).toEqual(['Basic', 'Legacy', 'Ultra'])
    expect(byName.Legacy.state).toBe('current')
    expect('action' in byName.Legacy).toBe(false)
    expect(byName.Basic.state).toBe('downgrade')
    expect('action' in byName.Basic).toBe(false)
    expect(byName.Ultra).toMatchObject({ action: { label: 'Choose ↗' }, state: 'upgrade' })
  })

  it('backs Choose URLs with billing.portal_url (org_id + plan intact) when the subscription has no portal_url', () => {
    const view = deriveBillingView(
      okBilling({ ...todayBillingState, portal_url: 'https://billing.example.com/x' }),
      okSubscription({
        ...todaySubscriptionState,
        can_change_plan: true,
        context: 'personal',
        current: null,
        portal_url: null,
        tiers: [
          {
            dollars_per_month_display: '$0',
            is_current: false,
            is_enabled: true,
            monthly_credits: '0.1',
            name: 'Free',
            tier_id: 'free0',
            tier_order: 0
          },
          {
            dollars_per_month_display: '$20',
            is_current: false,
            is_enabled: true,
            monthly_credits: '22',
            name: 'Plus',
            tier_id: 'plus1',
            tier_order: 1
          }
        ]
      })
    )

    expect(view.tiers.find(tier => tier.name === 'Plus')).toMatchObject({
      action: { url: 'https://billing.example.com/manage-subscription?org_id=sid-5&plan=plus1' }
    })
  })

  it('drops grandfathered (is_enabled: false) tiers from the grid', () => {
    const view = deriveBillingView(
      okBilling(todayBillingState),
      okSubscription({
        ...todaySubscriptionState,
        context: 'personal',
        current: null,
        tiers: [
          {
            dollars_per_month_display: '$20',
            is_current: false,
            is_enabled: true,
            monthly_credits: '22',
            name: 'Plus',
            tier_id: 'plus',
            tier_order: 1
          },
          {
            dollars_per_month_display: '$9',
            is_current: false,
            is_enabled: false,
            monthly_credits: '9',
            name: 'Legacy',
            tier_id: 'legacy',
            tier_order: 1
          }
        ]
      })
    )

    expect(view.tiers.map(tier => tier.name)).toEqual(['Plus'])
  })
})

describe('buildManageSubscriptionUrl', () => {
  it('mirrors the TUI manage-subscription URL construction', () => {
    expect(
      buildManageSubscriptionUrl({
        org_id: 'org_123',
        portal_url: 'https://portal.nousresearch.com/billing'
      })
    ).toBe('https://portal.nousresearch.com/manage-subscription?org_id=org_123')
  })

  it('appends plan=<tierId> when a tier is chosen', () => {
    expect(
      buildManageSubscriptionUrl(
        { org_id: 'org_123', portal_url: 'https://portal.nousresearch.com/billing' },
        null,
        'tier_abc'
      )
    ).toBe('https://portal.nousresearch.com/manage-subscription?org_id=org_123&plan=tier_abc')
  })

  it('applies org_id + plan to the hard-coded portal fallback when no portal_url resolves', () => {
    // Regression: the fallback must be the last-resort ORIGIN, not a bare return that
    // silently drops org_id/plan.
    expect(buildManageSubscriptionUrl({ org_id: 'org_z', portal_url: null }, null, 'tier_q')).toBe(
      'https://portal.nousresearch.com/manage-subscription?org_id=org_z&plan=tier_q'
    )
  })
})

describe('formatMonthlyCreditsDelta', () => {
  it('renders a bare negative decimal as signed dollars, never a raw number', () => {
    // Credits are DOLLARS — "-88" must not render bare.
    expect(formatMonthlyCreditsDelta('-88')).toBe('−$88/mo')
  })

  it('renders a positive delta with a plus sign and dollar formatting', () => {
    expect(formatMonthlyCreditsDelta('40')).toBe('+$40/mo')
    expect(formatMonthlyCreditsDelta('-12.50')).toBe('−$12.50/mo')
  })

  it('hides the line (null) for a zero or absent delta', () => {
    expect(formatMonthlyCreditsDelta('0')).toBeNull()
    expect(formatMonthlyCreditsDelta(null)).toBeNull()
    expect(formatMonthlyCreditsDelta(undefined)).toBeNull()
    expect(formatMonthlyCreditsDelta('')).toBeNull()
  })
})
