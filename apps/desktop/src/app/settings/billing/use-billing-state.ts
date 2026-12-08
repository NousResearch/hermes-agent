import { gaugeScope, gaugeTitle, PAYMENT_PAUSE_REASON } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'

import type { Translations } from '@/i18n'
import { en } from '@/i18n/en'
import { fmtDate } from '@/lib/time'
import { formatPercentUsed, formatResetsIn } from '@/lib/usage-percent'
import { FREE_TIER_MODEL } from '@/store/free-tier'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'

import type { BillingRefusal, BillingResult } from './api'
import { useBillingApi, useBillingScopeKey } from './api'
import { resolveRefusal } from './errors'
import type {
  BillingStateResponse,
  PlanUsage,
  SubscriptionStateResponse,
  SubscriptionTierOption,
  UsageModelData
} from './types'
import { $stepUpInFlight } from './use-step-up'

export const EMPTY_BILLING_VALUE = '—'
export const FALLBACK_PORTAL_BILLING_URL = 'https://portal.nousresearch.com/billing'
export const FALLBACK_PORTAL_URL = 'https://portal.nousresearch.com'

/**
 * `card` is a lossy older view: it is populated only when the stored method is a
 * card, so `!card` does NOT mean "nothing on file". Newer gateways send the typed
 * `payment_method` union (Link, wallets, unknown kinds); older ones omit it.
 */
export function hasPaymentMethod(billing: Pick<BillingStateResponse, 'card' | 'payment_method'>): boolean {
  return Boolean(billing.payment_method ?? billing.card)
}

// The billing endpoint is the authoritative source of truth for balance / cap /
// plan — the inference `x-nous-credits-*` headers are best-effort and can drift
// out of sync (notably in team/org accounts where another member's spend moves
// the shared balance without ever touching THIS client's headers). So the page
// never trusts a cache: `staleTime: 0` + `refetchOnMount: 'always'` force a
// fresh fetch every time it opens or regains focus, and it keeps polling every
// 30s while mounted (react-query only ticks an active observer; it pauses when
// the window is backgrounded — refetchIntervalInBackground defaults to false).
// A `credits.*` notice crossing additionally invalidates ['billing','state'] to
// pull the change in immediately rather than waiting for the next poll tick.
const BILLING_QUERY_OPTIONS = {
  refetchInterval: 30_000,
  refetchOnMount: 'always',
  refetchOnWindowFocus: true,
  retry: false,
  staleTime: 0
} as const

export interface BillingSummaryItemView {
  /** Stable identity: a layout that drops a tile its own row already shows matches on this, never the label. */
  id: 'autoRefill' | 'balance' | 'connectors' | 'model' | 'plan'
  label: string
  tone?: 'muted' | 'primary'
  value: string
}

export interface BillingNoticeView {
  /** Either an external portal hop (`url`) or an in-app action (`onSelect`) —
   *  a discriminated pair, so a consumer never has to guard for "both" or
   *  "neither". */
  action?:
    { label: string; onSelect: () => void; url?: undefined } | { label: string; onSelect?: undefined; url: string }
  message: string
  title: string
  /** `warn` = an actionable blocker (e.g. no card); `info` = neutral guidance. */
  tone?: 'info' | 'warn'
}

export interface BillingRowActionView {
  disabled?: boolean
  label: string
  url?: string
}

export interface BillingChipView {
  disabled: boolean
  label: string
  /** When set, clicking the chip opens this URL externally. */
  url?: string
}

export interface BillingAccountRowView {
  action?: BillingRowActionView
  caption?: string
  chips?: BillingChipView[]
  description: string
  id: 'auto_reload' | 'buy_credits' | 'payment_method'
  /** The auto-refill row that edits its amounts in place (canonical-card enabled). */
  manageInApp?: true
  pill?: {
    label: string
    tone: 'muted' | 'primary'
  }
  secondaryPill?: string
  title: string
  value?: string
}

/**
 * A change scheduled at period end that `subscription.resume` can undo. A downgrade
 * names its target tier (and marks it in the grid); a cancellation has no target
 * (the whole plan lapses), so the grid shows no marker for it.
 */
export type PendingPlanTransition =
  { kind: 'cancellation'; when: string } | { kind: 'downgrade'; tierName: string; when: string }

/**
 * The current-plan summary that replaces the old subscription row. Carries EITHER
 * one in-app `action` (View plans / Change plan) OR a portal `link` ("Adjust plan
 * ↗"), never both — a discriminated pair so consumers don't guard for the impossible
 * "both present" / "neither present" cases.
 */
export type BillingPlanCardView = {
  caption: string
  /** A scheduled downgrade / cancellation waiting at period end (drives the undo). */
  pending?: PendingPlanTransition
  price?: string
  tierName: string
} & (
  | {
      // `onSelect` overrides the card's default "open the plans grid" action —
      // the free-tier card signs in instead. Absent = the plans grid.
      action: { label: string; onSelect?: () => void }
      link?: undefined
    }
  | { action?: undefined; link: { label: string; url: string } }
  // The free-tier card is the "what you get" text alone: the page's one Sign in lives on the
  // notice above it, so the card carries neither an action nor a link.
  | { action?: undefined; link?: undefined }
)

interface BillingPlanTierBase {
  creditsDisplay?: string
  name: string
  priceDisplay: string
  tierId: string
}

/**
 * One card in the `bview=plans` grid, discriminated by `state`: `upgrade` carries its
 * portal `action`; `downgrade` is actionable IN-APP (the flow keys off `tierId`, so it
 * needs no url/caption); `scheduled` is the inert pending-downgrade target; `current`
 * is inert. The union lets consumers read `action` without defensive `?.`.
 */
export type BillingPlanTierView =
  | (BillingPlanTierBase & { state: 'current' })
  | (BillingPlanTierBase & { state: 'downgrade' })
  | (BillingPlanTierBase & { state: 'scheduled' })
  | (BillingPlanTierBase & { action: { label: string; url: string }; state: 'upgrade' })

export interface BillingUsageRowView {
  bar?: {
    label: string
    state: 'danger' | 'neutral' | 'ok' | 'warn'
    tone: 'cap' | 'subscription' | 'topup' | 'window'
    track?: 'danger'
    value: number
  }
  caption: string
  /** `window_<server id>` for a usage-window allowance. */
  id: 'monthly_cap' | 'subscription_credits' | 'topup_credits' | `window_${string}`
  title: string
  value: string
}

export interface BillingView {
  /** Signed-in identity, shown as the Account row on the normal (logged-in) page. */
  account?: { email?: string; orgName?: string; role?: string }
  notice?: BillingNoticeView
  /** Payment section row. Absent outside the normal (logged-in) state. */
  paymentRow?: BillingAccountRowView
  /** Current-plan card (Plan section). Absent until billing.state resolves. */
  plan?: BillingPlanCardView
  /** Small print under the Plan section. Only the free-tier view sets it. */
  planFootnote?: string
  /** Automatic-refill section row. */
  refillRow?: BillingAccountRowView
  status: 'free_tier' | 'loading' | 'logged_out' | 'normal' | 'refusal'
  summary: BillingSummaryItemView[]
  /** Live tier catalog for the plans sub-view (empty when unavailable). */
  tiers: BillingPlanTierView[]
  /** One-time top-up section row. */
  topupRow?: BillingAccountRowView
  /** Usage-window plan name for the Usage section; absent on every other plan. */
  usagePlanName?: string
  usageRows: BillingUsageRowView[]
}

export function useBillingState(enabled = true) {
  const api = useBillingApi()
  const scopeKey = useBillingScopeKey()
  // Paused while a Remote Spending approval swaps this terminal's login (see $stepUpInFlight).
  const pausedForStepUp = useStore($stepUpInFlight)

  return useQuery({
    ...BILLING_QUERY_OPTIONS,
    ...(pausedForStepUp ? { refetchInterval: false, refetchOnWindowFocus: false } : {}),
    enabled,
    queryFn: () => api.fetchBillingState(),
    queryKey: ['billing', 'state', scopeKey]
  })
}

export function useSubscriptionState(enabled = true) {
  const api = useBillingApi()
  const scopeKey = useBillingScopeKey()
  // A subscription refetch landing mid step-up would read the transient login and
  // collapse the page to logged_out; hold it until the swap settles.
  const pausedForStepUp = useStore($stepUpInFlight)

  return useQuery({
    ...BILLING_QUERY_OPTIONS,
    ...(pausedForStepUp ? { refetchInterval: false, refetchOnWindowFocus: false } : {}),
    enabled,
    queryFn: () => api.fetchSubscriptionState(),
    queryKey: ['billing', 'subscription', scopeKey]
  })
}

export function deriveBillingView(
  stateResult?: BillingResult<BillingStateResponse>,
  subscriptionResult?: BillingResult<SubscriptionStateResponse>,
  b: Translations['settings']['billing'] = en.settings.billing
): BillingView {
  if (!stateResult) {
    return {
      status: 'loading',
      summary: emptySummary(b),
      tiers: [],
      usageRows: []
    }
  }

  if (!stateResult.ok) {
    return {
      notice: refusalNotice(stateResult.refusal, b),
      status: 'refusal',
      summary: emptySummary(b),
      tiers: [],
      usageRows: []
    }
  }

  const billing = stateResult.data
  const subscription = subscriptionResult?.ok ? subscriptionResult.data : null

  // Read BEFORE the logged-out branch: a free-tier install has no account, so
  // `logged_in` is false and the generic "connect your account" notice would
  // otherwise win and tell the user to go to the portal.
  if (billing.free_tier_account) {
    return freeTierView(billing, b)
  }

  // Signing in is the only thing that writes a credential; a portal link never would, so the
  // page would stay logged out after the user logged in on the web (#87792).
  if (!billing.logged_in || subscription?.logged_in === false) {
    // A gateway/transport failure is not a clean signed-out account: saying "Connect your
    // Nous account" would hide an outage behind a sign-in prompt.
    if ((!billing.logged_in && billing.error) || (subscription?.logged_in === false && subscription.error)) {
      return {
        notice: {
          message: b.state.notice.error.message,
          title: b.state.notice.error.title,
          tone: 'warn'
        },
        status: 'logged_out',
        summary: emptySummary(b),
        tiers: [],
        usageRows: []
      }
    }

    return {
      notice: {
        action: { label: b.state.notice.loggedOut.action, onSelect: openFreeTierSignIn },
        message: b.state.notice.loggedOut.message,
        title: b.state.notice.loggedOut.title
      },
      status: 'logged_out',
      summary: emptySummary(b),
      tiers: [],
      usageRows: []
    }
  }

  // One "can change plans in-app" verdict, shared by the plan card (button vs portal
  // link) and the grid (whether upgrade tiles are actionable) so the invariant lives
  // in one place.
  const capable = plansCapable(subscription, subscriptionResult)
  // Computed once and threaded to both the card (caption + undo) and the grid
  // (Scheduled marker), so the two never disagree about what's pending.
  const pending = pendingTransition(subscription?.current)
  const tiers = derivePlanTiers(subscription, billing.portal_url, capable, pending, b)

  return {
    account: {
      email: nonEmpty(billing.account_email),
      orgName: nonEmpty(billing.org_name),
      role: nonEmpty(billing.role)
    },
    notice: noCardNotice(billing, b),
    paymentRow: paymentMethodRow(billing, b),
    plan: derivePlanCard(billing, subscription, subscriptionResult, tiers, capable, pending, b),
    refillRow: autoReloadRow(billing, b),
    status: 'normal',
    summary: [
      { id: 'balance', label: b.summary.balance, value: displayBalance(billing) },
      { id: 'plan', label: b.summary.plan, value: displayPlan(subscription, billing.usage, b) },
      {
        id: 'autoRefill',
        label: b.summary.autoRefill,
        tone: billing.auto_reload?.enabled ? 'primary' : billing.auto_reload ? 'muted' : undefined,
        value: billing.auto_reload
          ? billing.auto_reload.enabled
            ? b.state.autoRefill.enabledPill
            : b.state.autoRefill.offPill
          : EMPTY_BILLING_VALUE
      }
    ],
    tiers,
    topupRow: buyCreditsRow(billing, b),
    usagePlanName: windowPlanName(billing, subscription),
    usageRows: deriveUsageRows(billing, subscription, b)
  }
}

function windowPlanName(
  billing: BillingStateResponse,
  subscription: null | SubscriptionStateResponse
): string | undefined {
  const planUsage = subscription?.plan_usage ?? billing.plan_usage

  if (planUsage?.kind !== 'usage_window') {
    return undefined
  }

  return planUsage.plan ?? subscription?.current?.tier_name ?? undefined
}

export function buildManageSubscriptionUrl(
  subscription?: null | Pick<SubscriptionStateResponse, 'org_id' | 'portal_url'>,
  fallbackPortalUrl?: null | string,
  // Optional tier to pre-select on the portal, appended as `plan=<tierId>`
  // (validated server-side by the NAS reader, draft #748).
  tierId?: null | string
): string {
  // The hard-coded portal is the LAST-RESORT origin, not a bare early return:
  // org_id / plan must still be applied to it so a null portal_url never silently
  // strips the params that route the user to the right org + pre-selected tier.
  const portalUrls = [subscription?.portal_url, fallbackPortalUrl, FALLBACK_PORTAL_BILLING_URL].filter(
    (url): url is string => typeof url === 'string' && url.length > 0
  )

  for (const portalUrl of portalUrls) {
    try {
      const url = new URL('/manage-subscription', new URL(portalUrl).origin)

      if (subscription?.org_id) {
        url.searchParams.set('org_id', subscription.org_id)
      }

      if (tierId) {
        url.searchParams.set('plan', tierId)
      }

      return url.toString()
    } catch {
      // Try the next candidate; malformed portal URLs should not break settings.
    }
  }

  return FALLBACK_PORTAL_BILLING_URL
}

export function formatBillingDate(value?: null | string): string {
  if (!value) {
    return EMPTY_BILLING_VALUE
  }

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) {
    return EMPTY_BILLING_VALUE
  }

  return fmtDate.format(date)
}

function emptySummary(b: Translations['settings']['billing']): BillingSummaryItemView[] {
  return [
    { id: 'balance', label: b.summary.balance, value: EMPTY_BILLING_VALUE },
    { id: 'plan', label: b.summary.plan, value: EMPTY_BILLING_VALUE },
    { id: 'autoRefill', label: b.summary.autoRefill, value: EMPTY_BILLING_VALUE }
  ]
}

/**
 * The no-account state: nothing is owed, nothing is owned, and every money
 * control would be a lie. So the page collapses to one notice, a three-item
 * summary, and a single plan card whose only action is signing in — no payment,
 * credits, auto-refill or usage sections at all.
 */
function freeTierView(billing: BillingStateResponse, b: Translations['settings']['billing']): BillingView {
  return {
    notice: {
      action: { label: b.freeTier.signIn, onSelect: openFreeTierSignIn },
      message: b.freeTier.message,
      title: b.freeTier.title,
      tone: 'info'
    },
    plan: {
      caption: b.freeTier.caption,
      tierName: b.freeTier.name
    },
    planFootnote: b.freeTier.footnote,
    status: 'free_tier',
    summary: [
      { id: 'plan', label: b.summary.plan, value: b.freeTier.plan },
      { id: 'model', label: b.freeTier.model, value: billing.free_tier_model ?? FREE_TIER_MODEL },
      { id: 'connectors', label: b.freeTier.connectors, tone: 'primary', value: b.freeTier.included }
    ],
    tiers: [],
    usageRows: []
  }
}

function refusalNotice(refusal: BillingRefusal, b: Translations['settings']['billing']): BillingNoticeView {
  const resolved = resolveRefusal(refusal, b.errors)
  const portalUrl = resolved.action.type === 'portal' ? resolved.action.url : undefined

  return {
    action: portalUrl ? { label: b.state.notice.openPortal, url: portalUrl } : undefined,
    message: resolved.message,
    title: resolved.title,
    tone: 'warn'
  }
}

// A logged-in account with no card can't buy credits or manage auto-refill, and
// every one of those controls disables silently — so lead the page with a single
// warn banner that names the blocker and links straight to the fix.
function noCardNotice(
  billing: BillingStateResponse,
  b: Translations['settings']['billing']
): BillingNoticeView | undefined {
  if (hasPaymentMethod(billing)) {
    return undefined
  }

  return {
    action: { label: b.state.notice.noCard.action, url: billing.portal_url ?? FALLBACK_PORTAL_BILLING_URL },
    message: b.state.notice.noCard.message,
    title: b.state.notice.noCard.title,
    tone: 'warn'
  }
}

// The active tier from the UNFILTERED catalog — a grandfathered current tier is
// is_enabled:false, so it must still resolve here (by is_current or matching id).
function findCurrentTier(subscription: null | SubscriptionStateResponse): SubscriptionTierOption | undefined {
  const current = subscription?.current

  return subscription?.tiers?.find(tier => tier.is_current || tier.tier_id === current?.tier_id)
}

// Whether this account can change plans in-app: a personal (non-team) subscription
// the server says the user can change, whose payload actually loaded.
function plansCapable(
  subscription: null | SubscriptionStateResponse,
  subscriptionResult: BillingResult<SubscriptionStateResponse> | undefined
): boolean {
  if (!subscription || (subscriptionResult && !subscriptionResult.ok)) {
    return false
  }

  return subscription.context !== 'team' && Boolean(subscription.can_change_plan)
}

// Monthly credits are dollars; NAS sends a bare decimal string. Never render a
// bare number — always "$110 credits/mo" (mirrors the retired subscriptionTierChips).
function creditsPerMonthDisplay(
  monthlyCredits: null | string,
  b: Translations['settings']['billing']
): string | undefined {
  const credits = Number((monthlyCredits ?? '').replace(/,/g, ''))

  return Number.isFinite(credits) && credits > 0 ? b.creditsPerMonth(formatMoney(credits)) : undefined
}

/**
 * A monthly-credits delta from a plan-change preview. NAS sends a bare dollar
 * decimal ("-88"); credits are DOLLARS, so render it as signed dollars
 * ("−$88/mo"), never the raw number. Zero / absent → null so the caller hides
 * the line entirely.
 */
export function formatMonthlyCreditsDelta(
  delta?: null | string,
  b: Translations['settings']['billing'] = en.settings.billing
): null | string {
  const amount = parseAmount(delta)

  if (amount == null || amount === 0) {
    return null
  }

  return b.perMonth(`${amount < 0 ? '−' : '+'}${formatMoney(Math.abs(amount))}`)
}

/**
 * The current-plan card. It offers the in-app "View plans" / "Change plan" button
 * ONLY when the account is plans-capable AND the grid has an actual UPGRADE to offer
 * — a top-tier subscriber (only downgrades / current below them) would otherwise open
 * a grid with nothing to do. In every no-button case (teams, non-changers, refused
 * subscription, top tier, empty catalog) the card ALWAYS carries the portal
 * escape-hatch link so the user is never stranded on an info-only card.
 */
function derivePlanCard(
  billing: BillingStateResponse,
  subscription: null | SubscriptionStateResponse,
  subscriptionResult: BillingResult<SubscriptionStateResponse> | undefined,
  tiers: BillingPlanTierView[],
  capable: boolean,
  pending: PendingPlanTransition | undefined,
  b: Translations['settings']['billing']
): BillingPlanCardView {
  const current = subscription?.current
  const tierName = current?.tier_name ?? billing.usage?.plan_name ?? b.state.planCard.freeTier
  // Price resolves against the UNFILTERED catalog so a grandfathered current tier
  // still shows its price.
  const price = findCurrentTier(subscription)?.dollars_per_month_display
  const renewal = formatBillingDate(current?.cycle_ends_at ?? billing.usage?.renews_at)
  const unavailable = subscriptionResult ? !subscriptionResult.ok : false

  const caption = unavailable
    ? b.state.planCard.unavailableCaption
    : pending
      ? pending.kind === 'downgrade'
        ? b.state.planCard.downgradeCaption(pending.tierName, pending.when)
        : b.state.planCard.cancellationCaption(pending.when)
      : current
        ? b.state.planCard.renewsCaption(renewal)
        : b.state.planCard.noSubscriptionCaption

  // Actionable = a paid tier above (upgrade) or an in-app downgrade below the current
  // one. Ticket 11 counts downgrades (they act in-app, so they carry no `action`); a
  // top-tier subscriber with neither still gets the portal-link fallback below.
  const hasActionableTier = tiers.some(tier => tier.state === 'upgrade' || tier.state === 'downgrade')

  if (capable && hasActionableTier) {
    return { action: { label: current ? b.plan.changePlan : b.plan.viewPlans }, caption, pending, price, tierName }
  }

  return {
    caption,
    // No in-app action → always hand off to the portal so the user isn't stranded.
    link: {
      label: b.state.planCard.adjustPlanAction,
      url: buildManageSubscriptionUrl(subscription, subscription?.portal_url ?? billing.portal_url)
    },
    pending,
    price,
    tierName
  }
}

// The change scheduled at period end (undoable via subscription.resume). NAS may
// carry a pending downgrade (`pending_downgrade_*`, with a target tier name) and/or a
// scheduled cancellation (`cancel_at_period_end` + `cancellation_effective_*`).
// Precedence: a downgrade WINS if both are somehow set — it names a concrete target
// tier, the stronger, more specific signal, and is what the grid marks.
function pendingTransition(
  current: null | undefined | NonNullable<SubscriptionStateResponse['current']>
): PendingPlanTransition | undefined {
  if (current?.pending_downgrade_tier_name && current.pending_downgrade_at) {
    return {
      kind: 'downgrade',
      tierName: current.pending_downgrade_tier_name,
      when: current.pending_downgrade_display ?? formatBillingDate(current.pending_downgrade_at)
    }
  }

  if (current?.cancel_at_period_end && current.cancellation_effective_at) {
    return {
      kind: 'cancellation',
      when: current.cancellation_effective_display ?? formatBillingDate(current.cancellation_effective_at)
    }
  }

  return undefined
}

/**
 * The plans-grid catalog. Each card's state depends on its order relative to the
 * current tier: current = inert marker; higher = "Choose ↗" opening the portal with
 * the tier pre-selected; lower = an in-app "Downgrade" (chargeless, scheduled via the
 * gateway). The already-scheduled downgrade target renders as an inert "Scheduled"
 * marker; other lower tiers stay actionable (picking one reschedules). With no active
 * subscription the lowest-order ($0 / free) tier stands in as the current plan, so
 * there is no "subscribe to Free" upgrade and no downgrade state.
 *
 * Empty unless `capable`: only a plans-capable account gets actionable tiles, and the
 * plan card / deep-link gate on the same verdict — so the grid never mints an
 * upgrade action nobody may take. `fallbackPortalUrl` (billing.portal_url) backs the
 * Choose URLs when the subscription payload has no portal_url, so org_id + plan are
 * never dropped.
 */
function derivePlanTiers(
  subscription: null | SubscriptionStateResponse,
  fallbackPortalUrl: null | string,
  capable: boolean,
  pending: PendingPlanTransition | undefined,
  b: Translations['settings']['billing']
): BillingPlanTierView[] {
  if (!capable || !subscription) {
    return []
  }

  const allTiers = subscription.tiers ?? []
  const current = subscription.current
  const explicitCurrent = findCurrentTier(subscription)

  // The grid shows the enabled catalog plus the grandfathered current tier (so it
  // still renders as the inert "Current plan" card), sorted low→high.
  const gridTiers = allTiers
    .filter(tier => tier.is_enabled || tier.tier_id === explicitCurrent?.tier_id)
    .slice()
    .sort((a, b) => a.tier_order - b.tier_order)

  if (gridTiers.length === 0) {
    return []
  }

  // No active subscription → the lowest-order ($0 / free) tier stands in as the
  // current plan: inert, never a "subscribe to Free" upgrade, and (being lowest)
  // never leaving room for a downgrade.
  const currentTier = explicitCurrent ?? (current == null ? gridTiers[0] : undefined)
  const currentOrder = currentTier?.tier_order
  const manageBase = subscription.portal_url ?? fallbackPortalUrl
  // Only a downgrade has a target tier to mark; a cancellation has none.
  const pendingName = pending?.kind === 'downgrade' ? pending.tierName : null

  return gridTiers.map((tier): BillingPlanTierView => {
    const base: BillingPlanTierBase = {
      creditsDisplay: creditsPerMonthDisplay(tier.monthly_credits, b),
      name: tier.name,
      priceDisplay: tier.dollars_per_month_display,
      tierId: tier.tier_id
    }

    if (currentTier && tier.tier_id === currentTier.tier_id) {
      return { ...base, state: 'current' }
    }

    // A scheduled downgrade target is inert (matched by name — NAS sends no id for
    // the pending target). Name is a safe key: SubscriptionTypes.name is @unique in
    // NAS, so two tiers can't collide. Checked before the downgrade branch since the
    // target IS a lower tier.
    if (pendingName && tier.name === pendingName) {
      return { ...base, state: 'scheduled' }
    }

    // Downgrade = strictly below the current tier's order → an in-app chargeless
    // change (the PlanCard wires the confirm flow by tierId).
    if (currentOrder != null && tier.tier_order < currentOrder) {
      return { ...base, state: 'downgrade' }
    }

    return {
      ...base,
      action: {
        label: b.state.planCard.chooseAction,
        url: buildManageSubscriptionUrl(subscription, manageBase, tier.tier_id)
      },
      state: 'upgrade'
    }
  })
}

function paymentMethodRow(
  billing: BillingStateResponse,
  b: Translations['settings']['billing']
): BillingAccountRowView {
  const portalUrl = billing.portal_url ?? FALLBACK_PORTAL_BILLING_URL
  const paymentMethod = billing.payment_method

  if (!hasPaymentMethod(billing)) {
    // No method → a single "Add payment method" link, the way every other app does
    // it. The reason (buys/auto-refill are blocked) already leads the page as a
    // notice, so the row stays a bare call-to-action with no redundant status text.
    return {
      action: { label: b.state.paymentMethod.addAction, url: portalUrl },
      description: '',
      id: 'payment_method',
      title: b.state.paymentMethod.title
    }
  }

  let value: string

  if (paymentMethod?.kind === 'card') {
    const cardLabel = `${capitalize(paymentMethod.brand)} •••• ${paymentMethod.last4}`
    const wallet = paymentMethod.wallet ? walletLabel(paymentMethod.wallet, b) : undefined
    value = `${cardLabel}${wallet ? ` · ${wallet}` : ''}${provenanceSuffix(paymentMethod.resolved_via, b)}`
  } else if (paymentMethod?.kind === 'link') {
    value = `${paymentMethod.email ? b.state.paymentMethod.linkWithEmail(paymentMethod.email) : b.state.paymentMethod.link}${provenanceSuffix(paymentMethod.resolved_via, b)}`
  } else if (paymentMethod) {
    // A kind this client does not know yet (`unknown` today, a wallet tomorrow) is still a
    // method on file: show the neutral label and never dereference the legacy card view.
    value = `${b.state.paymentMethod.unknown}${provenanceSuffix(paymentMethod.resolved_via, b)}`
  } else {
    // Older gateways only send the legacy card view; `hasPaymentMethod` proved it exists.
    const card = billing.card!

    value = `${capitalize(card.brand)} •••• ${card.last4}${provenanceSuffix(card.resolved_via, b)}`
  }

  return {
    action: { label: b.state.paymentMethod.updateAction, url: portalUrl },
    description: b.state.paymentMethod.description,
    id: 'payment_method',
    title: b.state.paymentMethod.title,
    value
  }
}

function buyCreditsRow(billing: BillingStateResponse, b: Translations['settings']['billing']): BillingAccountRowView {
  if (!hasPaymentMethod(billing)) {
    // The no-card blocker is already spelled out by the page-level warn banner
    // (noCardNotice); repeating it here — emoji and all — just clutters the row,
    // so keep the plain "what buying does" line and let the controls sit disabled.
    return {
      action: { disabled: true, label: b.buyCredits.buyButton },
      chips: billing.charge_presets.map(amount => ({ disabled: true, label: formatMoney(amount) })),
      description: b.state.buyCredits.description,
      id: 'buy_credits',
      title: b.buyCredits.title
    }
  }

  const disabledReason = buyCreditsDisabledReason(billing, b)

  if (disabledReason) {
    return {
      description: disabledReason,
      id: 'buy_credits',
      title: b.buyCredits.title
    }
  }

  return {
    action: { disabled: true, label: b.buyCredits.buyButton },
    chips: billing.charge_presets.map(amount => ({ disabled: true, label: formatMoney(amount) })),
    description: b.state.buyCredits.description,
    id: 'buy_credits',
    title: b.buyCredits.title
  }
}

// The generic first sentence shared by the off / absent / divergent states,
// where the concrete amounts aren't the headline. The configured state overrides
// this with the disambiguating "Charges $X … below $Y." sentence (spec §8).
// Read inside the view-building path (not at module init) so the description
// follows the active locale after a runtime locale switch.

function autoReloadRow(billing: BillingStateResponse, b: Translations['settings']['billing']): BillingAccountRowView {
  const autoReload = billing.auto_reload
  const autoRefillGeneric = b.state.autoRefill.genericDescription

  if (!autoReload) {
    return {
      action: { disabled: true, label: b.autoReload.manage },
      caption: b.state.autoRefill.manageCaption,
      description: autoRefillGeneric,
      id: 'auto_reload',
      pill: { label: EMPTY_BILLING_VALUE, tone: 'muted' },
      title: b.state.autoRefill.title
    }
  }

  if (!autoReload.enabled) {
    return {
      caption: b.state.autoRefill.turnOnCaption,
      description: autoRefillGeneric,
      id: 'auto_reload',
      pill: { label: b.state.autoRefill.offPill, tone: 'muted' },
      title: b.state.autoRefill.title
    }
  }

  // A null card (gateway emits it for a missing/unknown-kind card) falls through to
  // the default enabled path below — the same treatment as a canonical card.
  if (autoReload.card?.kind === 'distinct') {
    const { brand, last4 } = autoReload.card
    const cardLabel = brand && last4 ? `${capitalize(brand)} ••${last4}` : b.state.autoRefill.distinctCardFallback
    const portalUrl = billing.portal_url ?? FALLBACK_PORTAL_BILLING_URL

    return {
      action: { label: b.state.autoRefill.reconcileAction, url: portalUrl },
      caption: b.state.autoRefill.distinctCardCaption(cardLabel),
      description: autoRefillGeneric,
      id: 'auto_reload',
      pill: { label: b.state.autoRefill.enabledPill, tone: 'primary' },
      title: b.state.autoRefill.title
    }
  }

  const reloadTo = autoReload.reload_to_display || formatMoney(autoReload.reload_to_usd)
  const threshold = autoReload.threshold_display || formatMoney(autoReload.threshold_usd)
  // A member without Remote Spending permission would eat a 403 opening Manage;
  // hand them the portal instead of an in-app editor that cannot save.
  const manageInApp = billing.can_charge

  return {
    action: manageInApp
      ? { label: b.autoReload.manage }
      : { label: b.autoReload.manage, url: billing.portal_url ?? FALLBACK_PORTAL_BILLING_URL },
    // Numbers live in the first sentence (spec §8); the swap region below carries
    // the editable fields, so no redundant caption here.
    description: b.state.autoRefill.chargesDescription(reloadTo, threshold),
    id: 'auto_reload',
    // The only row that edits in place — AutoReloadRow keys its swap layout off this
    // flag rather than sniffing the action label.
    manageInApp: manageInApp ? true : undefined,
    pill: { label: b.state.autoRefill.enabledPill, tone: 'primary' },
    title: b.state.autoRefill.title
  }
}

// health: allow CC -- usage-window plans: allowance rows beside the dollar rows; this row builder was over target on main
function deriveUsageRows(
  billing: BillingStateResponse,
  subscription: null | SubscriptionStateResponse,
  b: Translations['settings']['billing']
): BillingUsageRowView[] {
  const rows: BillingUsageRowView[] = []
  const current = subscription?.current
  const usage = subscription?.usage ?? billing.usage
  const planUsage = subscription?.plan_usage ?? billing.plan_usage

  // A usage-window plan shows each allowance as percent used. Those gauges replace
  // the subscription-credits row; the top-up balance still follows below.
  if (planUsage?.kind === 'usage_window') {
    rows.push(...deriveWindowRows(planUsage, b))
  } else {
    const remaining = parseAmount(current?.credits_remaining)
    const monthly = parseAmount(current?.monthly_credits)

    // Remaining can go slightly negative (usage settles after credits hit zero).
    // A raw "-$0.79 left" reads as broken — clamp to $0 and name the overage.
    const subscriptionValue =
      remaining != null && monthly != null
        ? remaining < 0
          ? b.state.usage.subscriptionCredits.valueOver(
              formatMoney(0),
              formatMoney(monthly),
              formatMoney(Math.abs(remaining))
            )
          : b.state.usage.subscriptionCredits.valueOf(formatMoney(remaining), formatMoney(monthly))
        : (usage?.subscription_remaining_display ?? usage?.plan_bar?.remaining_display ?? EMPTY_BILLING_VALUE)

    const remainingFraction = remaining != null && monthly != null && monthly > 0 ? remaining / monthly : null

    rows.push({
      bar:
        remainingFraction != null
          ? {
              label: b.state.usage.subscriptionCredits.barLabel,
              state: remainingFraction <= 0.1 ? 'danger' : 'ok',
              tone: 'subscription',
              track: remaining != null && remaining <= 0 ? 'danger' : undefined,
              value: clamp01(remainingFraction)
            }
          : undefined,
      caption: b.state.usage.subscriptionCredits.captionResets(
        formatBillingDate(current?.cycle_ends_at ?? usage?.renews_at)
      ),
      id: 'subscription_credits',
      title: b.state.usage.subscriptionCredits.title,
      value: subscriptionValue
    })
  }

  const topupValue = topupCreditsValue(billing, usage)

  // No bar: top-ups have no denominator (the wire carries only the current
  // balance, and the pool is open-ended), so a fill fraction would be fiction.
  rows.push({
    caption: b.state.usage.topupCredits.caption,
    id: 'topup_credits',
    title: b.state.usage.topupCredits.title,
    value: topupValue
  })

  const cap = billing.monthly_cap

  if (cap && cap.limit_usd != null) {
    const limit = parseAmount(cap.limit_usd)
    const spent = parseAmount(cap.spent_this_month_usd) ?? 0
    const usedFraction = limit != null && limit > 0 ? spent / limit : null

    const value = b.state.usage.monthlyCap.valueUsed(
      cap.spent_display || formatMoney(spent),
      cap.limit_display || formatMoney(limit)
    )

    rows.push({
      bar:
        usedFraction != null
          ? {
              label: b.state.usage.monthlyCap.barLabel,
              state: usedFraction >= 0.9 ? 'danger' : 'ok',
              tone: 'cap',
              track: usedFraction >= 1 ? 'danger' : undefined,
              value: clamp01(usedFraction)
            }
          : undefined,
      caption: cap.is_default_ceiling
        ? b.state.usage.monthlyCap.captionDefault
        : b.state.usage.monthlyCap.captionSpending,
      id: 'monthly_cap',
      title: b.state.usage.monthlyCap.title,
      value
    })
  }

  return rows
}

/**
 * Window gauges → usage rows: one per server allowance, in the server's order (today, week, month,
 * top-tier today; a new allowance just appears). Known ids keep their translated titles; any other id
 * shows the server's title. Mirrors the CLI/TUI `/usage` block and the portal: `NN% used` +
 * `resets in …`, the bar fills as the allowance is used, coloured by the gateway's `style`
 * (green → yellow → red). A used-up top-tier allowance says credits cover the rest only when the
 * server says they pay (`credits_pay`: Keep going on credits is on AND a top-up balance is left; with
 * the setting on and $0 the next request is refused too); otherwise the other included models still work.
 */
function deriveWindowRows(
  planUsage: PlanUsage,
  b: Translations['settings']['billing']
): BillingUsageRowView[] {
  const copy = b.state.usage.window
  const words = { day: copy.today, month: copy.month, top_tier: copy.topTier, week: copy.week }

  return (planUsage.gauges ?? []).map(gauge => {
    const title = gaugeTitle(gauge, words)
    const left = clamp01(gauge.left_fraction)
    const used = 1 - left

    // Under a minute away (or already past, from a stale poll): still a reset, never "Included usage".
    const resets =
      formatResetsIn(gauge.resets_at_ms) ??
      (typeof gauge.resets_at_ms === 'number' && gauge.resets_at_ms > 0 ? '1m' : null)

    const paused = Boolean(planUsage.paused_reason)
    const exhausted = left <= 0

    return {
      bar: {
        label: copy.barLabel(title),
        state: gauge.style === 'red' ? 'danger' : gauge.style === 'yellow' ? 'warn' : 'ok',
        tone: 'window',
        track: exhausted ? 'danger' : undefined,
        value: used
      },
      caption: paused
        ? planUsage.paused_reason === PAYMENT_PAUSE_REASON
          ? copy.captionPaused
          : copy.captionPausedOther
        : gaugeScope(gauge) === 'top_tier' && exhausted
          ? planUsage.credits_pay === true
            ? copy.captionTopTierUsedUp
            : copy.captionTopTierUsedUpKeepGoingOff
          : resets
            ? copy.captionResetsIn(resets)
            : copy.captionIncluded,
      id: `window_${gauge.label}`,
      title,
      value: copy.valueUsed(formatPercentUsed(used))
    }
  })
}

function displayBalance(billing: BillingStateResponse): string {
  return nonEmpty(billing.balance_display) ?? formatMoney(billing.balance_usd)
}

function displayPlan(
  subscription: null | SubscriptionStateResponse,
  usage: UsageModelData | undefined,
  b: Translations['settings']['billing']
): string {
  const current = subscription?.current
  const tier = current?.tier_name ?? usage?.plan_name

  if (!tier) {
    return EMPTY_BILLING_VALUE
  }

  const price = findCurrentTier(subscription)?.dollars_per_month_display

  return price ? `${tier} · ${b.perMonth(price)}` : tier
}

function topupCreditsValue(billing: BillingStateResponse, usage?: UsageModelData): string {
  return (
    usage?.topup_remaining_display ??
    usage?.topup_bar?.remaining_display ??
    nonEmpty(billing.balance_display) ??
    formatMoney(billing.balance_usd)
  )
}

function buyCreditsDisabledReason(
  billing: BillingStateResponse,
  b: Translations['settings']['billing']
): null | string {
  // FINANCE_ADMIN can change plans/charge without being an org admin; the server's
  // capability flag is authoritative, with the legacy admin flag as fallback.
  if (!(billing.can_change_plan ?? billing.is_admin)) {
    return resolveRefusal({ kind: 'role_required', message: '' }, b.errors).message
  }

  if (!billing.cli_billing_enabled) {
    return resolveRefusal(
      { kind: 'cli_billing_disabled', message: '', portalUrl: billing.portal_url ?? undefined },
      b.errors
    ).message
  }

  if (!billing.can_charge) {
    return resolveRefusal(
      { kind: 'remote_spending_disabled', message: '', portalUrl: billing.portal_url ?? undefined },
      b.errors
    ).message
  }

  return null
}

function provenanceSuffix(resolvedVia: null | string | undefined, b: Translations['settings']['billing']): string {
  if (!resolvedVia) {
    return ''
  }

  const labels: Record<string, string> = {
    autoRefill: b.state.paymentMethod.provenance.autoRefill,
    customerDefault: b.state.paymentMethod.provenance.customerDefault,
    subPin: b.state.paymentMethod.provenance.subPin
  }

  return b.state.paymentMethod.provenance.suffix(labels[resolvedVia] ?? resolvedVia)
}

function walletLabel(wallet: string, b: Translations['settings']['billing']): string {
  const labels: Record<string, string> = {
    apple_pay: b.state.paymentMethod.wallets.applePay,
    google_pay: b.state.paymentMethod.wallets.googlePay
  }

  return labels[wallet] ?? capitalize(wallet.replace(/_/g, ' '))
}

function capitalize(value: string): string {
  return value ? `${value.charAt(0).toUpperCase()}${value.slice(1)}` : value
}

function nonEmpty(value?: null | string): string | undefined {
  return typeof value === 'string' && value.trim().length > 0 ? value : undefined
}

function parseAmount(value?: null | number | string): null | number {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null
  }

  if (typeof value !== 'string') {
    return null
  }

  const parsed = Number(value.replace(/[$,\s]/g, ''))

  return Number.isFinite(parsed) ? parsed : null
}

function formatMoney(value?: null | number | string): string {
  const amount = parseAmount(value)

  if (amount == null) {
    return EMPTY_BILLING_VALUE
  }

  // Pin en-US so the symbol is always "$" — the server's *_display strings
  // ("$996.47") sit next to these, and other locales render USD as "US$".
  return new Intl.NumberFormat('en-US', {
    currency: 'USD',
    maximumFractionDigits: amount % 1 === 0 ? 0 : 2,
    minimumFractionDigits: amount % 1 === 0 ? 0 : 2,
    style: 'currency'
  }).format(amount)
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) {
    return 0
  }

  return Math.max(0, Math.min(1, value))
}
