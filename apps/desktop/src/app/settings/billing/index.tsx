import { useStore } from '@nanostores/react'
import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Progress } from '@/components/ui/progress'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { disconnectOAuthProvider } from '@/hermes'
import { useI18n } from '@/i18n'
import { BarChart3, CreditCard, ExternalLink, Package, Wrench } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { refreshFreeTierStatus } from '@/store/free-tier'
import { notify, notifyError } from '@/store/notifications'
import { refreshOnboardingProviders } from '@/store/onboarding'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'

import { useRouteEnumParam } from '../../hooks/use-route-enum-param'
import {
  ListRow,
  ListRowSkeleton,
  SectionHeading,
  SectionHeadingSkeleton,
  SettingsContent,
  SettingsSection
} from '../primitives'
import { SettingsProfileScope, useSettingsRequestScope } from '../profile-scope'
import { SettingsCard, SettingsGroup, SettingsOverview, SettingsPageDescription } from '../settings-card'
import { useSettingsPagesCopy } from '../settings-pages-copy'

import { RowValue } from './account-row-value'
import { BillingApiProvider, BillingSettingsScopeProvider, useBillingScopeKey } from './api'
import { AutoReloadRow } from './auto-reload-row'
import { clampAmount, formatMoney } from './billing-amounts'
import { CurrentPlanCard, CurrentPlanRow } from './current-plan-card'
import { type BillingDevFixtureName, billingDevFixtures } from './dev-fixtures'
import { StepUpInlineAction } from './inline-feedback'
import { KeepGoingOnCreditsRow } from './keep-going-on-credits-row'
import { externalActionLabel, openExternal } from './open-external'
import { BillingPlansView } from './plans-view'
import { createSimulatedBillingApi } from './simulated-api'
import type { BillingStateResponse } from './types'
import {
  type BillingAccountRowView,
  type BillingNoticeView,
  type BillingUsageRowView,
  type BillingView,
  deriveBillingView,
  hasPaymentMethod,
  useBillingState,
  useSubscriptionState
} from './use-billing-state'
import { useChargeFlow } from './use-charge-poller'
import { useStepUpFlow } from './use-step-up'

// `bview` mirrors the settings pview/kview sub-view pattern (deep-linkable, replace
// navigation). `overview` is the default landing; `plans` is the in-app catalog.
export const BILLING_VIEWS = ['overview', 'plans'] as const
export type BillingSubView = (typeof BILLING_VIEWS)[number]

// Tag navigations that step into Plans from Overview so Portal can distinguish
// Overview → View plans (show the back arrow) from direct menu/deep-link entry.
const BILLING_PLANS_ORIGIN_STATE = { billingPlansOrigin: 'overview' } as const

function isOpenedFromOverview(state: unknown): boolean {
  return (
    typeof state === 'object' &&
    state !== null &&
    'billingPlansOrigin' in state &&
    (state as { billingPlansOrigin?: unknown }).billingPlansOrigin === 'overview'
  )
}

const FEATURE_BILLING_INVOICES = false

const BILLING_DEV_FIXTURE_NAMES = import.meta.env.DEV
  ? (Object.keys(billingDevFixtures) as BillingDevFixtureName[])
  : []

type BillingFixtureSelection = 'live' | BillingDevFixtureName

function SummaryCard({ label, value, tone }: { label: string; tone?: 'muted' | 'primary'; value: string }) {
  return (
    <div className="min-w-0">
      <div className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{label}</div>
      <div
        className={cn(
          'mt-1 min-w-0 truncate text-lg font-semibold tabular-nums',
          tone === 'primary' ? 'text-(--ui-green)' : tone === 'muted' ? 'text-(--ui-text-tertiary)' : 'text-foreground'
        )}
      >
        {value}
      </div>
    </div>
  )
}

/** `inStack`: the redesign's page stack owns the spacing below the notice. */
function NoticeCard({ inStack = false, notice }: { inStack?: boolean; notice: BillingNoticeView }) {
  const warn = notice.tone === 'warn'

  return (
    <div
      className={cn('rounded-xl p-4', !inStack && 'mb-6', warn ? 'bg-(--ui-yellow)/10' : 'bg-(--ui-bg-quaternary)')}
      data-slot="billing-notice"
    >
      <div
        className={cn(
          'text-[length:var(--conversation-text-font-size)] font-medium',
          warn ? 'text-(--ui-yellow)' : 'text-foreground'
        )}
      >
        {notice.title}
      </div>
      <div className="mt-1 text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
        {notice.message}
      </div>
      {notice.action &&
        (notice.action.onSelect ? (
          // In-app action (free-tier sign-in): a plain button, no external-link
          // glyph — nothing leaves the app.
          <Button className="mt-3" onClick={notice.action.onSelect} size="sm" type="button" variant="outline">
            {notice.action.label}
          </Button>
        ) : (
          <Button
            className="mt-3"
            onClick={() => openExternal(notice.action?.url)}
            size="sm"
            type="button"
            variant="outline"
          >
            {externalActionLabel(notice.action.label)}
            <ExternalLink className="size-3.5" />
          </Button>
        ))}
    </div>
  )
}

// The payment method as it rides in the "Payment & credits" heading: the current
// card (muted) plus a single underline text action (Update / Add payment method).
function PaymentMethodAside({ row }: { row: BillingAccountRowView }) {
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      {row.value && (
        <span className="min-w-0 truncate text-[length:var(--conversation-caption-font-size)] font-normal text-(--ui-text-tertiary)">
          {row.value}
        </span>
      )}
      {row.action && (
        <Button
          disabled={row.action.disabled}
          onClick={row.action.url ? () => openExternal(row.action?.url) : undefined}
          size="sm"
          type="button"
          variant="textStrong"
        >
          {row.action.label}
        </Button>
      )}
    </div>
  )
}

// The signed-in identity at the top of Plan & credits. Sign out runs the same
// provider sign-out the Providers page uses, so the server token caches drop
// immediately and the page can fall cleanly to its signed-out view.
function AccountIdentityRow({
  account,
  busy,
  onSignOut
}: {
  account: NonNullable<BillingView['account']>
  busy: boolean
  onSignOut: () => void
}) {
  const { t } = useI18n()
  const b = t.settings.billing
  const identityParts = [account.email, account.orgName].filter((part): part is string => Boolean(part))
  const identity = [...new Set(identityParts)].join(' · ') || b.account.signedIn

  return (
    <ListRow
      action={
        <Button disabled={busy} onClick={onSignOut} size="xs" type="button" variant="outline">
          {b.account.signOut}
        </Button>
      }
      description={identity}
      title={b.account.title}
    />
  )
}

function AccountRow({ billing, row }: { billing?: BillingStateResponse; row: BillingAccountRowView }) {
  if (row.id === 'buy_credits' && row.action && row.chips && billing?.can_charge && billing.cli_billing_enabled) {
    return <BuyCreditsRow billing={billing} row={row} />
  }

  if (row.id === 'auto_reload' && billing?.auto_reload) {
    return <AutoReloadRow autoReload={billing.auto_reload} bounds={billing} row={row} />
  }

  return (
    <ListRow
      action={<RowValue row={row} />}
      below={
        row.caption ? (
          <div className="mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {row.caption}
          </div>
        ) : undefined
      }
      description={row.description}
      key={row.id}
      title={row.title}
    />
  )
}

function BuyCreditsRow({ billing, row }: { billing: BillingStateResponse; row: BillingAccountRowView }) {
  const { t } = useI18n()
  const b = t.settings.billing

  const presets = useMemo(
    () =>
      billing.charge_presets.map((amount, index) => ({
        amount,
        label: billing.charge_presets_display[index] || formatMoney(amount)
      })),
    [billing.charge_presets, billing.charge_presets_display]
  )

  const initialAmount = presets[0]?.amount ?? billing.min_usd ?? ''
  const [amount, setAmount] = useState(initialAmount)
  const flow = useChargeFlow()
  const busy = flow.phase === 'charging' || flow.phase === 'polling'
  const controlsDisabled = busy || !hasPaymentMethod(billing)
  const clampedAmount = clampAmount(amount, billing)
  const canBuy = !controlsDisabled && clampedAmount !== ''

  const startBuy = () => {
    if (!canBuy) {
      return
    }

    setAmount(clampedAmount)
    void flow.start(clampedAmount)
  }

  return (
    <ListRow
      action={
        <>
          <SegmentedControl
            disabled={controlsDisabled}
            onChange={value => setAmount(value)}
            options={presets.map(preset => ({ id: preset.amount, label: preset.label }))}
            value={amount}
          />
          <Input
            aria-label={b.buyCredits.customAmount}
            className="[appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
            containerClassName="w-24"
            disabled={controlsDisabled}
            inputMode="decimal"
            max={billing.max_usd ?? undefined}
            min={billing.min_usd ?? undefined}
            onBlur={() => setAmount(clampedAmount)}
            onChange={event => {
              flow.reset()
              setAmount(event.target.value)
            }}
            placeholder={billing.min_usd ?? ''}
            prefix="$"
            step="0.01"
            type="number"
            value={amount}
          />
          <Button disabled={!canBuy} onClick={startBuy} size="xs" type="button" variant="secondary">
            {b.buyCredits.buyButton}
          </Button>
        </>
      }
      below={
        <BuyCreditsOutcome
          amount={clampedAmount}
          busy={busy}
          onPortal={openExternal}
          onRetry={() => {
            if (!clampedAmount) {
              return
            }

            void flow.start(clampedAmount)
          }}
          outcome={flow.outcome}
        />
      }
      description={row.description}
      key={row.id}
      title={row.title}
    />
  )
}

function BuyCreditsOutcome({
  amount,
  busy,
  onPortal,
  onRetry,
  outcome
}: {
  amount: string
  busy: boolean
  onPortal: (url?: string) => void
  onRetry: () => void
  outcome: ReturnType<typeof useChargeFlow>['outcome']
}) {
  const { t } = useI18n()
  const b = t.settings.billing
  const stepUp = useStepUpFlow()

  if (busy) {
    return (
      <div className="mt-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {b.buyCredits.processing}
      </div>
    )
  }

  if (!outcome) {
    return null
  }

  if (outcome.kind === 'success') {
    return (
      <div className="mt-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {b.buyCredits.added(formatMoney(outcome.amountUsd ?? amount))}
      </div>
    )
  }

  if (outcome.kind === 'ambiguous') {
    return (
      <div className="mt-2 flex min-w-0 flex-wrap items-center gap-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        <span>
          {outcome.title}: {outcome.message}
        </span>
        {outcome.portalUrl && (
          <Button onClick={() => onPortal(outcome.portalUrl)} size="sm" type="button" variant="outline">
            {b.buyCredits.openPortal}
            <ExternalLink className="size-3.5" />
          </Button>
        )}
      </div>
    )
  }

  const portalUrl = outcome.action?.type === 'portal' ? outcome.action.url : undefined

  return (
    <div className="mt-2 flex min-w-0 flex-wrap items-center gap-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
      <span>
        {outcome.title}: {outcome.message}
      </span>
      {outcome.action?.type === 'retry' && (
        <Button onClick={onRetry} size="sm" type="button" variant="outline">
          {b.buyCredits.retry}
        </Button>
      )}
      {outcome.action?.type === 'step_up' && <StepUpInlineAction flow={stepUp} />}
      {portalUrl && (
        <Button onClick={() => onPortal(portalUrl)} size="sm" type="button" variant="outline">
          {b.buyCredits.openPortal}
          <ExternalLink className="size-3.5" />
        </Button>
      )}
    </div>
  )
}

function UsageBar({ bar, fallbackLabel }: { bar?: BillingUsageRowView['bar']; fallbackLabel: string }) {
  const { t } = useI18n()

  const resolvedBar = bar ?? {
    label: t.settings.billing.usageLabel(fallbackLabel),
    state: 'neutral',
    tone: 'topup',
    value: 0
  }

  // Plain shared primitive — no bespoke track chrome. Only the fill tone carries
  // billing meaning: destructive when over-limit, green for healthy remaining
  // credits, muted otherwise. Color rides the sanctioned `fillClassName` override.
  // Window gauges add the picker's middle rung: yellow once more than half is used.
  const isOk =
    resolvedBar.state === 'ok' &&
    (resolvedBar.tone === 'subscription' || resolvedBar.tone === 'topup' || resolvedBar.tone === 'window')

  const fillClassName =
    resolvedBar.state === 'danger'
      ? undefined
      : resolvedBar.state === 'warn'
        ? 'bg-(--ui-yellow)'
        : isOk
          ? 'bg-(--ui-green)'
          : 'bg-muted-foreground/45'

  return (
    <Progress
      aria-label={resolvedBar.label}
      destructive={resolvedBar.state === 'danger'}
      fillClassName={fillClassName}
      fillStyle={{ minWidth: resolvedBar.value > 0 ? 4 : undefined }}
      size="lg"
      value={resolvedBar.value}
    />
  )
}

function UsageRow({ row }: { row: BillingUsageRowView }) {
  return (
    <div className="@container">
      <div className="grid min-w-0 gap-2 py-3 @2xl:grid-cols-[minmax(0,180px)_minmax(0,1fr)_220px] @2xl:items-center @2xl:gap-4">
        <div className="min-w-0">
          <div className="text-[length:var(--conversation-text-font-size)] font-normal text-foreground">
            {row.title}
          </div>
          <div className="mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {row.caption}
          </div>
        </div>
        <div className="min-w-0">
          <UsageBar bar={row.bar} fallbackLabel={row.title} />
        </div>
        <div
          className={cn(
            'min-w-0 whitespace-nowrap text-[length:var(--conversation-text-font-size)] font-normal tabular-nums @2xl:w-[220px] @2xl:flex-none @2xl:text-right',
            row.bar?.state === 'danger'
              ? 'text-destructive'
              : row.bar?.state === 'warn'
                ? 'text-(--ui-yellow)'
                : 'text-foreground'
          )}
        >
          {row.value}
        </div>
      </div>
    </div>
  )
}

// DEV-only preview switcher: swaps the whole page onto a canned fixture so every
// billing state can be reviewed without a matching live account. Marked with a
// wrench + "preview" so it never reads as a shipping control (it's compiled out of
// production builds entirely).
function BillingFixtureSelect({
  onValueChange,
  value
}: {
  onValueChange: (value: BillingFixtureSelection) => void
  value: BillingFixtureSelection
}) {
  const { t } = useI18n()
  const b = t.settings.billing

  return (
    <div className="flex items-center gap-1.5 text-(--ui-text-tertiary)">
      <Wrench className="size-3.5 shrink-0" />
      <span className="text-xs font-normal">{b.preview}</span>
      <Select onValueChange={value => onValueChange(value as BillingFixtureSelection)} value={value}>
        <SelectTrigger
          aria-label="Billing preview fixture (dev only)"
          className="h-7 w-36 border-dashed border-(--ui-stroke-secondary) bg-transparent px-2 text-xs font-normal text-(--ui-text-tertiary) shadow-none hover:bg-(--ui-bg-tertiary) focus-visible:ring-0 focus-visible:ring-offset-0 data-[state=open]:bg-(--ui-bg-tertiary)"
          size="sm"
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end">
          <SelectItem value="live">live</SelectItem>
          {BILLING_DEV_FIXTURE_NAMES.map(name => (
            <SelectItem key={name} value={name}>
              {name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function BillingHeader({
  fixtureName,
  onFixtureChange
}: {
  fixtureName?: BillingFixtureSelection
  onFixtureChange?: (value: BillingFixtureSelection) => void
}) {
  const { t } = useI18n()

  return (
    <SectionHeading
      aside={
        import.meta.env.DEV && fixtureName && onFixtureChange ? (
          <BillingFixtureSelect onValueChange={onFixtureChange} value={fixtureName} />
        ) : undefined
      }
      icon={BarChart3}
      page
      title={t.settings.nav.billing}
    />
  )
}

// Loading shape for the billing overview: three summary cards over the Plan /
// Payment & credits / Usage sections. Rendered under the real header.
function BillingSkeleton() {
  return (
    <>
      <div className="@container mb-6">
        <div className="grid gap-3 @2xl:grid-cols-3">
          {[0, 1, 2].map(i => (
            <div className="min-w-0 space-y-2" key={i}>
              <Skeleton className="h-3 w-24" />
              <Skeleton className="h-6 w-20" />
            </div>
          ))}
        </div>
      </div>
      {[0, 1, 2].map(section => (
        <section className="mb-6" key={section}>
          <SectionHeadingSkeleton />
          <div className="grid gap-1">
            <ListRowSkeleton />
            <ListRowSkeleton />
          </div>
        </section>
      ))}
    </>
  )
}

function BillingSettingsContent({
  fixtureName,
  onFixtureChange
}: {
  fixtureName?: BillingFixtureSelection
  onFixtureChange?: (value: BillingFixtureSelection) => void
}) {
  const { t } = useI18n()
  const b = t.settings.billing
  const redesign = usePortalShell()
  const pages = useSettingsPagesCopy()
  const { hash, pathname, search, state } = useLocation()
  const navigate = useNavigate()
  const [subView, setSubView] = useRouteEnumParam<BillingSubView>('bview', BILLING_VIEWS, 'overview')
  const queryClient = useQueryClient()
  const { requestGateway } = useGatewayRequest()
  const requestProfile = useStore($settingsRequestProfile)
  const requestScope = useSettingsRequestScope(requestProfile)
  const [signingOut, setSigningOut] = useState(false)

  const signOut = async () => {
    const copy = b.account
    const ok = await confirm({
      confirmLabel: copy.signOut,
      description: copy.signOutConfirm,
      destructive: true,
      title: `${copy.signOut}?`
    })

    if (!ok) {
      return
    }

    setSigningOut(true)

    try {
      const result = await disconnectOAuthProvider('nous', requestScope, { mode: 'sign_out' })

      if (!result?.ok) {
        notifyError(new Error(result?.revoke_error || copy.signOutFailed), copy.signOutFailed)

        return
      }

      notify({ durationMs: 3_000, kind: 'success', message: copy.signedOutMessage, title: copy.signOut })
      void queryClient.invalidateQueries({ queryKey: ['billing'] })
      void queryClient.invalidateQueries({ queryKey: ['model-options'] })
      void queryClient.invalidateQueries({ queryKey: ['providers'] })
      void refreshFreeTierStatus(requestGateway)
      void refreshOnboardingProviders()
    } catch (error) {
      notifyError(error, copy.signOutFailed)
    } finally {
      setSigningOut(false)
    }
  }

  const openPlansFromOverview = () => {
    const params = new URLSearchParams(search)
    params.set('bview', 'plans')
    void navigate({ hash, pathname, search: `?${params}` }, { replace: true, state: BILLING_PLANS_ORIGIN_STATE })
  }

  const returnToOverview = () => setSubView('overview')

  // Fixture mode flows through the SAME query path — the simulated api (supplied by
  // BillingApiProvider in the DEV wrapper) backs these fetches — so there is no
  // fixture short-circuit here.
  const billingState = useBillingState()
  const subscriptionState = useSubscriptionState()
  const scopeKey = useBillingScopeKey()

  // First load keeps the page's shape via a skeleton instead of flashing "—"
  // summary cards (background refetches leave `isPending` false, so no flicker).
  if (billingState.isPending) {
    return (
      <SettingsContent>
        <BillingHeader fixtureName={fixtureName} onFixtureChange={onFixtureChange} />
        <SettingsProfileScope className="mb-5" />
        <BillingSkeleton />
      </SettingsContent>
    )
  }

  const billingResult = billingState.data
  const subscriptionResult = subscriptionState.data
  const view = deriveBillingView(billingResult, subscriptionResult, b)
  const billing = billingResult?.ok ? billingResult.data : undefined

  const { paymentRow, refillRow, topupRow } = view

  // The payment method rides in the section header (right-aligned) — the
  // "Payment & credits" title already names it, so a full labelled row would just
  // repeat "Payment method". The stacked rows are the remaining money controls.
  const accountRows = [topupRow, refillRow].filter((row): row is BillingAccountRowView => row !== undefined)

  // Gate the plans sub-view on the SAME capability that renders the in-app button
  // (`plan.action`): a team / non-changer deep-linking `bview=plans` must never
  // reach a grid of live Choose buttons — it falls back to the overview.
  const showPlans = subView === 'plans' && view.status === 'normal' && Boolean(view.plan?.action)

  if (showPlans) {
    const showBack = !redesign || isOpenedFromOverview(state)

    return (
      <SettingsContent>
        <BillingHeader fixtureName={fixtureName} onFixtureChange={onFixtureChange} />
        <BillingPlansView
          onBack={showBack ? returnToOverview : undefined}
          onScheduled={returnToOverview}
          tiers={view.tiers}
        />
      </SettingsContent>
    )
  }

  if (redesign) {
    return (
      <SettingsContent>
        <SettingsPageDescription>{pages.intro.account}</SettingsPageDescription>
        <BillingHeader fixtureName={fixtureName} onFixtureChange={onFixtureChange} />
        <SettingsProfileScope className="mb-5" />
        <RedesignBillingOverview
          account={view.account}
          accountRows={accountRows}
          billing={billing}
          key={scopeKey}
          onSignOut={() => void signOut()}
          onViewPlans={openPlansFromOverview}
          signingOut={signingOut}
          view={view}
        />
      </SettingsContent>
    )
  }

  return (
    <SettingsContent key={scopeKey}>
      <BillingHeader fixtureName={fixtureName} onFixtureChange={onFixtureChange} />
      <SettingsProfileScope className="mb-5" />

      {view.notice && <NoticeCard notice={view.notice} />}

      <div className="@container mb-6">
        <div className="grid gap-3 @2xl:grid-cols-3">
          {view.summary.map(item => (
            <SummaryCard key={item.label} label={item.label} tone={item.tone} value={item.value} />
          ))}
        </div>
      </div>

      {view.plan && (
        <SettingsSection icon={Package} title={b.sections.plan}>
          {view.account && <AccountIdentityRow account={view.account} busy={signingOut} onSignOut={() => void signOut()} />}
          <CurrentPlanCard onViewPlans={openPlansFromOverview} plan={view.plan} />
          {view.planFootnote && (
            <div className="mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
              {view.planFootnote}
            </div>
          )}
        </SettingsSection>
      )}

      {(paymentRow || accountRows.length > 0 || billing?.keep_going_on_credits != null) && (
        <SettingsSection
          aside={paymentRow ? <PaymentMethodAside row={paymentRow} /> : undefined}
          icon={CreditCard}
          title={b.sections.paymentAndCredits}
        >
          {accountRows.map(row => (
            <AccountRow billing={billing} key={row.id} row={row} />
          ))}
          {/* Window plans only (null for other plans and non-admins). */}
          {billing?.keep_going_on_credits != null && <KeepGoingOnCreditsRow enabled={billing.keep_going_on_credits} />}
        </SettingsSection>
      )}

      {view.usageRows.length > 0 && (
        <SettingsSection icon={BarChart3} meta={view.usagePlanName} title={b.sections.usage}>
          <div className="@container">
            {view.usageRows.map(row => (
              <UsageRow key={row.id} row={row} />
            ))}
          </div>
        </SettingsSection>
      )}

      {
        // no endpoint yet — NAS capability-board gap
        FEATURE_BILLING_INVOICES ? (
          <SectionHeading icon={BarChart3} title={t.settings.billing.sections.invoices} />
        ) : null
      }
    </SettingsContent>
  )
}

interface RedesignBillingOverviewProps {
  account?: BillingView['account']
  accountRows: BillingAccountRowView[]
  billing?: BillingStateResponse
  onSignOut: () => void
  signingOut: boolean
  view: BillingView
  onViewPlans: () => void
}

/** Account & Plan (856:1835): one "Plan & credits" card — account, plan, balance, money controls,
 *  payment method — then usage. Same rows and actions as classic; the summary tiles become rows,
 *  minus the plan and auto-refill rows the card already says it. */
function RedesignBillingOverview({
  account,
  accountRows,
  billing,
  onSignOut,
  signingOut,
  view,
  onViewPlans
}: RedesignBillingOverviewProps) {
  const { t } = useI18n()
  const b = t.settings.billing
  const pages = useSettingsPagesCopy()

  const summary = view.summary.filter(
    item => !(view.plan && item.id === 'plan') && !(view.refillRow && item.id === 'autoRefill')
  )

  return (
    <SettingsOverview>
      {view.notice && <NoticeCard inStack notice={view.notice} />}
      <SettingsGroup title={pages.account.planCredits}>
        <SettingsCard>
          {account && <AccountIdentityRow account={account} busy={signingOut} onSignOut={onSignOut} />}
          {view.plan && <CurrentPlanRow onViewPlans={onViewPlans} plan={view.plan} />}
          {summary.map(item => (
            <ListRow
              action={<span className={cn('billing-summary-value', item.tone && `is-${item.tone}`)}>{item.value}</span>}
              key={item.id}
              title={item.label}
            />
          ))}
          {accountRows.map(row => (
            <AccountRow billing={billing} key={row.id} row={row} />
          ))}
          {view.paymentRow && <AccountRow billing={billing} row={view.paymentRow} />}
          {billing?.keep_going_on_credits != null && <KeepGoingOnCreditsRow enabled={billing.keep_going_on_credits} />}
        </SettingsCard>
        {view.planFootnote && <p className="billing-footnote">{view.planFootnote}</p>}
      </SettingsGroup>
      {view.usageRows.length > 0 && (
        <SettingsGroup meta={view.usagePlanName} title={b.sections.usage}>
          <SettingsCard className="billing-usage-card">
            {view.usageRows.map(row => (
              <UsageRow key={row.id} row={row} />
            ))}
          </SettingsCard>
        </SettingsGroup>
      )}
    </SettingsOverview>
  )
}

function BillingSettingsWithDevFixtures() {
  const [fixtureName, setFixtureName] = useState<BillingFixtureSelection>('live')
  const queryClient = useQueryClient()

  // DEV-only: a picked fixture is served by a simulated api (in-memory, mutable) that
  // the whole subtree resolves via BillingApiProvider → useBillingApi. `live` → null →
  // the real gateway api. Rebuilt per fixture so switching starts from a fresh copy.
  const simulatedApi = useMemo(
    () => (fixtureName !== 'live' ? createSimulatedBillingApi(billingDevFixtures[fixtureName]) : null),
    [fixtureName]
  )

  // Switching fixtures (or its simulated api) must refetch, since the billing queries
  // are keyed the same across fixtures.
  useEffect(() => {
    void queryClient.invalidateQueries({ queryKey: ['billing'] })
  }, [queryClient, simulatedApi])

  return (
    <BillingApiProvider value={simulatedApi}>
      <BillingSettingsScopeProvider>
        <BillingSettingsContent fixtureName={fixtureName} onFixtureChange={setFixtureName} />
      </BillingSettingsScopeProvider>
    </BillingApiProvider>
  )
}

export function BillingSettings() {
  if (import.meta.env.DEV) {
    return <BillingSettingsWithDevFixtures />
  }

  return (
    <BillingSettingsScopeProvider>
      <BillingSettingsContent />
    </BillingSettingsScopeProvider>
  )
}
