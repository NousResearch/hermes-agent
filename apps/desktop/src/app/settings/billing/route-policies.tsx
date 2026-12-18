import type { BillingRoutePoliciesResult, RoutePolicy } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { ExternalLink, Wrench } from '@/lib/icons'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'
import { $activeProfile } from '@/store/profile'

import { ListRow, SettingsSection } from '../primitives'
import { SettingsCard, SettingsGroup } from '../settings-card'

import { useBillingApi } from './api'
import { openExternal } from './open-external'
import type { BillingStateResponse } from './types'

type Copy = Translations['settings']['billing']['routePolicies']

const CAPTION = 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'

/** `billing.route_policies`: the `hermes usage --routes` preview, read from stored settings (nothing sent). */
export function useRoutePolicies() {
  const { requestGateway } = useGatewayRequest()
  const profile = useStore($activeProfile)
  const gateway = useStore($primaryGatewayGeneration)

  // Profile-scoped (not under the account-level `billing` root): a profile or gateway switch invalidates
  // it, and each profile/gateway pair has its own entry, so A→B→A never paints another profile's payers.
  return useQuery({
    queryFn: () => requestGateway<BillingRoutePoliciesResult>('billing.route_policies', {}),
    queryKey: routePoliciesKey(profile, gateway),
    staleTime: 30_000
  })
}

export const routePoliciesKey = (profile: string, gateway: number) => ['route-policies', profile, gateway] as const

/** `billing.state` for THIS profile, gateway and signed-in account, read beside its routes: the account-level
 *  `billing` cache survives profile switches and re-logins, so it could describe another Nous login. `account`
 *  is the routes' fingerprint, which changes when the profile signs into another account. Only fetched when a
 *  route is paid by the profile's own Nous login. */
function useOwnNousBilling(enabled: boolean, account: string): BillingStateResponse | undefined {
  const api = useBillingApi()
  const profile = useStore($activeProfile)
  const gateway = useStore($primaryGatewayGeneration)

  const query = useQuery({
    enabled,
    queryFn: () => api.fetchBillingState(),
    // Under `['billing', 'state']`: every billing change (Keep going on credits, a top-up, a plan change)
    // invalidates that prefix, so this read refreshes with the toggle; profile + gateway keep it per account.
    queryKey: ['billing', 'state', profile, gateway, account],
    staleTime: 30_000
  })

  // A successful RPC can carry a failed portal read. Neither that nor a failed
  // refetch establishes the current account's cap or credit preference.
  const state = query.data?.ok ? query.data.data : undefined

  return query.isError || state?.error || state?.logged_in === false ? undefined : state
}

function roleLabel(copy: Copy, role: string): string {
  if (role === 'primary') {
    return copy.roles.primary
  }

  if (role === 'worker') {
    return copy.roles.worker
  }

  return copy.roles.fallback(role.replace(/^fallback\s*/, ''))
}

function hostOf(url: string): string {
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

/** `billing.state` describes this profile's own Nous login only; any other payer's setting and cap stay unknown. */
function accountBilling(route: RoutePolicy, billing?: BillingStateResponse): BillingStateResponse | undefined {
  return route.profile_nous_account ? billing : undefined
}

/** Past the limit: for Nous, the ACTUAL Keep going on credits value when this account's billing state has it. */
function extraUsageText(copy: Copy, route: RoutePolicy, billing?: BillingStateResponse): string {
  if (route.extra_usage === 'keep_going_setting') {
    const keepGoing = accountBilling(route, billing)?.keep_going_on_credits

    return keepGoing == null
      ? copy.extraUsage.keepGoingUnknown
      : keepGoing
        ? copy.extraUsage.keepGoingOn
        : copy.extraUsage.keepGoingOff
  }

  const text = copy.extraUsage[route.extra_usage as keyof Omit<Copy['extraUsage'], 'vendor_setting'>]

  return route.extra_usage === 'vendor_setting'
    ? copy.extraUsage.vendor_setting(route.provider)
    : (text ?? copy.unknown)
}

/** A cap is shown only when this app can read it (the Nous monthly cap); everything else stays unknown. */
function capText(copy: Copy, route: RoutePolicy, billing?: BillingStateResponse): string {
  if (route.cap === 'nous_billing') {
    const state = accountBilling(route, billing)

    if (!state) {
      return copy.cap.nousUnknown
    }

    const cap = state.monthly_cap

    // No cap, or one without a limit, is unknown: the portal reports no explicit "unlimited".
    return cap && cap.limit_usd != null ? copy.cap.nousCap(cap.limit_display, cap.spent_display) : copy.cap.nousNone
  }

  return route.cap === 'not_billed' ? copy.cap.not_billed : copy.cap.unknown
}

function enforcedByText(copy: Copy, route: RoutePolicy): string {
  switch (route.enforced_by) {
    case 'nous_account':
      return copy.enforcedBy.nous_account
    case 'vendor_plan':
      return copy.enforcedBy.vendor_plan(route.provider)
    case 'provider_account':
      return copy.enforcedBy.provider_account(route.provider)
    case 'none':
      return copy.enforcedBy.none
    default:
      return copy.unknown
  }
}

function guardText(copy: Copy, route: RoutePolicy, required: boolean, fingerprint: string): string {
  if (!route.available) {
    // Acceptance cannot make a route without a usable account work: it needs its login or key first.
    return copy.guard.unavailable
  }

  if (route.billing === 'included' || route.billing === 'free') {
    return copy.guard.notNeeded
  }

  if (!required) {
    return copy.guard.off
  }

  return route.accepted ? copy.guard.accepted : copy.guard.refused(`hermes usage --routes --accept ${fingerprint}`)
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex min-w-0 gap-2">
      <dt className="shrink-0 text-(--ui-text-secondary)">{label}</dt>
      <dd className="min-w-0">{value}</dd>
    </div>
  )
}

function RoutePolicyRow({
  billing,
  copy,
  fingerprint,
  required,
  route
}: {
  billing?: BillingStateResponse
  copy: Copy
  fingerprint: string
  required: boolean
  route: RoutePolicy
}) {
  const title = `${roleLabel(copy, route.role)} · ${route.provider || '?'} / ${route.model || '?'}`

  const account = route.inherits_primary
    ? copy.sameAsPrimary
    : route.available
      ? route.account || copy.unknown
      : route.reason || copy.unavailable

  return (
    <ListRow
      action={
        route.vendor_url ? (
          <Button onClick={() => openExternal(route.vendor_url)} size="sm" variant="outline">
            {copy.manageAt(hostOf(route.vendor_url))}
            <ExternalLink className="size-3.5" />
          </Button>
        ) : undefined
      }
      below={
        <dl className={`mt-2 grid gap-1 ${CAPTION}`}>
          <Fact label={copy.labels.enforcedBy} value={enforcedByText(copy, route)} />
          <Fact label={copy.labels.extraUsage} value={extraUsageText(copy, route, billing)} />
          <Fact label={copy.labels.cap} value={capText(copy, route, billing)} />
          <Fact
            label={copy.labels.atReset}
            value={copy.atReset[route.at_reset as keyof Copy['atReset']] ?? copy.unknown}
          />
          <Fact label={copy.labels.guard} value={guardText(copy, route, required, fingerprint)} />
          {route.note && <Fact label={copy.labels.note} value={route.note} />}
        </dl>
      }
      description={`${copy.billing[route.billing] ?? copy.unknown} · ${account}`}
      title={title}
    />
  )
}

/** Per configured route: who enforces its limit, whether usage past it is billed, the cap Hermes can see, what a
 *  reset does, and where only the vendor can change it. Hermes' own check never changes what a provider bills.
 *  Renders nothing until the routes are read (or when they cannot be). */
export function RoutePolicies({ variant }: { variant: 'classic' | 'redesign' }) {
  const { t } = useI18n()
  const copy = t.settings.billing.routePolicies
  const query = useRoutePolicies()
  const result = query.data
  const billing = useOwnNousBilling(
    Boolean(result?.ok && result.routes?.some(route => route.profile_nous_account)),
    result?.fingerprint ?? ''
  )

  if (!result?.ok || !result.routes?.length) {
    return null
  }

  const crossing = result.paid_crossing

  const body = (
    <>
      <p className={`mb-2 ${CAPTION}`}>{copy.intro}</p>
      {result.routes.map(route => (
        <RoutePolicyRow
          billing={billing}
          copy={copy}
          fingerprint={result.fingerprint ?? ''}
          key={route.role}
          required={Boolean(result.acceptance_required)}
          route={route}
        />
      ))}
      {crossing && <p className={`mt-2 ${CAPTION}`}>{copy.crossing(roleLabel(copy, crossing))}</p>}
      <p className={`mt-2 ${CAPTION}`}>{copy.guardNote}</p>
    </>
  )

  return variant === 'redesign' ? (
    <SettingsGroup title={copy.title}>
      <SettingsCard>{body}</SettingsCard>
    </SettingsGroup>
  ) : (
    <SettingsSection icon={Wrench} title={copy.title}>
      {body}
    </SettingsSection>
  )
}
