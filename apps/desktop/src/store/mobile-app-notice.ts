/**
 * The notifications tray's "Hermes Mobile app is here!" item (app/discovery/tray-items.tsx).
 *
 * The item itself is news once for every install that reaches this version; its × clears it for
 * good (the tray's own cleared ledger: its token never changes). This module only answers whether
 * the item may also offer a transfer to Hermes Cloud: only for a person signed in to Nous Portal on a
 * paid plan (which includes a Hermes Cloud machine), and never where the agent already is one.
 *
 * The plan is the server's verdict (`subscription.state` → `paid_plan`, the same one the free-plan
 * recovery trusts), read only while the tray shows the item. It is kept per identity: the route the
 * window is on (connection + profile) and the Portal account signed in there. A different identity,
 * a sign-in, or a plan change made in the app asks again; an answer that lands after the identity
 * moved on is dropped. No read at all where the offer could never show (the free-tier route, a
 * Hermes Cloud context) or with no real Portal sign-in. Unknown, a failed read, signed out or Free
 * all mean the link alone; only a failed read or an unidentified plan is asked again.
 */

import { atom, computed } from 'nanostores'

import type { BillingApi, BillingResult } from '@/app/settings/billing/api'
import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import type { HermesConnection } from '@/global'
import { listOAuthProviders } from '@/hermes'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { connectedToHermesCloud } from '@/store/cloud-updates'
import { $freeTierRoute, NOUS_PROVIDER_ID } from '@/store/free-tier'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'
import { $activeGatewayRoute, $gateway, activeGatewayRoute } from '@/store/gateway'
import { $connection } from '@/store/session'

export const HERMES_MOBILE_URL = 'https://hermesagent.com/mobile'

type PlanVerdict = 'free' | 'paid' | 'unknown'

interface PlanAnswer {
  /** The route and Portal account the answer is about. */
  key: string
  route: string
  verdict: PlanVerdict
}

/** The last answer, for the identity it names. */
export const $mobileAppPlan = atom<null | PlanAnswer>(null)

/** Bumped when the plan may have changed for the same identity: a shown tray asks again. */
export const $mobileAppPlanEpoch = atom(0)

let latest = 0

/** The route the window is on now, as one key. */
export function mobileAppRouteKey(): string {
  const { connectionId, profile } = activeGatewayRoute()

  return JSON.stringify([connectionId, profile])
}

/** The same key as a store, so a view follows route switches (a render-time call would be memoized). */
export const $mobileAppRoute = computed([$gateway, $activeGatewayRoute, $connection], () => mobileAppRouteKey())

/** The server's verdict. Anything but a clean answer is unknown, and so is an unidentified plan. */
export function planVerdict(result: BillingResult<SubscriptionStateResponse> | undefined): PlanVerdict {
  if (!result?.ok || !result.data.ok || result.data.error) {
    return 'unknown'
  }

  const state = result.data

  if (!state.logged_in) {
    return 'free'
  }

  return state.paid_plan === true ? 'paid' : state.paid_plan === false ? 'free' : 'unknown'
}

/** Moving to Hermes Cloud makes no sense from a Webapp Cloud serves or an agent already on Cloud. */
export function cloudMoveApplies(connection: HermesConnection | null): boolean {
  return !servedByHermesCloud() && !connectedToHermesCloud(connection)
}

/** Whether the paid offer shows on `route` (the route the window is on). */
export function mobileAppPaidHere(
  plan: null | PlanAnswer,
  route: string,
  connection: HermesConnection | null
): boolean {
  return plan?.verdict === 'paid' && plan.route === route && cloudMoveApplies(connection)
}

/** Forget the answer so a shown tray asks again (a sign-in, or a plan change made in the app). */
export function forgetMobileAppPlan(): void {
  latest += 1
  $mobileAppPlan.set(null)
  $mobileAppPlanEpoch.set($mobileAppPlanEpoch.get() + 1)
}

interface PlanSources {
  fetchSubscriptionState: BillingApi['fetchSubscriptionState']
  listProviders?: () => ReturnType<typeof listOAuthProviders>
}

/** Ask for the plan of whoever is signed in on the route the window is on, unless it is known. */
export async function checkMobileAppPaidPlan({
  fetchSubscriptionState,
  listProviders = () => listOAuthProviders()
}: PlanSources): Promise<void> {
  const route = mobileAppRouteKey()
  const mine = ++latest
  const live = () => mine === latest && route === mobileAppRouteKey()

  const answer = (key: string, verdict: PlanVerdict) => {
    if (live()) {
      $mobileAppPlan.set({ key, route, verdict })
    }
  }

  if ($mobileAppPlan.get()?.route !== route) {
    $mobileAppPlan.set(null)
  }

  // The offer never shows here: nothing to ask the Portal.
  if ($freeTierRoute.get() === true || !cloudMoveApplies($connection.get())) {
    return
  }

  let account: null | string

  try {
    const nous = (await listProviders()).providers.find(provider => provider.id === NOUS_PROVIDER_ID)

    account =
      nous?.status.logged_in && nous.status.free_tier !== true
        ? (nous.status.account_email ?? nous.status.email ?? '')
        : null
  } catch {
    return
  }

  if (!live()) {
    return
  }

  if (account === null) {
    answer(JSON.stringify([route, null]), 'free')

    return
  }

  const key = JSON.stringify([route, account])
  const known = $mobileAppPlan.get()

  if (known?.key === key && known.verdict !== 'unknown') {
    return
  }

  let verdict: PlanVerdict = 'unknown'

  try {
    verdict = planVerdict(await fetchSubscriptionState())
  } catch {
    // A transport failure is not an answer: the link alone, asked again next time.
  }

  answer(key, verdict)
}

// A finished sign-in changes who is asking, even before the provider list catches up.
$freeTierSignIn.listen((state, previous) => {
  if (state.status === 'completed' && previous.status !== 'completed') {
    forgetMobileAppPlan()
  }
})

/** Tests only: forget this run's answer. */
export function _resetMobileAppPaidPlanForTests(): void {
  latest += 1
  $mobileAppPlan.set(null)
  $mobileAppPlanEpoch.set(0)
}
