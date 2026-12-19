/**
 * The notifications tray's "Hermes Mobile app is here!" item (app/discovery/tray-items.tsx).
 *
 * The item itself is news once for every install that reaches this version; its × clears it for
 * good (the tray's own cleared ledger: its token never changes). This module only answers whether
 * the item may also offer a move to Hermes Cloud: only for a person signed in to Nous Portal on a
 * paid plan, and never where the agent already is a Hermes Cloud agent.
 *
 * The plan is the server's verdict (`subscription.state` → `paid_plan`, the same one the free-plan
 * recovery trusts), read lazily the first time the tray shows the item and cached for the run of
 * the app. Unknown, a failed read, signed out or Free all mean no offer: the link alone.
 */

import { atom } from 'nanostores'

import type { BillingApi, BillingResult } from '@/app/settings/billing/api'
import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import type { HermesConnection } from '@/global'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { connectedToHermesCloud } from '@/store/cloud-updates'

export const HERMES_MOBILE_URL = 'https://hermesagent.com/mobile'

/** True once the Portal confirmed a paid plan this run. Starts (and on any doubt stays) false. */
export const $mobileAppPaidPlan = atom(false)

let asked: Promise<void> | null = null

/** Signed in to Nous Portal with a subscription the server verifies as paid. */
export function paidPortalPlan(result: BillingResult<SubscriptionStateResponse> | undefined): boolean {
  if (!result?.ok) {
    return false
  }

  const state = result.data

  return state.ok && state.logged_in && !state.error && state.paid_plan === true
}

/** Read the plan once per run of the app. A read that fails (a refusal, or a Portal outage the
 *  gateway reports as `error`) may be asked again on a later tray open. */
export function checkMobileAppPaidPlan(api: Pick<BillingApi, 'fetchSubscriptionState'>): Promise<void> {
  asked ??= api.fetchSubscriptionState().then(
    result => {
      if (!result.ok || !result.data.ok || result.data.error) {
        asked = null
      }

      $mobileAppPaidPlan.set(paidPortalPlan(result))
    },
    () => {
      asked = null
      $mobileAppPaidPlan.set(false)
    }
  )

  return asked
}

/** Moving to Hermes Cloud makes no sense from a Webapp Cloud serves or an agent already on Cloud. */
export function cloudMoveApplies(connection: HermesConnection | null): boolean {
  return !servedByHermesCloud() && !connectedToHermesCloud(connection)
}

/** Tests only: forget this run's answer. */
export function _resetMobileAppPaidPlanForTests(): void {
  asked = null
  $mobileAppPaidPlan.set(false)
}
