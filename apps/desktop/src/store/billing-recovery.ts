import type { BillingStateResponse } from '@hermes/shared'

import { $billingBlocks, type ActiveBillingBlock, endNousBillingBlocks } from './billing-block'
import { requestGatewayForAgent } from './gateway'

// The lowest balance the account's own gateway reported since each wall went up.
const balances = new WeakMap<ActiveBillingBlock, number>()

/**
 * Ask the wall's own gateway for the Nous balance, and end the account's walls once it has gone up. The first answer
 * only sets the mark: a wall can stand beside a positive balance (a spending cap), so a balance alone proves nothing.
 * Other providers report no balance, so their walls end with the next turn or a dismissal.
 */
export async function checkBillingRecovery(sessionId: string): Promise<void> {
  const wall = $billingBlocks.get()[sessionId]

  if (!wall?.block.is_nous) {
    return
  }

  const state = await requestGatewayForAgent<BillingStateResponse>(
    wall.connectionId,
    wall.profile,
    'billing.state'
  ).catch(() => null)
  const balance = state?.logged_in && state.balance_usd ? Number(state.balance_usd) : Number.NaN

  if (!Number.isFinite(balance) || $billingBlocks.get()[sessionId] !== wall) {
    return
  }

  const mark = balances.get(wall)

  if (mark !== undefined && balance > mark) {
    endNousBillingBlocks(wall.backend)
  } else {
    balances.set(wall, balance)
  }
}
