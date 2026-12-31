import type { BillingBlock } from '@hermes/shared'
import { beforeEach, expect, it, vi } from 'vitest'

const { requestGatewayForAgent } = vi.hoisted(() => ({ requestGatewayForAgent: vi.fn() }))

vi.mock('./gateway', () => ({ requestGatewayForAgent }))

import { $billingBlocks, setBillingBlock } from './billing-block'
import { checkBillingRecovery } from './billing-recovery'

const nous = {
  is_nous: true,
  message: 'Out of credits',
  provider: 'nous',
  provider_label: 'Nous Portal'
} as BillingBlock

const answer = (balance_usd: null | string, logged_in = true) =>
  requestGatewayForAgent.mockResolvedValueOnce({ balance_usd, logged_in, ok: true })

beforeEach(() => {
  requestGatewayForAgent.mockReset()
  $billingBlocks.set({})
})

it("ends the wall once its own gateway reports a higher balance, and leaves the other account's", async () => {
  setBillingBlock('s1', nous, { backend: 'conn:studio::work', connectionId: 'studio', profile: 'work' })
  setBillingBlock('s2', nous, { backend: 'conn:laptop::default', connectionId: 'laptop', profile: 'default' })

  // A balance alone proves nothing: a spending cap also stops an account that has credits.
  answer('5.00')
  await checkBillingRecovery('s1')
  answer('5.00')
  await checkBillingRecovery('s1')
  answer(null, false)
  await checkBillingRecovery('s1')
  requestGatewayForAgent.mockRejectedValueOnce(new Error('offline'))
  await checkBillingRecovery('s1')
  expect(Object.keys($billingBlocks.get())).toEqual(['s1', 's2'])

  answer('30.00')
  await checkBillingRecovery('s1')
  expect(Object.keys($billingBlocks.get())).toEqual(['s2'])
  expect(requestGatewayForAgent).toHaveBeenLastCalledWith('studio', 'work', 'billing.state')
})

it('asks nothing for a provider that reports no balance', async () => {
  setBillingBlock('s1', { ...nous, is_nous: false, provider: 'openrouter' })
  await checkBillingRecovery('s1')
  expect(requestGatewayForAgent).not.toHaveBeenCalled()
})
