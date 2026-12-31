import type { BillingBlock } from '@hermes/shared'
import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('@/lib/external-link', () => ({ openExternalLink: vi.fn() }))

import { openExternalLink } from '@/lib/external-link'

import {
  $billingBlocks,
  $billingSettingsRequest,
  clearBillingBlock,
  runBillingRecovery,
  setBillingBlock
} from './billing-block'

function makeBlock(overrides: Partial<BillingBlock> = {}): BillingBlock {
  return {
    billing_url: 'https://platform.openai.com/settings/organization/billing',
    is_nous: false,
    message: 'You are out of credits.',
    model: 'gpt-5',
    provider: 'openai',
    provider_label: 'OpenAI',
    ...overrides
  }
}

beforeEach(() => {
  $billingBlocks.set({})
  $billingSettingsRequest.set(0)
  vi.clearAllMocks()
})

test("one chat's wall neither replaces nor clears another chat's", () => {
  setBillingBlock('s1', makeBlock())
  setBillingBlock('s2', makeBlock({ provider: 'openrouter' }))
  clearBillingBlock('s2')
  expect(Object.keys($billingBlocks.get())).toEqual(['s1'])
})

test('runBillingRecovery routes Nous to in-app Settings, never an external link', () => {
  runBillingRecovery(makeBlock({ is_nous: true, provider: 'nous', provider_label: 'Nous Portal' }))
  expect($billingSettingsRequest.get()).toBe(1)
  expect(openExternalLink).not.toHaveBeenCalled()
})

test('runBillingRecovery deep-links a third-party provider to its billing page', () => {
  const block = makeBlock({ billing_url: 'https://openrouter.ai/settings/credits', provider: 'openrouter' })
  runBillingRecovery(block)
  expect(openExternalLink).toHaveBeenCalledWith('https://openrouter.ai/settings/credits')
  expect($billingSettingsRequest.get()).toBe(0)
})

test('runBillingRecovery falls back to in-app settings when a provider has no URL', () => {
  runBillingRecovery(makeBlock({ billing_url: null, provider: 'custom' }))
  expect(openExternalLink).not.toHaveBeenCalled()
  expect($billingSettingsRequest.get()).toBe(1)
})
