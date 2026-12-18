import { describe, expect, it } from 'vitest'

import { prefixAtRiskMessage } from './model-pick-cache-notice'

describe('prefixAtRiskMessage', () => {
  it('shows the tokens and the priced rewrite when the target publishes a rate', () => {
    const message = prefixAtRiskMessage({ prefix_at_risk: { tokens: 40_010, rewrite_usd: '0.150038' } }, 'next-model')

    expect(message).toContain('next-model')
    expect(message).toContain((40_010).toLocaleString())
    expect(message).toContain('~$0.15')
  })

  it('suppresses dollars for an unpriced target and says nothing without an estimate', () => {
    const message = prefixAtRiskMessage({ prefix_at_risk: { tokens: 2_048, rewrite_usd: null } }, 'local-model')

    expect(message).toContain((2_048).toLocaleString())
    expect(message).not.toContain('$')
    expect(prefixAtRiskMessage({ model: 'same-route' }, 'same-route')).toBeNull()
    expect(prefixAtRiskMessage(undefined, 'x')).toBeNull()
  })
})
