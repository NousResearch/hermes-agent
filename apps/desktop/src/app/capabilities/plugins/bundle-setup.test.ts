import { describe, expect, it } from 'vitest'

import { bundleNeeds, openNeeds } from './bundle-setup'

const row = {
  connectors: [{ basis: 'declared' as const, slug: 'gmail' }],
  servers: [{ name: 'figma', sentence: '', state: 'app_not_running' as const }]
}

describe('bundleNeeds', () => {
  it('never claims an app is connected or missing before the account read answers, and asks for every app when signed out of hosted apps', () => {
    expect(bundleNeeds(row, { phase: 'loading', rows: [] }).map(need => need.state)).toEqual(['unknown', 'needsSetup'])
    expect(bundleNeeds(row, { phase: 'failed', rows: [] })[0].state).toBe('unknown')

    const signedOut = bundleNeeds(row, {
      phase: 'signedOut',
      rows: [{ connected: true, enabled: true, orgLocked: false, slug: 'gmail' }]
    })

    expect(signedOut[0].state).toBe('needsSignIn')
    expect(bundleNeeds(row, { phase: 'unavailable', rows: [] })[0].state).toBe('needsSignIn')
    expect(openNeeds(signedOut).map(need => need.id)).toEqual(['gmail', 'figma'])
  })
})
