/**
 * `servedByHermesCloud` is what tells a Webapp tab its own (`local`) agents are Hermes Cloud
 * machines: only a browser-hosted tab on a Hermes Cloud origin qualifies.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const platform = vi.hoisted(() => ({ browser: true }))

vi.mock('@/lib/platform', () => ({ isBrowserHostedDesktop: () => platform.browser }))

import { servedByHermesCloud } from './hermes-cloud-host'

function at(origin: string, browser = true) {
  platform.browser = browser
  vi.stubGlobal('window', { location: { origin } })
}

afterEach(() => {
  vi.unstubAllGlobals()
  platform.browser = true
})

describe('servedByHermesCloud', () => {
  it('is true for a Webapp served by a production or staging Hermes Cloud agent', () => {
    at('https://my-bot.agents.nousresearch.com')
    expect(servedByHermesCloud()).toBe(true)
    at('https://my-bot.agents.staging-nousresearch.com')
    expect(servedByHermesCloud()).toBe(true)
  })

  it('is false for a self-hosted Webapp', () => {
    at('https://my-box.example.com')
    expect(servedByHermesCloud()).toBe(false)
    at('http://localhost:8765')
    expect(servedByHermesCloud()).toBe(false)
  })

  it('is false in native Desktop', () => {
    at('https://my-bot.agents.nousresearch.com', false)
    expect(servedByHermesCloud()).toBe(false)
  })
})
