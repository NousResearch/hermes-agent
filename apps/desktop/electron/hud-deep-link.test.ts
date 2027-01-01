import { describe, expect, it } from 'vitest'

import { isHudSummonDeepLink } from './hud-deep-link'

describe('isHudSummonDeepLink', () => {
  it('recognizes the parsed compositor summon route', () => {
    expect(isHudSummonDeepLink({ kind: 'hud', name: 'summon', params: {} })).toBe(true)
    expect(isHudSummonDeepLink({ kind: 'hud', name: 'summon', params: { profile: 'work' } })).toBe(true)
  })

  it('does not classify other deep links as HUD summons', () => {
    expect(isHudSummonDeepLink({ kind: 'session', name: 'abc', params: {} })).toBe(false)
    expect(isHudSummonDeepLink({ kind: 'hud', name: 'close', params: {} })).toBe(false)
    expect(isHudSummonDeepLink(null)).toBe(false)
  })
})
