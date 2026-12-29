import { describe, expect, it } from 'vitest'

import { keepsPaintedResume } from './resume-owner'

describe('keepsPaintedResume', () => {
  it('keeps rows painted for the routed chat a reconnect re-resumes', () => {
    expect(keepsPaintedResume(true, 'stored-1', 'stored-1', 0, null, undefined, new Map(), undefined)).toBe(true)
  })

  it('keeps rows when the owner could not be proven but the same chat is on screen', () => {
    expect(keepsPaintedResume(false, 'stored-1', 'stored-1', 4, null, undefined, new Map(), undefined)).toBe(true)
  })

  it('never keeps a bound runtime whose known owner disagrees with the requested one', () => {
    const states = new Map([['rt-1', { owner: { connectionId: 'other', profile: 'other' } }]]) as never

    expect(
      keepsPaintedResume(
        false, 'stored-1', 'stored-1', 4, 'rt-1', undefined, states,
        { connectionId: 'primary', profile: 'default' } as never
      )
    ).toBe(false)
  })

  it('clears on a genuine route change or a first-ever load', () => {
    expect(keepsPaintedResume(false, 'stored-other', 'stored-1', 4, null, undefined, new Map(), undefined)).toBe(false)
    expect(keepsPaintedResume(false, 'stored-1', 'stored-1', 0, null, undefined, new Map(), undefined)).toBe(false)
  })
})
