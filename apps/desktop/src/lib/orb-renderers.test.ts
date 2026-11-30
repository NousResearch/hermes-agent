import { describe, expect, it, vi } from 'vitest'

import type { Contribution } from '@/contrib/types'

import { DEFAULT_ORB_ID, ORB_RENDERER_AREA, type OrbRendererContribution, pickOrb } from './orb-renderers'

const orb = (id: string, over: Partial<Contribution> = {}): Contribution => ({
  area: ORB_RENDERER_AREA,
  data: { mount: vi.fn() } satisfies OrbRendererContribution,
  id,
  ...over
})

describe('pickOrb', () => {
  it('returns null when no orb is registered, so the built-in indicator stays', () => {
    expect(pickOrb([], null)).toBeNull()
  })

  it('takes the first registered orb when nothing is chosen', () => {
    expect(pickOrb([orb('a'), orb('b')], null)?.id).toBe('a')
  })

  it('takes the chosen orb, and falls back to the first when the choice is not registered', () => {
    expect(pickOrb([orb('a'), orb('b')], 'b')?.id).toBe('b')
    expect(pickOrb([orb('a'), orb('b')], 'gone')?.id).toBe('a')
  })

  it("'default' always selects the built-in indicator", () => {
    expect(pickOrb([orb('a')], DEFAULT_ORB_ID)).toBeNull()
  })

  it('skips disabled contributions and ones without a mount function', () => {
    expect(pickOrb([orb('off', { enabled: false }), orb('junk', { data: { label: 'x' } }), orb('ok')], null)?.id).toBe(
      'ok'
    )
  })
})
