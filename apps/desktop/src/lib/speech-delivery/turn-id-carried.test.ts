/** The resolver names the ids it carried onto a turn, so the sink can move what it keys by them. */
import { describe, expect, it } from 'vitest'

import { createTurnIdResolver } from './turn-id'

describe('createTurnIdResolver carriedFrom', () => {
  it('reports the provisional id when the row lands, and nothing before', async () => {
    const binds: [string, string][] = []
    const resolver = createTurnIdResolver({ bind: async (from, to) => void binds.push([from, to]) })

    const live = await resolver.resolve(
      's1',
      [
        { id: 'user-abc', role: 'user' },
        { id: 'a1', role: 'assistant' }
      ],
      'a1'
    )

    expect(live.turnId).toBe('turn:live-abc')
    expect(live.carriedFrom).toBeUndefined()

    const landed = await resolver.resolve(
      's1',
      [
        { id: 'r1', role: 'user', rowId: 900, messageUid: 'u9' },
        { id: 'a1', role: 'assistant' }
      ],
      'a1'
    )

    expect(landed.turnId).toBe('turn:uid-u9')
    expect(landed.carriedFrom).toEqual(['turn:live-abc', 'turn:900'])
    expect(binds).toEqual([
      ['turn:live-abc', 'turn:uid-u9'],
      ['turn:900', 'turn:uid-u9']
    ])
  })
})
