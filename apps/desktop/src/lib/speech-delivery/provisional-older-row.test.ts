import { describe, expect, it } from 'vitest'

import { createTurnIdResolver } from './turn-id'

const SENT = 1_793_545_032 // epoch seconds

describe('a provisional turn binds only to a row sent no earlier than itself', () => {
  const resolveAt = async (rowId: string) => {
    const binds: [string, string][] = []
    const resolver = createTurnIdResolver({ bind: async (from, to) => void binds.push([from, to]) }, () => SENT * 1000)

    await resolver.resolve('s1', [{ id: 'user-8da5', role: 'user' }, { id: 'a1', role: 'assistant' }], 'a1')
    await resolver.resolve(
      's1',
      [
        { id: rowId, role: 'user', rowId: 900, messageUid: 'u9' },
        { id: 'a1', role: 'assistant' }
      ],
      'a1'
    )

    return binds.filter(([from]) => from === 'turn:live-8da5')
  }

  it('does not bind the send to an older row at the same position', async () => {
    expect(await resolveAt(`${SENT - 57_405}.1-3-user`)).toEqual([])
  })

  it('binds the send to its own row', async () => {
    expect(await resolveAt(`${SENT + 4}.5-3-user`)).toEqual([['turn:live-8da5', 'turn:uid-u9']])
  })
})
